"""Training-only, resumable selection of offline Scapy flow candidates.

Targets and availability patterns are learned only from an isolated canonical
real-training partition. Synthetic labels describe simulated packet patterns,
not confirmed compromise. No sockets or packet-capture downloads are used.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
from decimal import Decimal
import hashlib
from itertools import islice
import json
from math import ceil
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC, counter_reliability_masks
from models.neural.pipeline.core.data import _fingerprint, _hash
from .flows import FLOW_SCHEMA, extract_dataset
from .generation import GenerationConfig, SCENARIO_INFO, SCENARIO_PAIRS, generate_captures

# A simulated scanning pattern supports probing/recon, not an assertion of a
# particular malware infection. C2, infiltration and lateral-movement proxies
# remain excluded because individual flow measurements do not establish intent.
BASE_TARGETS = (
    ('hikari2021_probing', 'host_discovery', True),
    ('recon', 'host_discovery', True),
    ('web_attack', 'web_attempts', False),
    ('bruteforce', 'credential_attempts', False),
    ('hikari2021_bruteforce', 'https_auth', False),
    ('hikari2021_bruteforce_xml', 'https_xmlrpc', False),
)
EXTENDED_TARGETS = BASE_TARGETS + (
    ('mitre_command_and_control', 'beaconing', False),
    ('mitre_lateral_movement', 'lateral_access', False),
    ('worms', 'worm_proxy', False),
    ('mitre_exfiltration', 'exfiltration', False),
)
TARGETS = BASE_TARGETS
_AUTH_SCENARIOS = {'credential_attempts', 'https_auth', 'https_xmlrpc'}
# Only reuse a reference for a zero-training family when the observed behavior
# is the same broad flow pattern. Never infer C2/exfiltration/compromise labels.
_RELATED_REFERENCE = {
    'recon': ('hikari2021_probing', 'ton_iot_scanning', 'dapt2020_reconnaissance',
              'mitre_reconnaissance', 'mitre_discovery'),
    'bruteforce': ('hikari2021_bruteforce', 'hikari2021_bruteforce_xml'),
    'mitre_command_and_control': ('bot', 'infiltration', 'mitre_discovery'),
    'mitre_lateral_movement': ('infiltration', 'exploit', 'mitre_credential_access'),
    'worms': ('exploit', 'generic', 'bot'),
    'mitre_exfiltration': ('web_attack', 'generic', 'dos'),
}
_BATCH = 32768
_CAPTURE_BATCH = 25


def _write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def _source_inventory(path, seed, protocol):
    """Return family counts and bounded samples of real-training observations."""
    if Path(path).stem != 'train':
        raise ValueError('Scapy reference must be the isolated real train.parquet')
    counts = Counter()
    with pq.ParquetFile(path) as file:
        names = set(file.schema_arrow.names)
        required = set(BASE_NUMERIC) | {'protocol', 'label', 'source_dataset', 'attack_family'}
        if required - names:
            raise ValueError('Real training partition lacks canonical measurements/metadata')
        check = ['source_dataset', 'label', 'attack_family']
        check += [name for name in ('attack_category', 'attack_technique') if name in names]
        check += [name for name in ('is_synthetic', 'partition', 'split') if name in names]
        for batch in file.iter_batches(batch_size=_BATCH, columns=check):
            frame = batch.to_pandas()
            if not frame.label.isin([0, 1]).all():
                raise ValueError('Real training requires binary labels')
            sources = frame.source_dataset.astype('string').fillna('').str.lower()
            if sources.eq('').any(): raise ValueError('Real training source metadata is missing')
            if sources.str.contains(r'pdmfc|scapy|synthetic|augmentation', regex=True).any():
                raise ValueError('Training census may contain only real training sources')
            if 'is_synthetic' in frame and frame.is_synthetic.fillna(False).any():
                raise ValueError('Training census may contain only real training rows')
            for col in ('partition', 'split'):
                if col in frame and not frame[col].eq('train').all():
                    raise ValueError('Training census contains non-training rows')
            if protocol != 'main':
                from data.preProcessing.utils.splits import credentials_mask, ambiguous_credentials_mask
                if (credentials_mask(frame) | ambiguous_credentials_mask(frame)).any():
                    raise ValueError('Held-out credential or ambiguous attack remains in training')
            attacked = frame.loc[frame.label.eq(1), 'attack_family']
            if attacked.isna().any(): raise ValueError('Attack family is missing')
            counts.update(attacked.astype(str).value_counts().to_dict())
    return counts


def _profiles(path, targets, seed):
    """Count joint availability and collect a bounded numeric calibration sample."""
    masks = defaultdict(Counter)
    samples = defaultdict(lambda: {'duration': [], 'bytes': []})
    rng = np.random.default_rng(seed + 123)
    cols = list(BASE_NUMERIC) + ['protocol', 'label', 'attack_family', 'source_dataset']
    with pq.ParquetFile(path) as file:
        cols += [name for name in ('fwd_ip_bytes', 'bwd_ip_bytes') if name in file.schema_arrow.names]
        for batch in file.iter_batches(batch_size=_BATCH, columns=cols):
            table = pa.Table.from_batches([batch])
            selected = table.filter(pc.and_(pc.equal(table['label'], 1),
                                           pc.is_in(table['attack_family'], value_set=pa.array(list(targets)))))
            if not len(selected): continue
            frame = selected.to_pandas()
            # The model masks contradictory byte evidence before fitting. Use
            # the same policy here so simulated availability matches inputs.
            bad = counter_reliability_masks(frame)
            for direction in ('fwd', 'bwd'):
                column = direction + '_bytes'
                frame[column] = pd.to_numeric(frame[column], errors='coerce').astype('float64')
                frame[column] = frame[column].mask(bad[direction])
            frame['flow_bytes_per_sec'] = pd.to_numeric(frame['flow_bytes_per_sec'], errors='coerce').astype('float64')
            frame['flow_bytes_per_sec'] = frame.flow_bytes_per_sec.mask(bad.any(axis=1))
            for (family, source), group in frame.groupby(['attack_family', 'source_dataset'], sort=False):
                matrix = group[list(BASE_NUMERIC) + ['protocol']].isna().to_numpy(dtype=np.uint8)
                encoded = np.packbits(matrix, axis=1)
                unique, numbers = np.unique(encoded, axis=0, return_counts=True)
                for row, number in zip(unique, numbers):
                    values = np.unpackbits(row)[:len(BASE_NUMERIC)+1]
                    mask = tuple(name for name, missing in zip(list(BASE_NUMERIC)+['protocol'], values) if missing)
                    masks[str(family)][str(source), mask] += int(number)
                used = max(len(samples[str(family)]['duration']), len(samples[str(family)]['bytes']))
                count = min(64, len(group), max(0, 10000 - used))
                if count:
                    picked = group.iloc[rng.choice(len(group), size=count, replace=False)]
                    duration = pd.to_numeric(picked.duration, errors='coerce').to_numpy(dtype=float)
                    forward = pd.to_numeric(picked.fwd_bytes, errors='coerce').to_numpy(dtype=float)
                    backward = pd.to_numeric(picked.bwd_bytes, errors='coerce').to_numpy(dtype=float)
                    samples[str(family)]['duration'].extend(duration[np.isfinite(duration) & (duration > 0)].tolist())
                    total = forward + backward
                    samples[str(family)]['bytes'].extend(total[np.isfinite(total) & (total > 0)].tolist())
    return masks, samples


def _quantiles(values):
    return np.quantile(values, [.1, .5, .9]).tolist() if values else None


def _configuration(samples, flows_per_capture):
    config = GenerationConfig(flows_per_capture=flows_per_capture, packet_limit=5000,
                              paired_network_conditions=True)
    # Durations are flow durations, never treated as inter-connection gaps.
    # Payload-byte magnitudes are calibrated only where real measurements exist.
    byte_quantiles = _quantiles(samples['bytes'])
    if byte_quantiles:
        low = max(1, min(262144, int(byte_quantiles[0])))
        high = max(low, min(262144, int(ceil(byte_quantiles[2]))))
        config.transfer_bytes = (low, high)
    return config


def _sample_mask(patterns, seed, family, metadata):
    # Pair the two controls with the same availability mask for each run index.
    run = metadata['capture_id'].rsplit('-run', 1)[-1]
    digest = hashlib.sha256(f'{seed}:{family}:{run}'.encode()).digest()
    pick = int.from_bytes(digest[:8], 'big') % sum(patterns.values())
    for (source, mask), count in sorted(patterns.items()):
        if pick < count: return source, list(mask)
        pick -= count
    raise AssertionError('Unreachable weighted availability sample')


def prepare_training_supplement(real_train_path, output_dir, seed=42, protocol='main',
                                max_attack_rows_per_family=5000, flows_per_capture=20,
                                augmented_path=None, targets=None):
    """Generate/reuse an offline supplement; checkpoint every 25 capture pairs.

    Only complete part files with matching fingerprints are reused after a stop.
    An incomplete attempt is left untouched and the next attempt gets a new
    folder, so a non-finalized Parquet is never mistaken for usable data.
    """
    train = Path(real_train_path).resolve()
    out = Path(output_dir).resolve()
    if out == train or out in train.parents or train in out.parents:
        raise ValueError('Scapy output must not overlap training input')
    if protocol not in ('main', 'credentials_holdout'):
        raise ValueError('Unknown supplement protocol')
    if not 1 <= int(flows_per_capture) <= 1000 or not 1 <= int(max_attack_rows_per_family) <= 5000:
        raise ValueError('Invalid capture or per-family row limit')
    aug_p = Path(augmented_path).resolve() if augmented_path else None
    targets_to_use = EXTENDED_TARGETS if (targets == 'all' or targets == 'extended') else (TARGETS if targets is None else tuple(targets))
    signature = {
        'version': 1, 'input': _fingerprint(train), 'seed': int(seed), 'protocol': protocol,
        'max_attack_rows_per_family': int(max_attack_rows_per_family),
        'flows_per_capture': int(flows_per_capture), 'capture_batch': _CAPTURE_BATCH,
        'code': {p.name: _hash(p) for p in (Path(__file__), Path(__file__).with_name('generation.py'),
                                            Path(__file__).with_name('flows.py'), Path(__file__).with_name('tls.py'),
                                            Path(__file__).parent/'fixtures/offline-tls-cert.pem',
                                            Path(__file__).parent/'fixtures/offline-tls-key.pem',
                                            Path(__file__).parents[2]/'preProcessing/feature_engineering/pipeline.py')},
    }
    if aug_p is not None and aug_p.exists():
        signature['augmented_input'] = _fingerprint(aug_p)
    if targets is not None:
        signature['targets'] = [list(t) for t in targets_to_use]
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / 'adaptive_state.json'
    if state_file.exists():
        state = json.loads(state_file.read_text(encoding='utf-8'))
        if state['signature'] != signature: raise ValueError('Scapy reference/code/settings fingerprint changed')
    else:
        counts = _source_inventory(train, seed, protocol)
        augmented_counts = Counter()
        if aug_p is not None and aug_p.exists():
            with pq.ParquetFile(aug_p) as aug_file:
                check_cols = [c for c in ('attack_family', 'label') if c in aug_file.schema_arrow.names]
                for batch in aug_file.iter_batches(batch_size=_BATCH, columns=check_cols):
                    b_df = batch.to_pandas()
                    mask = b_df.label.eq(1) if 'label' in b_df else pd.Series(True, index=b_df.index)
                    if 'attack_family' in b_df:
                        augmented_counts.update(b_df.loc[mask, 'attack_family'].astype(str).value_counts().to_dict())
        active = []
        for family, scenario, priority in targets_to_use:
            if protocol != 'main' and scenario in _AUTH_SCENARIOS: continue
            if not SCENARIO_INFO[scenario]['training_eligible']: continue
            existing_total = counts[family] + augmented_counts.get(family, 0)
            if counts[family]:
                if priority or existing_total < 5000: active.append((family, scenario, priority, family))
            else:
                reference = next((name for name in _RELATED_REFERENCE.get(family, ()) if counts[name]), None)
                if reference: active.append((family, scenario, priority, reference))
        masks, samples = _profiles(train, {reference for _, _, _, reference in active}, seed)
        plan = []
        for family, scenario, priority, reference in active:
            if not masks.get(reference): raise ValueError(f'No measured training availability for {reference}')
            existing_total = counts[family] + augmented_counts.get(family, 0)
            target = min(max_attack_rows_per_family, 5000 if priority else max(0, 5000 - existing_total))
            if target <= 0:
                continue
            config = _configuration(samples[reference], flows_per_capture)
            configuration = asdict(config)
            configuration['base_time'] = str(configuration['base_time'])
            plan.append(dict(family=family, scenario=scenario, benign=SCENARIO_PAIRS[scenario],
                             priority=priority, real_attack_rows=counts[family],
                             augmented_attack_rows=augmented_counts.get(family, 0),
                             total_existing_attack_rows=existing_total,
                             synthetic_only=not bool(counts[family]), reference_family=reference,
                             target_attack_rows=target,
                             captures_per_scenario=ceil(target/flows_per_capture),
                             masks=[{'source':source,'missing':list(mask),'rows':n}
                                    for (source,mask),n in sorted(masks[reference].items())],
                             duration_quantiles_seconds=_quantiles(samples[reference]['duration']),
                             payload_byte_quantiles=_quantiles(samples[reference]['bytes']), config=configuration))
        selected = {item['family'] for item in plan}
        skipped = {family: count for family, count in counts.items()
                   if family not in selected and count < 5000}
        zero = sorted({family for family, scenario, _ in targets_to_use if not counts[family] and family not in selected
                       and not (protocol != 'main' and scenario in _AUTH_SCENARIOS)})
        state = dict(signature=signature, training_only=True, counts=dict(counts), plan=plan,
                     unsupported_scarce_families=skipped, supported_zero_training_families=zero, completed=[])
        _write_json(state_file,state)
    final = out / 'synthetic.parquet'
    manifest = out / 'adaptive_manifest.json'
    if manifest.exists():
        result = json.loads(manifest.read_text(encoding='utf-8'))
        if result['signature'] != signature or not final.exists() or result['output'] != _fingerprint(final):
            raise ValueError('Scapy output fingerprint differs from manifest')
        return final
    parts = out / 'parts'; parts.mkdir(exist_ok=True)
    expected = []
    for row in state['plan']:
        capture_count = row['captures_per_scenario']
        total = 2 * capture_count
        for start in range(0, total, 2 * _CAPTURE_BATCH):
            expected.append((row,start,min(total,start+2*_CAPTURE_BATCH)))
    completed = {item['id']:item for item in state['completed']}
    def publish(rows):
        _write_json(manifest,dict(signature=signature,training_only=True,rows=rows,plan=state['plan'],
                                  training_counts=state['counts'],parts=len(state['completed']),output=_fingerprint(final),
                                  unsupported_scarce_families=state['unsupported_scarce_families'],
                                  supported_zero_training_families=state['supported_zero_training_families'],
                                  limits='Synthetic network patterns, not evidence of compromise; no held-out data used',
                                  timing='Network/load profiles remain defaults; per-flow duration cannot establish connection gaps'))
    if final.exists():
        expected_ids={f"{row['family']}_{row['scenario']}_{start:06d}" for row,start,_ in expected}
        merge=state.get('merge')
        if (not merge or set(completed)!=expected_ids or _hash(final)!=merge['sha256']
                or pq.ParquetFile(final).metadata.num_rows != merge['rows']):
            raise ValueError('Scapy final output checksum or completed chunks changed')
        for item in state['completed']:
            if (_fingerprint(out/item['path']) != item['fingerprint']
                    or _hash(out/item['capture_manifest']) != item['capture_manifest_sha256']):
                raise ValueError('Completed Scapy part fingerprint changed')
        publish(merge['rows'])
        return final
    for row,start,stop in expected:
        part_id = f"{row['family']}_{row['scenario']}_{start:06d}"
        if part_id in completed:
            item=completed[part_id]
            if _fingerprint(out/item['path']) != item['fingerprint'] or _hash(out/item['capture_manifest']) != item['capture_manifest_sha256']:
                raise ValueError('Completed Scapy part fingerprint changed')
            continue
        attempt = 0
        while (parts/f'{part_id}_attempt{attempt}').exists(): attempt += 1
        part_dir = parts/f'{part_id}_attempt{attempt}'
        options = dict(row['config']); options['base_time'] = Decimal(options['base_time'])
        cfg = GenerationConfig(**options)
        patterns = Counter({(p['source'],tuple(p['missing'])):p['rows'] for p in row['masks']})
        # Separate targets may share one scenario; use distinct deterministic
        # seeds per target while keeping the attack/control seed paired.
        target_seed = int.from_bytes(hashlib.sha256(f"{seed}:{row['family']}".encode()).digest()[:4], 'big')
        captures = generate_captures(seed=target_seed, captures_per_scenario=row['captures_per_scenario'],
                                     config=cfg, scenarios=[row['scenario'],row['benign']], deferred=True)
        def selected():
            for packets, metadata in islice(captures,start,stop):
                reference, mask = _sample_mask(patterns,seed,row['family'],metadata)
                metadata.update(measurement_profile='payload', target_attack_family=row['family'],
                                reference_dataset=reference, unavailable_features=mask)
                yield packets, metadata
        extract_dataset(selected(), part_dir, collect=False, write_csv=False, workers=1, batch_size=4096)
        part = part_dir/'synthetic.parquet'; part_manifest=part_dir/'scenario_manifest.json'
        item=dict(id=part_id,family=row['family'],path=str(part.relative_to(out)),fingerprint=_fingerprint(part),
                  capture_manifest=str(part_manifest.relative_to(out)),capture_manifest_sha256=_hash(part_manifest))
        state['completed'].append(item); _write_json(state_file,state)
        print(f'Scapy completed {len(state["completed"])}/{len(expected)} chunks: {part_id}',flush=True)
    with tempfile.NamedTemporaryFile(prefix='.scapy-merge-', suffix='.parquet', dir=out, delete=False) as stream:
        temporary = Path(stream.name)
    # Trimming occurs within matched target families, equally for both labels.
    # Capture/flow timeouts can otherwise create more rows than planned.
    availability=defaultdict(Counter)
    for item in state['completed']:
        with pq.ParquetFile(out/item['path']) as file:
            for batch in file.iter_batches(batch_size=_BATCH,columns=['label','training_eligible']):
                frame=batch.to_pandas()
                if not frame.label.isin([0,1]).all() or not frame.training_eligible.eq(True).all():
                    raise ValueError('Generated part contains unsupported or unlabelled flows')
                availability[item['family']].update(frame.label.astype(int).value_counts().to_dict())
    remaining={}
    for row in state['plan']:
        family=row['family']
        allowed=min(row['target_attack_rows'], availability[family][0], availability[family][1])
        if allowed < 1: raise ValueError(f'No matched attack/benign flows for {family}')
        remaining[family]={0:allowed,1:allowed}
    total_rows=0
    with pq.ParquetWriter(temporary,FLOW_SCHEMA,compression='zstd') as writer:
        for item in state['completed']:
            part=out/item['path']
            if _fingerprint(part)!=item['fingerprint']: raise ValueError('Scapy part changed during merge')
            with pq.ParquetFile(part) as file:
                for batch in file.iter_batches(batch_size=_BATCH):
                    labels=batch.column('label').to_numpy(zero_copy_only=False)
                    keep=np.zeros(len(labels),dtype=bool)
                    for label in (0,1):
                        positions=np.flatnonzero(labels==label)[:remaining[item['family']][label]]
                        keep[positions]=True
                        remaining[item['family']][label]-=len(positions)
                    selected=batch.filter(pa.array(keep))
                    if len(selected): writer.write_batch(selected); total_rows+=len(selected)
    state['merge']=dict(sha256=_hash(temporary),rows=total_rows)
    _write_json(state_file,state)
    temporary.replace(final)
    publish(total_rows)
    return final


def main():
    import argparse
    repo_root = Path(__file__).resolve().parents[3]
    default_train = repo_root / 'data/data_repair_v5/canonical/train.parquet'
    default_out = repo_root / 'data/scapy/output/general_train'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=default_train, help='Path to real canonical train.parquet')
    parser.add_argument('--output', type=Path, default=default_out, help='Output directory for Scapy supplement')
    parser.add_argument('--augmented', type=Path, default=None, help='Path to train_augmented.parquet to deduct prior augmentation rows')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--protocol', default='main', choices=('main', 'credentials_holdout'))
    parser.add_argument('--targets', default='all', choices=('all', 'base', 'extended'), help='Target families to supplement')
    parser.add_argument('--max-rows-per-family', type=int, default=5000, help='Max attack rows per family cap')
    parser.add_argument('--flows-per-capture', type=int, default=20, help='Flows per independent capture')
    args = parser.parse_args()

    targets_choice = EXTENDED_TARGETS if args.targets in ('all', 'extended') else BASE_TARGETS
    out_path = prepare_training_supplement(
        args.train, args.output, seed=args.seed, protocol=args.protocol,
        max_attack_rows_per_family=args.max_rows_per_family,
        flows_per_capture=args.flows_per_capture,
        augmented_path=args.augmented,
        targets=targets_choice
    )
    print(f'SUCCESS: Scapy supplement generated at: {out_path}', flush=True)


if __name__ == '__main__':
    main()
