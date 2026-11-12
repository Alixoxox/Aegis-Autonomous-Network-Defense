"""Rebuilt split protocol; old exposed holdouts are diagnostic, never unseen.

Call census_ton_days on ALL ToN exports before build_ton_day_map. The map
contains global UTC calendar days, not shard names. Boundary-spanning flows
and a 300-second embargo are quarantined. Sequence builders must additionally
reset history at (dataset, calendar day, partition) boundaries; a row splitter
cannot prevent a caller concatenating unrelated sequences.

HIKARI 2021/2022 use equal *unscaled* FlowFeatures observations as groups.
Seeded SHA256 buckets target 70/15/15 approximately, without keeping a global
row table in RAM. Labels (including conflicts), years, IPs and identifiers
never enter the hash. This is observation independence, not capture independence:
source timestamps are unavailable. Nulls remain distinct from measured zero.

Family protocol removes credentials everywhere, including synthetic and 2022
rows. Callers explicitly reserve benign observations using the Boolean column
family_benign_reserved; all copies of a reserved observation must share that
reservation. No class balancing or label-dependent allocation occurs here.
"""

from collections import Counter
import hashlib
import json
import re

import numpy as np
import pandas as pd

SEED = 42
EMBARGO_SECONDS = 300


def _strings(frame, name):
    return frame.get(name, pd.Series('', index=frame.index)).astype('string').fillna('').str.lower()


def _timestamps(values):
    return pd.to_datetime(values, errors='coerce', utc=True, format='mixed')


def credentials_mask(frame):
    """Credential aliases overlap other families (e.g. web brute force)."""
    terms = r'brute[ _-]?force|ftp[ _-]?patator|ssh[ _-]?patator|password|credential|t1110|t1003|t1555|t1552'
    result = pd.Series(False, index=frame.index)
    for name in ('attack_category', 'attack_family', 'attack_technique', 'attack_tactic'):
        result |= _strings(frame, name).str.contains(terms, regex=True)
    return result & frame['label'].eq(1)


def ambiguous_credentials_mask(frame):
    """Multi-tactic MITRE labels cannot establish absence of credentials."""
    categories = _strings(frame, 'attack_category')
    families = _strings(frame, 'attack_family')
    return ((categories.str.contains('mitre') & categories.str.contains(r'[;,|]', regex=True))
            | families.eq('mitre_multi')) & frame['label'].eq(1)


def observation_groups(frame, columns):
    """SHA256 of ordered unscaled observations, independent of row order."""
    columns = list(columns)
    forbidden = {'label', 'source_dataset', 'timestamp', 'attack_category', 'attack_family',
                 'attack_technique', 'src_ip', 'dst_ip', 'flow_id', 'id'}
    if not columns or forbidden.intersection(columns):
        raise ValueError('Observation columns must contain predictors only, never annotations or identifiers')
    def digest(row):
        normalized = []
        for value in row:
            if pd.isna(value):
                normalized.append(None)
            elif isinstance(value, (int, float, np.number)):
                number = float(value)
                normalized.append((0.0 if number == 0 else number).hex())
            else:
                normalized.append(str(value))
        payload = json.dumps([columns, normalized], separators=(',', ':'), ensure_ascii=True)
        return hashlib.sha256(payload.encode('ascii')).hexdigest()
    return pd.Series((digest(row) for row in frame[columns].itertuples(index=False, name=None)),
                     index=frame.index, dtype='string', name='observation_group')


def canonical_observation_groups(frame):
    """Exact model observation before imputation/scaling, default FlowFeatures."""
    from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC
    return observation_groups(FlowFeatures().transform(frame), NUMERIC + ['protocol'])


canonical_observation_keys = canonical_observation_groups


def group_partition(key, seed=SEED):
    """Independent deterministic group allocation; proportions are approximate."""
    value = int(hashlib.sha256(f'{seed}:{key}'.encode('utf-8')).hexdigest()[:16], 16)
    fraction = value / 2**64
    return 'train' if fraction < .70 else 'validation' if fraction < .85 else 'test'


def census_ton_days(chunks):
    """Consume bounded canonical frames spanning every ToN shard; O(days) RAM."""
    counts = Counter()
    for frame in chunks:
        mask = _strings(frame, 'source_dataset').str.contains(r'processed_network_dataset|ton[-_ ]?iot', regex=True)
        times = _timestamps(frame.loc[mask, 'timestamp'])
        counts.update(times.dt.strftime('%Y-%m-%d').dropna())
    return counts


def build_ton_day_map(day_counts, policy='legacy'):
    """Nearest whole-day cumulative row counts to 70% and 85%, chronological.

    Counts must be the global timestamp census, never one arbitrary export.
    At least three observed days are required for three nonempty partitions.
    """
    if policy not in ('legacy', 'coverage_v4'):
        raise ValueError('Unknown development split policy')
    counts = Counter()
    for day, count in day_counts.items():
        if int(count) != count or count < 0:
            raise ValueError('Day counts must be nonnegative integers')
        if count:
            parsed = pd.to_datetime(day, utc=True, errors='raise')
            counts[parsed.strftime('%Y-%m-%d')] += int(count)
    days = sorted(counts)
    if len(days) < 3:
        raise ValueError('ToN requires at least three global calendar days')
    if policy == 'coverage_v4' and any(day.startswith('2019-04-') for day in days):
        if not {'2019-04-25', '2019-04-26'}.issubset(days):
            raise ValueError('Recovery ToN development requires April 25 and April 26')
        if not any(day < '2019-04-25' for day in days) or not any(day > '2019-04-26' for day in days):
            raise ValueError('Recovery ToN requires earlier training and later test days')
        return {day: 'train' if day < '2019-04-25' else
                'validation' if day <= '2019-04-26' else 'test' for day in days}
    cumulative = np.cumsum([counts[day] for day in days])
    total = cumulative[-1]
    cut1 = min(range(1, len(days) - 1), key=lambda i: abs(cumulative[i - 1] - .70 * total))
    cut2 = min(range(cut1 + 1, len(days)), key=lambda i: abs(cumulative[i - 1] - .85 * total))
    return {day: 'train' if i < cut1 else 'validation' if i < cut2 else 'test'
            for i, day in enumerate(days)}


def _source_split(source):
    source = str(source).lower().replace('\\', '/')
    if source.startswith('cic-2017/'):
        if 'friday' in source: return 'diagnostic'
        if any(day in source for day in ('monday', 'tuesday', 'wednesday', 'thursday')): return 'train'
    if source.startswith('cic-2018/'):
        match = re.search(r'(\d{2})-(\d{2})-2018', source)
        if match:
            day, month = map(int, match.groups())
            if (month, day) in {(2, 16), (2, 21)}: return 'validation'
            if (month, day) in {(2, 28), (3, 1)}: return 'diagnostic'
            if (month, day) in {(2, 14), (2, 15), (2, 20), (2, 22), (2, 23), (3, 2)}: return 'train'
    if 'uwf' in source:
        if re.search(r'(?:zeekdata|fall|sum)(?:20)?22(?:\D|$)', source): return 'train'
        if re.search(r'(?:zeekdata|fall|sum)(?:20)?24(?:\D|$)', source): return 'validation'
        if re.search(r'(?:hostdata|sum)(?:20)?25(?:\D|$)', source): return 'diagnostic'
        return 'quarantine'
    if source.startswith(('unsw', 'usnw')) or 'cic-version-update-2024' in source: return 'train'
    if source.startswith('dapt2020'): return 'train'
    if 'attackers_only' in source or 'litnet' in source: return 'excluded'
    if 'pdmfc' in source: return 'external_test'
    if source.startswith(('scapy', 'synthetic', 'augmentation', 'augmented')): return 'train'
    return 'quarantine'


def assign_splits(frame, ton_day_map=None, seed=SEED, protocol='main',
                  observation_columns=None, hikari_group_map=None,
                  embargo_seconds=EMBARGO_SECONDS):
    """Return partitions aligned to input index. Unknown/unsafe rows quarantine.

    hikari_group_map optionally maps observation SHA256 to a precomputed split;
    missing entries quarantine. The default direct SHA allocation needs no disk
    or global in-memory map and groups equal rows across years and chunks.
    """
    if protocol not in {'main', 'family', 'credentials', 'credentials_holdout'}:
        raise ValueError('protocol must be main, family, credentials or credentials_holdout')
    if embargo_seconds < 0:
        raise ValueError('embargo_seconds must be nonnegative')
    if 'source_dataset' not in frame or 'label' not in frame:
        raise ValueError('Canonical source_dataset and binary label are required')
    source = _strings(frame, 'source_dataset').str.replace('\\', '/', regex=False)
    source_lookup = {name:_source_split(name) for name in source.unique()}
    out = source.map(source_lookup).rename('split')
    hikari = source.str.contains(r'hikari[-_ ]?202[12]', regex=True)
    if hikari.any():
        subset = frame.loc[hikari]
        keys = (observation_groups(subset, observation_columns) if observation_columns is not None
                else canonical_observation_groups(subset))
        allocation = (keys.map(hikari_group_map).fillna('quarantine') if hikari_group_map is not None
                      else keys.map(lambda key: group_partition(key, seed)))
        out.loc[hikari] = allocation
    ton = source.str.contains(r'processed_network_dataset|ton[-_ ]?iot', regex=True)
    if ton.any():
        if ton_day_map is None or 'timestamp' not in frame:
            out.loc[ton] = 'quarantine'
        else:
            times = _timestamps(frame.loc[ton, 'timestamp'])
            out.loc[ton] = times.dt.strftime('%Y-%m-%d').map(ton_day_map).fillna('quarantine')
            days = sorted(ton_day_map)
            boundaries = [pd.Timestamp(day, tz='UTC') for i, day in enumerate(days)
                          if i and ton_day_map[day] != ton_day_map[days[i - 1]]]
            duration = pd.to_numeric(frame.loc[ton].get('duration', pd.Series(0., index=times.index)),
                                     errors='coerce')
            # Missing duration cannot prove that a flow ends before a boundary.
            ends = times + pd.to_timedelta(duration.clip(lower=0), unit='s', errors='coerce')
            unsafe = duration.isna() | duration.lt(0)
            unsafe |= ends.isna()
            embargo = pd.Timedelta(seconds=embargo_seconds)
            for boundary in boundaries:
                unsafe |= (times < boundary + embargo) & (ends >= boundary - embargo)
            out.loc[unsafe[unsafe].index] = 'quarantine'
    if protocol != 'main':
        ambiguous = ambiguous_credentials_mask(frame)
        held = credentials_mask(frame) & ~ambiguous
        # Primary exclusions and external holdouts keep their roles in this protocol.
        eligible = out.isin(['train', 'validation', 'test', 'diagnostic'])
        synthetic = frame.get('is_synthetic', pd.Series(False,index=frame.index)).fillna(False).astype(bool)
        synthetic |= _strings(frame,'source_dataset').str.contains(r'scapy|synthetic',regex=True)
        out.loc[synthetic] = 'excluded'
        eligible &= ~synthetic
        out.loc[held & eligible] = 'family_test'
        reserved = frame.get('family_benign_reserved', pd.Series(False, index=frame.index)).eq(True)
        out.loc[reserved & frame['label'].eq(0) & eligible] = 'family_test'
        out.loc[ambiguous & eligible] = 'quarantine'
    out.loc[~frame['label'].isin([0, 1])] = 'quarantine'
    # Quarantine zero-payload attempted-attack flows in CIC-2018 20-Feb (indistinguishable from benign ACK handshakes)
    cic_loic = _strings(frame, 'source_dataset').str.lower().str.replace('\\', '/').str.contains('cic-2018/.*20-02-2018', regex=True)
    if cic_loic.any():
        zero_bytes = frame.get('fwd_bytes', pd.Series(0, index=frame.index)).eq(0) & frame.get('bwd_bytes', pd.Series(0, index=frame.index)).eq(0)
        out.loc[cic_loic & frame['label'].eq(1) & zero_bytes] = 'quarantine'
    # NOTE — quarantine architecture has three separate enforcement paths:
    #   1. HIKARI raw-conflict quarantine: driven by QualityReader (quality_manifest)
    #      in generalization.prepare(); applies row-ordinal decisions from the HIKARI
    #      Parquet sidecar after counter-evidence enrichment and split assignment.
    #   2. UWF nonbinary quarantine: THIS LINE. Rows whose label is not 0 or 1 are
    #      quarantined here, independent of the quality manifest.  If this line is
    #      removed or moved, UWF quarantine silently disappears.
    #   3. ToN masking: applied via counter_evidence integration in generalization.py
    #      before feature engineering; masks payload/rate fields, does not set quarantine.
    #   The combined curation_manifest.json reports totals across all three paths but
    #   is an audit document only — it is never passed to prepare() or QualityReader.
    return out


assign = assign_splits


def split_development(frame, assignment, ton_day_map=None, seed=42, policy='legacy'):
    """Split existing validation 50:50 by identity, never by labels or row order.

    HIKARI uses observation groups; ToN uses UTC days; other sources use whole
    source exports (not an assertion of physical capture independence).
    """
    if policy not in ('legacy', 'coverage_v4'):
        raise ValueError('Unknown development split policy')
    out = assignment.copy()
    selected = assignment.eq('validation')
    if not selected.any():
        return out
    source = _strings(frame, 'source_dataset').str.replace('\\', '/', regex=False)
    hikari = selected & source.str.contains(r'hikari[-_ ]?202[12]', regex=True)
    ton = selected & source.str.contains(r'processed_network_dataset|ton[-_ ]?iot', regex=True)
    keys = source.loc[selected].copy()
    # Duplicate CIC export lineages from one dated capture share one role.
    cic18 = selected & source.str.startswith('cic-2018/')
    if cic18.any():
        dates=source.loc[cic18].str.extract(r'(\d{2}-\d{2}-2018)',expand=False)
        known=dates.dropna()
        keys.loc[known.index]='cic18-capture:'+known
    if hikari.any(): keys.loc[hikari[hikari].index] = canonical_observation_groups(frame.loc[hikari])
    if ton.any():
        keys.loc[ton[ton].index] = 'ton-day:' + _timestamps(frame.loc[ton, 'timestamp']).dt.strftime('%Y-%m-%d')
    def role(key):
        if pd.isna(key): return 'quarantine'
        text = str(key).lower()
        if policy == 'coverage_v4':
            if text == 'ton-day:2019-04-25': return 'selection'
            if text == 'ton-day:2019-04-26': return 'calibration'
            if 'uwf' in text and re.search(r'fall(?:20)?24(?:\D|$)', text): return 'calibration'
            if 'uwf' in text and re.search(r'zeekdata(?:20)?24(?:\D|$)', text): return 'selection'
            if text == 'cic18-capture:21-02-2018': return 'selection'
            if text == 'cic18-capture:16-02-2018': return 'calibration'
        bit = int(hashlib.sha256(f'development:{seed}:{key}'.encode()).hexdigest()[:16], 16)
        return 'selection' if bit < 2**63 else 'calibration'
    out.loc[selected] = keys.map(role)
    if ton.any():
        times = _timestamps(frame.loc[ton, 'timestamp'])
        durations = pd.to_numeric(frame.loc[ton, 'duration'], errors='coerce')
        ends = times + pd.to_timedelta(durations.clip(lower=0), unit='s', errors='coerce')
        unsafe = durations.isna() | durations.lt(0) | ends.isna()
        day_map = dict(ton_day_map or {})
        development_days = {day: role('ton-day:' + day) for day, value in day_map.items() if value == 'validation'}
        days = sorted(development_days)
        for previous, day in zip(days, days[1:]):
            boundary = pd.Timestamp(day, tz='UTC')
            if development_days[previous] != development_days[day]:
                unsafe |= (times < boundary + pd.Timedelta(seconds=EMBARGO_SECONDS)) & (ends >= boundary - pd.Timedelta(seconds=EMBARGO_SECONDS))
        out.loc[unsafe[unsafe].index] = 'quarantine'
    return out


def split_provenance(ton_day_map=None, seed=SEED, policy='legacy'):
    """JSON-ready manifest ingredients; caller adds input fingerprints/counts."""
    if policy not in ('legacy', 'coverage_v4'):
        raise ValueError('Unknown development split policy')
    return {'version': 'coverage_v4' if policy == 'coverage_v4' else 'v2',
            'development_policy': policy, 'seed': seed, 'ton_day_map': dict(ton_day_map or {}),
            'development_roles': ({'UWF-ZeekData24': 'selection', 'UWF-ZeekDataFall24': 'calibration',
                                  '2019-04-25': 'selection', '2019-04-26': 'calibration',
                                  '21-02-2018': 'selection', '16-02-2018': 'calibration'} if policy == 'coverage_v4' else {}),
            'ton_clock': 'UTC calendar day', 'ton_embargo_seconds': EMBARGO_SECONDS,
            'sequence_history': 'reset at dataset/calendar-day/partition boundary',
            'hikari_groups': 'SHA256 ordered NUMERIC+protocol after default FlowFeatures, before imputation/scaling',
            'hikari_allocation': 'SHA256(seed:observation_group), approximate 70/15/15',
            'hikari_limitation': 'No capture-independence claim; source timestamps unavailable',
            'diagnostic_limitation': 'Previously exposed captures; no new-unseen claim',
            'family_benign': 'explicit separately reserved observation groups',
            'weighting': 'training-only and handled separately'}
