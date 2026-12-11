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


def _fast_observation_fractions(frame, seed=SEED):
    """Vectorized order-independent [0, 1) observation hash fractions."""
    from data.preProcessing.feature_engineering.pipeline import FlowFeatures, NUMERIC
    transformed = FlowFeatures().transform(frame)[NUMERIC + ['protocol']].copy()
    for col in NUMERIC:
        arr = pd.to_numeric(transformed[col], errors='coerce').to_numpy(dtype=np.float64, copy=True)
        arr[arr == 0.0] = 0.0
        transformed[col] = arr
    transformed['protocol'] = transformed['protocol'].astype('string').fillna('')
    hashed = pd.util.hash_pandas_object(transformed, index=False).to_numpy(dtype=np.uint64)
    with np.errstate(over='ignore'):
        mixed = hashed ^ np.uint64((int(seed) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        mixed ^= mixed >> np.uint64(30)
        mixed *= np.uint64(0xBF58476D1CE4E5B9)
        mixed ^= mixed >> np.uint64(27)
        mixed *= np.uint64(0x94D049BB133111EB)
        mixed ^= mixed >> np.uint64(31)
    return pd.Series(mixed.astype(np.float64) / float(2**64), index=frame.index)


def _fast_group_partition(frame, seed=SEED):
    frac = _fast_observation_fractions(frame, seed=seed)
    return pd.Series(
        np.where(frac < 0.70, 'train', np.where(frac < 0.85, 'validation', 'test')),
        index=frame.index,
        dtype='object',
    )


def _fast_dev_partition(frame, seed=SEED):
    frac = _fast_observation_fractions(frame, seed=seed)
    return pd.Series(
        np.where(frac < 0.50, 'selection', 'calibration'),
        index=frame.index,
        dtype='object',
    )


_VALID_POLICIES = ('legacy', 'coverage_v4', 'coverage_v5', 'coverage_v6', 'coverage_v7', 'coverage_v8')


def _validate_policy(policy):
    if policy not in _VALID_POLICIES:
        raise ValueError('Unknown development split policy')


def build_ton_day_map(day_counts, policy='legacy'):
    """Nearest whole-day cumulative row counts to 70% and 85%, chronological.

    Counts must be the global timestamp census, never one arbitrary export.
    At least three observed days are required for three nonempty partitions.
    """
    _validate_policy(policy)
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
    if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8') and any(day.startswith('2019-04-') for day in days):
        if not {'2019-04-25'}.issubset(days):
            raise ValueError('coverage_v6 ToN development requires April 25')
        if not any(day < '2019-04-25' for day in days) or not any(day > '2019-04-26' for day in days):
            raise ValueError('coverage_v6 ToN requires earlier training and unseen-family test days')
        return {
            day: ('train' if day < '2019-04-25'
                  else 'validation' if day == '2019-04-25'
                  else 'quarantine' if day == '2019-04-26'
                  else 'diagnostic')
            for day in days
        }
    if policy in ('coverage_v4', 'coverage_v5') and any(day.startswith('2019-04-') for day in days):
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


def _source_split(source, policy='legacy'):
    source = str(source).lower().replace('\\', '/')
    if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8'):
        if policy in ('coverage_v7', 'coverage_v8'):
            if source.startswith(('aci-iot-2023', 'bccc-cpacket-cloud-ddos-2024', 'insdn', 'splunk_botsv1', 'splunk-botsv1', 'fortinet', 'splunk_', 'splunk-', 'enterprise_malware')):
                return 'train'
            if source.startswith('usb-ids-1/'):
                if 'validation' in source:
                    return 'validation'
                if 'test' in source:
                    return 'test'
                if 'train' in source:
                    return 'train'
                return 'quarantine'
        if source.startswith('cic-2017/'):
            if 'infilteration' in source or 'infiltration' in source:
                return 'diagnostic'
            if 'friday' in source or 'thursday' in source:
                return 'test'
            if any(day in source for day in ('monday', 'tuesday', 'wednesday')):
                return 'train'
        if source.startswith('cic-2018/'):
            match = re.search(r'(\d{2})-(\d{2})-2018', source)
            if match:
                day, month = map(int, match.groups())
                if (month, day) in {(2, 16), (2, 21), (2, 28), (3, 1)}:
                    return 'quarantine'
                if (month, day) == (2, 15):
                    return 'validation'
                if (month, day) == (2, 23):
                    return 'test'
                if (month, day) in {(2, 14), (2, 20), (2, 22), (3, 2)}:
                    return 'train'
        if 'uwf' in source:
            if re.search(r'hostdata(?:20)?25(?:\D|$)', source):
                return 'quarantine'
            if re.search(r'(?:zeekdata|fall|sum)(?:20)?22(?:\D|$)', source):
                return 'train'
            if re.search(r'(?:zeekdata|fall|sum)(?:20)?24(?:\D|$)', source):
                return 'validation'
            if re.search(r'sum(?:20)?25(?:\D|$)', source):
                return 'test'
            return 'quarantine'
        if source.startswith(('unsw', 'usnw')) or 'cic-version-update-2024' in source:
            return 'train'
        if source.startswith('dapt2020'):
            if 'friday' in source:
                return 'quarantine'
            if 'pvt-thursday' in source:
                return 'test'
            return 'train'
        if 'attackers_only' in source or 'litnet' in source:
            return 'excluded'
        if 'pdmfc' in source:
            return 'external_test'
        if source.startswith(('scapy', 'synthetic', 'augmentation', 'augmented')):
            return 'train'
        return 'quarantine'
    if source.startswith('cic-2017/'):
        if 'friday' in source: return 'diagnostic'
        if policy == 'coverage_v5' and 'thursday' in source: return 'test'
        if any(day in source for day in ('monday', 'tuesday', 'wednesday', 'thursday')): return 'train'
    if source.startswith('cic-2018/'):
        match = re.search(r'(\d{2})-(\d{2})-2018', source)
        if match:
            day, month = map(int, match.groups())
            if policy == 'coverage_v5':
                if (month, day) in {(2, 21), (2, 28), (3, 1)}: return 'quarantine'
                if (month, day) == (2, 16): return 'validation'
                if (month, day) == (3, 2): return 'test'
                if (month, day) in {(2, 14), (2, 15), (2, 20), (2, 22), (2, 23)}: return 'train'
            else:
                if (month, day) in {(2, 16), (2, 21)}: return 'validation'
                if (month, day) in {(2, 28), (3, 1)}: return 'diagnostic'
                if (month, day) in {(2, 14), (2, 15), (2, 20), (2, 22), (2, 23), (3, 2)}: return 'train'
    if 'uwf' in source:
        if re.search(r'(?:zeekdata|fall|sum)(?:20)?22(?:\D|$)', source): return 'train'
        if re.search(r'(?:zeekdata|fall|sum)(?:20)?24(?:\D|$)', source): return 'validation'
        if policy == 'coverage_v5':
            if re.search(r'hostdata(?:20)?25(?:\D|$)', source): return 'quarantine'
            if re.search(r'sum(?:20)?25[-_ ]?1(?:\D|$)', source): return 'test'
            if re.search(r'sum(?:20)?25(?:\D|$)', source): return 'diagnostic'
        elif re.search(r'(?:hostdata|sum)(?:20)?25(?:\D|$)', source):
            return 'diagnostic'
        return 'quarantine'
    if source.startswith(('unsw', 'usnw')) or 'cic-version-update-2024' in source: return 'train'
    if source.startswith('dapt2020'):
        if policy == 'coverage_v5' and ('friday' in source or 'pvt-thursday' in source): return 'test'
        return 'train'
    if 'attackers_only' in source or 'litnet' in source: return 'excluded'
    if 'pdmfc' in source: return 'external_test'
    if source.startswith(('scapy', 'synthetic', 'augmentation', 'augmented')): return 'train'
    return 'quarantine'


def assign_splits(frame, ton_day_map=None, seed=SEED, protocol='main',
                  observation_columns=None, hikari_group_map=None,
                  embargo_seconds=EMBARGO_SECONDS, policy='legacy'):
    """Return partitions aligned to input index. Unknown/unsafe rows quarantine.

    hikari_group_map optionally maps observation SHA256 to a precomputed split;
    missing entries quarantine. The default direct SHA allocation needs no disk
    or global in-memory map and groups equal rows across years and chunks.
    """
    _validate_policy(policy)
    if protocol not in {'main', 'family', 'credentials', 'credentials_holdout'}:
        raise ValueError('protocol must be main, family, credentials or credentials_holdout')
    if embargo_seconds < 0:
        raise ValueError('embargo_seconds must be nonnegative')
    if 'source_dataset' not in frame or 'label' not in frame:
        raise ValueError('Canonical source_dataset and binary label are required')
    source = _strings(frame, 'source_dataset').str.replace('\\', '/', regex=False)
    source_lookup = {name:_source_split(name, policy=policy) for name in source.unique()}
    out = source.map(source_lookup).rename('split')
    hikari = source.str.contains(r'hikari[-_ ]?202[12]', regex=True)
    if hikari.any():
        subset = frame.loc[hikari]
        keys = (observation_groups(subset, observation_columns) if observation_columns is not None
                else canonical_observation_groups(subset))
        allocation = (keys.map(hikari_group_map).fillna('quarantine') if hikari_group_map is not None
                      else keys.map(lambda key: group_partition(key, seed)))
        out.loc[hikari] = allocation
    if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8'):
        unsw = source.str.startswith(('unsw', 'usnw')) | source.str.contains('cic-version-update-2024', regex=False)
        if policy in ('coverage_v7', 'coverage_v8'):
            obs_extra = source.str.startswith(('aci-iot-2023', 'bccc-cpacket-cloud-ddos-2024', 'insdn', 'splunk_botsv1', 'splunk-botsv1', 'fortinet', 'splunk_', 'splunk-', 'enterprise_malware'))
            unsw = unsw | obs_extra
        if unsw.any():
            subset = frame.loc[unsw]
            if observation_columns is not None:
                keys = observation_groups(subset, observation_columns)
                out.loc[unsw] = keys.map(lambda key: group_partition(key, seed))
            else:
                out.loc[unsw] = _fast_group_partition(subset, seed=seed)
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
    _validate_policy(policy)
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
        if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8'):
            if text == 'ton-day:2019-04-26': return 'quarantine'
            if 'uwf' in text and re.search(r'fall(?:20)?24(?:\D|$)', text): return 'calibration'
            if 'uwf' in text and re.search(r'zeekdata(?:20)?24(?:\D|$)', text): return 'selection'
            if text == 'cic18-capture:15-02-2018': return 'selection'
            if text == 'cic18-capture:16-02-2018': return 'quarantine'
        if policy in ('coverage_v4', 'coverage_v5'):
            if text == 'ton-day:2019-04-25': return 'selection'
            if text == 'ton-day:2019-04-26': return 'calibration'
            if 'uwf' in text and re.search(r'fall(?:20)?24(?:\D|$)', text): return 'calibration'
            if 'uwf' in text and re.search(r'zeekdata(?:20)?24(?:\D|$)', text): return 'selection'
            if text == 'cic18-capture:21-02-2018':
                return 'quarantine' if policy == 'coverage_v5' else 'selection'
            if text == 'cic18-capture:16-02-2018': return 'calibration'
        bit = int(hashlib.sha256(f'development:{seed}:{key}'.encode()).hexdigest()[:16], 16)
        return 'selection' if bit < 2**63 else 'calibration'
    out.loc[selected] = keys.map(role)
    if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8'):
        unsw = selected & (source.str.startswith(('unsw', 'usnw')) | source.str.contains('cic-version-update-2024', regex=False))
        if policy in ('coverage_v7', 'coverage_v8'):
            unsw = unsw | (selected & source.str.startswith(('aci-iot-2023', 'bccc-cpacket-cloud-ddos-2024', 'usb-ids-1', 'insdn', 'splunk_botsv1', 'splunk-botsv1', 'fortinet', 'splunk_', 'splunk-', 'enterprise_malware')))
        if unsw.any():
            out.loc[unsw] = _fast_dev_partition(frame.loc[unsw], seed=seed + 101)
        if ton.any():
            ton_days = _timestamps(frame.loc[ton, 'timestamp']).dt.strftime('%Y-%m-%d')
            apr25 = ton_days.eq('2019-04-25')
            apr25_idx = ton[ton].index[apr25.to_numpy()]
            if len(apr25_idx):
                out.loc[apr25_idx] = _fast_dev_partition(frame.loc[apr25_idx], seed=seed + 101)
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
    _validate_policy(policy)
    if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8'):
        roles = {
            'UWF-ZeekData24': 'selection',
            'UWF-ZeekDataFall24': 'calibration',
            '2019-04-25': 'selection+calibration (observation hash 50:50)',
            '2019-04-26': 'quarantine',
            '15-02-2018': 'selection',
            '16-02-2018': 'quarantine',
            '21-02-2018': 'quarantine',
        }
        version = policy
    elif policy == 'coverage_v5':
        roles = {
            'UWF-ZeekData24': 'selection',
            'UWF-ZeekDataFall24': 'calibration',
            '2019-04-25': 'selection',
            '2019-04-26': 'calibration',
            '21-02-2018': 'quarantine',
            '16-02-2018': 'calibration',
        }
        version = 'coverage_v5'
    elif policy == 'coverage_v4':
        roles = {
            'UWF-ZeekData24': 'selection',
            'UWF-ZeekDataFall24': 'calibration',
            '2019-04-25': 'selection',
            '2019-04-26': 'calibration',
            '21-02-2018': 'selection',
            '16-02-2018': 'calibration',
        }
        version = 'coverage_v4'
    else:
        roles = {}
        version = 'v2'
    provenance = {
        'version': version,
        'development_policy': policy,
        'seed': seed,
        'ton_day_map': dict(ton_day_map or {}),
        'development_roles': roles,
        'ton_clock': 'UTC calendar day',
        'ton_embargo_seconds': EMBARGO_SECONDS,
        'sequence_history': 'reset at dataset/calendar-day/partition boundary',
        'hikari_groups': 'SHA256 ordered NUMERIC+protocol after default FlowFeatures, before imputation/scaling',
        'hikari_allocation': 'SHA256(seed:observation_group), approximate 70/15/15',
        'hikari_limitation': 'No capture-independence claim; source timestamps unavailable',
        'diagnostic_limitation': 'Previously exposed captures; no new-unseen claim',
        'family_benign': 'explicit separately reserved observation groups',
        'weighting': 'training-only and handled separately',
    }
    if policy in ('coverage_v6', 'coverage_v7', 'coverage_v8'):
        provenance['quarantined_captures'] = [
            'cic-2018/16-02-2018',
            'cic-2018/21-02-2018',
            'cic-2018/28-02-2018',
            'cic-2018/01-03-2018',
            'uwf-hostdata25',
            'ton (2019-04-26)',
            'dapt2020 (friday)',
        ]
        provenance['test_sources'] = [
            'cic-2017 (thursday-webattacks, friday-ddos, friday-portscan, friday-morning-bot)',
            'cic-2018 (23-02-2018)',
            'hikari-2021/2022',
            'unsw-nb15 (15% observation holdout)',
            'uwf-sum25-1/2',
            'dapt2020 (pvt-thursday)',
        ]
        if policy in ('coverage_v7', 'coverage_v8'):
            provenance['test_sources'].extend([
                'aci-iot-2023 (15% observation holdout)',
                'bccc-cpacket-cloud-ddos-2024 (15% observation holdout)',
                'usb-ids-1 (author TEST holdout)',
                'insdn (15% observation holdout)',
                'splunk_botsv1 (15% enterprise observation holdout)',
            ])
        provenance['unseen_test_sources'] = [
            'ton (>2019-04-26: password, xss, backdoor, ransomware, mitm)',
            'cic-2017 (thursday-afternoon-infiltration)',
            'pdmfc (external enterprise capture)',
        ]
    elif policy == 'coverage_v5':
        provenance['quarantined_captures'] = [
            'cic-2018/21-02-2018',
            'cic-2018/28-02-2018',
            'cic-2018/01-03-2018',
            'uwf-hostdata25',
        ]
        provenance['test_sources'] = [
            'ton (>2019-04-26)',
            'hikari-2021/2022',
            'cic-2017/thursday',
            'cic-2018/02-03-2018',
            'dapt2020 (friday, pvt-thursday)',
            'uwf-sum25-1',
        ]
    return provenance
