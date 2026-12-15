"""Reloadable flow IDS. Scores are logits/reconstruction errors, not probabilities."""
import hashlib
import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(),
                                    nn.Dropout(.1), nn.Linear(128, 128), nn.LayerNorm(128))
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.layers(x))


def build_classifier(n_features, architecture='residual_mlp'):
    """ResidualMLP by default; supports residual_mlp, transformer, and snn (vanilla MLP superseded)."""
    if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features <= 0:
        raise ValueError('n_features must be a positive integer')
    if architecture in ('residual_mlp', 'mlp'):
        return nn.Sequential(nn.Linear(n_features, 128), nn.LayerNorm(128), nn.ReLU(),
                             nn.Dropout(.1), ResidualBlock(), ResidualBlock(), nn.Linear(128, 1))
    if architecture in ('transformer', 'tabular_transformer'):
        from models.neural.architectures import TabularTransformerClassifier
        return TabularTransformerClassifier(n_features)
    if architecture == 'snn':
        from models.neural.architectures import SNNClassifier
        return SNNClassifier(n_features)
    raise ValueError(f'Unknown classifier architecture: {architecture}')


def build_autoencoder(n_features):
    return nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(),
                         nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, n_features))


def prepare_values(values, names, numeric_clip=10., *, allow_nan=False):
    values = np.array(values, dtype=np.float32, order='C', copy=True)
    valid = (not np.isinf(values).any()) if allow_nan else np.isfinite(values).all()
    if values.ndim != 2 or values.shape[1] != len(names) or not valid:
        raise ValueError('Model features must be finite and match the saved feature order')
    columns = [i for i, name in enumerate(names) if name.startswith('numeric__')]
    if numeric_clip is not None:
        if not np.isfinite(numeric_clip) or numeric_clip <= 0:
            raise ValueError('Numeric clip must be positive or null')
        if allow_nan:
            for idx in columns:
                finite = np.isfinite(values[:, idx])
                values[finite, idx] = np.clip(values[finite, idx], -numeric_clip, numeric_clip)
        else:
            values[:, columns] = np.clip(values[:, columns], -numeric_clip, numeric_clip)
    return values


def score_values(values, classifier, novelty, names, batch_size=32768, numeric_clip=10., *, allow_nan=False, novelty_numeric_clip=None):
    values = prepare_values(values, names, numeric_clip, allow_nan=allow_nan)
    if isinstance(classifier, nn.Module):
        classifier.eval()
    else:
        from models.xgboost_final.tree_utils import score_tree
    if novelty is not None:
        novelty.eval()
    scores, errors = [], []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            x = torch.from_numpy(values[start:start + batch_size])
            ae_x = torch.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0) if allow_nan else x
            if novelty_numeric_clip is not None:
                ae_x = torch.clamp(ae_x, -float(novelty_numeric_clip), float(novelty_numeric_clip))
            if isinstance(classifier, nn.Module):
                scores.append(classifier(ae_x).flatten().numpy().astype(np.float64))
            else:
                scores.append(score_tree(classifier, x.numpy(), names, numeric_clip=numeric_clip, allow_nan=allow_nan))
            if novelty is not None:
                errors.append((novelty(ae_x) - ae_x).square().mean(1).numpy().astype(np.float64))
            else:
                errors.append(np.zeros(len(x), dtype=np.float64))
    return (np.concatenate(scores) if scores else np.empty(0),
            np.concatenate(errors) if errors else np.empty(0))


def load_detector(folder):
    folder = Path(folder)
    contract = json.loads((folder / 'contract.json').read_text(encoding='utf-8'))
    if contract.get('contract_version', 1) not in (1, 2, 3):
        raise ValueError('Unknown detector contract version')
    allow_nan = bool(contract.get('allow_nan', False) or contract.get('true_missing_to_nan', False))
    if contract.get('contract_version', 1) >= 3:
        if contract.get('alert_policy') not in ('classifier_only', 'hybrid_conservative', 'hybrid_full'):
            raise ValueError('Unsupported alert policy')
        if contract.get('measurement_policy') != 'explicit_profile_v1':
            raise ValueError('Unsupported measurement policy')
        prepare_values(np.empty((0,len(contract['model_features']))), contract['model_features'], contract.get('numeric_clip',10.), allow_nan=allow_nan)
    if contract.get('feature_profile', 'legacy') not in (
        'legacy', 'log_bytes', 'reliable_log_bytes', 'universal_true_missing'
    ):
        raise ValueError('Unknown saved feature profile')
    backend = contract.get('classifier_backend', 'mlp')
    if backend not in ('mlp', 'xgboost'):
        raise ValueError('Unknown classifier backend')
    architecture = contract.get('classifier_architecture', 'gbtree' if backend == 'xgboost' else 'mlp')
    if backend == 'mlp':
        if architecture not in ('mlp', 'residual_mlp', 'conv1d', 'transformer', 'gru', 'snn', 'gnn'):
            raise ValueError('Unknown or incompatible classifier architecture')
    elif architecture not in (None, 'gbtree', 'mlp'):
        raise ValueError('Unknown or incompatible classifier architecture')
    required = {'classifier.pt' if backend == 'mlp' else 'classifier.ubj',
                'preprocessor.joblib', 'preprocessor.json'}
    if 'novelty.pt' in contract.get('artifact_sha256', {}):
        required.add('novelty.pt')
    if not required.issubset(contract['artifact_sha256']):
        raise ValueError('Incomplete classifier artifact hashes')
    manifest = json.loads((folder / 'preprocessor.json').read_text(encoding='utf-8'))
    if bool(contract.get('context_requirements', {}).get('enabled', False)) != bool(manifest.get('include_context', False)):
        raise ValueError('Preprocessor context requirements differ from detector contract')
    profile = contract.get('feature_profile', 'legacy')
    manifest_profile = manifest.get('feature_profile', 'legacy')
    if profile != 'universal_true_missing' and manifest_profile != profile:
        raise ValueError('Preprocessor profile differs from detector contract')
    names = contract['model_features']
    if profile != 'legacy' and 'model_features' not in manifest:
        raise ValueError('Repaired preprocessor needs an ordered feature manifest')
    manifest_names = manifest.get('model_features', names)
    if contract.get('true_missing_to_nan', False):
        if not set(names).issubset(manifest_names):
            raise ValueError('Preprocessor feature names do not cover detector contract')
    elif manifest_names != names:
        raise ValueError('Preprocessor feature names differ from detector contract')
    if not names or len(names) != len(set(names)) or any(not isinstance(n, str) for n in names):
        raise ValueError('Invalid saved feature names')
    forbidden = {'label', 'attack_family', 'attack_category', 'attack_technique', 'source_dataset',
                 'timestamp', 'src_ip', 'dst_ip', 'is_synthetic'}
    if forbidden.intersection(names):
        raise ValueError('Metadata cannot be a predictor')
    if not np.isfinite(contract.get('threshold', np.nan)):
        raise ValueError('Invalid saved threshold')
    if 'novelty_threshold' in contract and contract['novelty_threshold'] is not None:
        if not np.isfinite(contract['novelty_threshold']):
            raise ValueError('Invalid saved threshold')
    for name, digest in contract['artifact_sha256'].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Artifact fingerprint mismatch: {name}')
    if backend == 'mlp':
        classifier = build_classifier(len(names), architecture)
        clf_state = torch.load(folder / 'classifier.pt', map_location='cpu', weights_only=True)
        if isinstance(clf_state, dict) and 'model' in clf_state:
            clf_state = clf_state['model']
        is_seq = isinstance(classifier, nn.Sequential)
        has_network = any(k.startswith('network.') for k in clf_state.keys())
        if is_seq and has_network:
            clf_state = {k[len('network.'):]: v for k, v in clf_state.items() if k.startswith('network.')}
        elif not is_seq and not has_network and hasattr(classifier, 'network'):
            clf_state = {f'network.{k}': v for k, v in clf_state.items()}
        classifier.load_state_dict(clf_state)
        classifier.eval()
    else:
        from models.xgboost_final.tree_utils import load_tree
        classifier = load_tree(folder / 'classifier.ubj')
    if (folder / 'novelty.pt').exists():
        novelty = build_autoencoder(len(names))
        nov_state = torch.load(folder / 'novelty.pt', map_location='cpu', weights_only=True)
        if isinstance(nov_state, dict) and 'model' in nov_state:
            nov_state = nov_state['model']
        flat_to_hier = {'0.': 'encoder.0.', '2.': 'encoder.2.', '4.': 'decoder.0.', '6.': 'decoder.2.'}
        hier_to_flat = {v: k for k, v in flat_to_hier.items()}
        has_hier = any(k.startswith(('encoder.', 'decoder.')) for k in nov_state.keys())
        is_seq = isinstance(novelty, nn.Sequential)
        if is_seq and has_hier:
            mapped = {}
            for k, v in nov_state.items():
                for p, tp in hier_to_flat.items():
                    if k.startswith(p):
                        mapped[tp + k[len(p):]] = v
                        break
                else:
                    mapped[k] = v
            nov_state = mapped
        elif not is_seq and not has_hier:
            mapped = {}
            for k, v in nov_state.items():
                for p, tp in flat_to_hier.items():
                    if k.startswith(p):
                        mapped[tp + k[len(p):]] = v
                        break
                else:
                    mapped[k] = v
            nov_state = mapped
        novelty.load_state_dict(nov_state)
        novelty.eval()
    else:
        novelty = None
    return {'classifier': classifier, 'novelty': novelty, 'contract': contract, 'folder': folder}


def predict_features(frame, detector, host_tracker=None, raw_context=None):
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError('Input must be a DataFrame with unique columns')
    contract = detector['contract']
    names = contract['model_features']
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f'Missing features: {sorted(missing)}')
    true_miss = bool(contract.get('true_missing_to_nan', False))
    allow_nan = bool(contract.get('allow_nan', False) or true_miss)
    clip = contract.get('numeric_clip', 10.) if (contract.get('contract_version', 1) >= 3 or allow_nan) else 10.
    if true_miss:
        from .universal_features import TRUE_MISSING_INDICATOR_PAIRS, apply_true_missingness
        missing_ind_pairs = [
            (col, miss_col)
            for col, miss_col in TRUE_MISSING_INDICATOR_PAIRS
            if col in names and miss_col not in frame.columns
        ]
        if missing_ind_pairs:
            has_nan = any(
                pd.to_numeric(frame[col], errors='coerce').isna().any()
                for col, _ in missing_ind_pairs
            )
            if not has_nan:
                missing_cols = ', '.join(miss_col for _, miss_col in missing_ind_pairs)
                warnings.warn(
                    f'Missing indicator columns ({missing_cols}) for true_missing_to_nan detector '
                    'while paired numeric columns contain no NaNs; imputed zeros will not be converted to NaN.',
                    UserWarning,
                    stacklevel=2,
                )
        raw_values = apply_true_missingness(
            frame,
            names,
            numeric_clip=clip,
            true_missing_to_nan=True,
            zero_byte_threshold=contract.get('zero_byte_threshold'),
            mask_zero_bytes=bool(contract.get('mask_zero_bytes', False)),
        )
    else:
        raw_values = frame[names].to_numpy()
    scores, errors = score_values(
        raw_values,
        detector['classifier'],
        detector['novelty'],
        names,
        numeric_clip=clip,
        allow_nan=allow_nan,
        novelty_numeric_clip=contract.get('novelty_numeric_clip', clip),
    )
    boosts = np.zeros(len(scores), dtype=np.float64)
    if host_tracker is not None:
        source_df = raw_context if raw_context is not None else frame
        if 'src_ip' in source_df.columns:
            src_ips = source_df['src_ip'].to_numpy()
            dst_ports = source_df['dst_port'].to_numpy() if 'dst_port' in source_df.columns else [None] * len(src_ips)
            timestamps = source_df['timestamp'].to_numpy() if 'timestamp' in source_df.columns else [None] * len(src_ips)
            syn_flags = source_df['syn_flag'].to_numpy() if 'syn_flag' in source_df.columns else [False] * len(src_ips)
            ack_flags = source_df['ack_flag'].to_numpy() if 'ack_flag' in source_df.columns else [False] * len(src_ips)
            for idx in range(len(scores)):
                is_syn_only = bool(syn_flags[idx]) and not bool(ack_flags[idx])
                _, boost = host_tracker.observe(src_ips[idx], dst_ports[idx], timestamps[idx], is_syn_only=is_syn_only)
                boosts[idx] = boost
            scores = scores + boosts
    attack = scores >= contract['threshold']
    nov_thr = contract.get('novelty_threshold')
    unknown = (errors >= nov_thr) if (nov_thr is not None and detector.get('novelty') is not None) else np.zeros(len(scores), dtype=bool)
    guardrail = contract.get('behavioral_guardrail', {})
    if guardrail.get('enabled', False):
        low_thr = float(guardrail.get('low_threshold', -1.5))
        frac_max = float(guardrail.get('fwd_packet_fraction_max', 0.5))
        proto_name = guardrail.get('protocol_feature', 'protocol__protocol_tcp')
        dur_max = guardrail.get('duration_max', None)
        exclude_ports = guardrail.get('exclude_dst_ports', None)
        exclude_src_ports = guardrail.get('exclude_src_ports') or []
        raw_frac_max = guardrail.get('raw_fwd_packet_fraction_max')

        tcp_idx = names.index(proto_name) if proto_name in names else None
        frac_idx = names.index('numeric__fwd_packet_fraction') if 'numeric__fwd_packet_fraction' in names else None
        dur_idx = names.index('numeric__duration') if ('numeric__duration' in names and dur_max is not None) else None
        dst_idx = names.index('numeric__dst_port') if ('numeric__dst_port' in names and exclude_ports) else None

        if tcp_idx is not None and frac_idx is not None:
            is_proto = (raw_values[:, tcp_idx] == 1.0)
            low_frac = (raw_values[:, frac_idx] <= frac_max)
            guard_cond = (scores >= low_thr) & is_proto & low_frac
            if dur_idx is not None:
                guard_cond = guard_cond & (raw_values[:, dur_idx] <= float(dur_max))
            source_df = raw_context if raw_context is not None else frame
            if raw_frac_max is not None and {'fwd_packets', 'bwd_packets'}.issubset(source_df.columns):
                fwd = pd.to_numeric(source_df['fwd_packets'], errors='coerce').to_numpy(dtype=np.float64)
                bwd = pd.to_numeric(source_df['bwd_packets'], errors='coerce').to_numpy(dtype=np.float64)
                total = fwd + bwd
                valid = np.isfinite(fwd) & np.isfinite(bwd) & (total > 0)
                raw_frac = fwd / np.where(valid, total, 1.0)
                guard_cond = guard_cond & valid & (raw_frac <= float(raw_frac_max))
            if exclude_ports:
                if 'dst_port' in source_df.columns:
                    ports = pd.to_numeric(source_df['dst_port'], errors='coerce')
                    guard_cond = guard_cond & (~ports.isin(exclude_ports).to_numpy())
                elif dst_idx is not None:
                    for p in exclude_ports:
                        target_z = (p - 10729.013605496308) / 18345.44973036683
                        guard_cond = guard_cond & ~(np.abs(raw_values[:, dst_idx] - target_z) < 1e-3)
            if exclude_src_ports and 'src_port' in source_df.columns:
                src_ports = pd.to_numeric(source_df['src_port'], errors='coerce')
                guard_cond = guard_cond & (~src_ports.isin(exclude_src_ports).to_numpy())
            attack = attack | guard_cond
    alert_policy = contract.get('alert_policy', 'classifier_only')
    if alert_policy == 'hybrid_full':
        alert = attack | unknown
    elif alert_policy == 'hybrid_conservative':
        p05 = float(contract.get('operating_points', {}).get('default_p05', 0.0))
        alert = attack | (unknown & (scores >= p05))
    else:
        alert = attack

    alert_level = np.where(
        attack & unknown,
        'critical_hybrid',
        np.where(attack, 'known_threat', np.where(unknown, 'novel_anomaly', 'none')),
    )

    result = pd.DataFrame(
        {
            'attack_score': scores,
            'label': attack.astype(np.uint8),
            'novelty_score': errors,
            'is_unknown': unknown,
            'status': np.where(attack, 'attack', np.where(unknown, 'suspicious', 'benign')),
        },
        index=frame.index,
    )
    if host_tracker is not None:
        result['scan_risk_boost'] = boosts
    if contract.get('contract_version', 1) >= 3:
        result['alert'] = alert
        result['alert_level'] = alert_level
    return result


def validate_measurements(frame, measurement_profile=None):
    """Report raw-flow compatibility without using dataset identity as evidence.

    captured_payload_v1 is a caller declaration about measured byte semantics,
    not a dataset name. Unknown and sequence-derived counters require evidence.
    """
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError('Input must be a DataFrame with unique columns')
    allowed = {'captured_payload_v1', 'sequence_payload_v1', 'unknown'}
    profile = measurement_profile or 'unknown'
    if profile not in allowed: raise ValueError('Unknown measurement profile')
    result = pd.DataFrame({'scorable': True, 'reason': ''}, index=frame.index)
    if profile == 'captured_payload_v1': return result
    for name in ('fwd_ip_bytes', 'bwd_ip_bytes'):
        if name not in frame:
            result['scorable'] = False
            result['reason'] = 'missing_counter_evidence'
            return result
        values = pd.to_numeric(frame[name], errors='coerce').to_numpy(dtype=float,na_value=np.nan)
        invalid = ~(np.isfinite(values) & (values >= 0) & (values % 1 == 0))
        result.loc[invalid,'scorable'] = False
        result.loc[invalid,'reason'] = 'invalid_counter_evidence'
    return result


def _require_reliable_flow_evidence(frame):
    """Do not silently score ToN rows with a different byte representation."""
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError('Input must be a DataFrame with unique columns')
    if 'source_dataset' in frame:
        source = frame['source_dataset'].astype('string').str.strip()
        unknown_source = source.isna() | source.eq('').fillna(False)
        ton = source.str.replace('\\', '/', regex=False).str.lower().str.startswith(
            'processed_network_dataset/', na=False)
        needs_evidence = (unknown_source | ton).to_numpy(dtype=bool)
    else:
        needs_evidence = np.ones(len(frame), dtype=bool)
    if not needs_evidence.any():
        return
    required = ('fwd_ip_bytes', 'bwd_ip_bytes')
    if any(name not in frame for name in required):
        raise ValueError('ToN or unidentified flows require fwd_ip_bytes and bwd_ip_bytes counter evidence; '
                         'supply source_dataset for known non-ToN flows')
    for name in required:
        values = pd.to_numeric(frame.loc[needs_evidence, name], errors='coerce').to_numpy(
            dtype=np.float64, na_value=np.nan)
        if not (np.isfinite(values) & (values >= 0) & (values % 1 == 0)).all():
            raise ValueError(f'ToN or unidentified flows require valid {name} counter evidence')


def _prepare_flow_frame(frame, names, contract):
    """Fill unreferenced canonical columns with NaN only for non-byte universal feature contracts."""
    if not contract.get('true_missing_to_nan', False):
        return frame
    from .universal_features import UNIVERSAL_BEHAVIORAL_FEATURES, UNIVERSAL_REQUIRED_RAW_COLS
    if not set(names).issubset(UNIVERSAL_BEHAVIORAL_FEATURES):
        return frame
    from data.preProcessing.feature_engineering.pipeline import BASE_NUMERIC
    missing_required = [col for col in UNIVERSAL_REQUIRED_RAW_COLS if col not in frame.columns]
    if missing_required:
        return frame
    optional_missing = [col for col in BASE_NUMERIC if col not in frame.columns]
    if not optional_missing:
        return frame
    work = frame.copy()
    for col in optional_missing:
        work[col] = np.nan
    return work


def predict_flows(frame, detector, measurement_profile=None, host_tracker=None):
    try:
        import data.preProcessing.feature_engineering.pipeline
    except ImportError:
        root = Path(__file__).resolve().parents[4]
        if str(root) not in sys.path:
            sys.path.append(str(root))
    pipeline = joblib.load(detector['folder'] / 'preprocessor.joblib')
    expected = detector['contract'].get('feature_profile', 'legacy')
    actual = ('reliable_log_bytes' if getattr(pipeline, 'counter_reliability', False)
              else 'log_bytes' if getattr(pipeline, 'log_byte_features', False) else 'legacy')
    if expected != 'universal_true_missing' and actual != expected:
        raise ValueError('Preprocessor feature profile mismatch')
    if bool(getattr(pipeline, 'include_context', False)) != bool(detector['contract'].get('context_requirements', {}).get('enabled', False)):
        raise ValueError('Preprocessor context requirements mismatch')
    if measurement_profile is not None:
        validation = validate_measurements(frame, measurement_profile)
        if not validation.scorable.all():
            raise ValueError('Unscorable flows: ' + ', '.join(sorted(set(validation.loc[~validation.scorable, 'reason']))))
    elif expected == 'reliable_log_bytes' and not detector['contract'].get('allow_unreliable_byte_flows', False):
        if detector['contract'].get('contract_version', 1) >= 3:
            validation = validate_measurements(frame, measurement_profile)
            if not validation.scorable.all():
                raise ValueError('Unscorable flows: ' + ', '.join(sorted(set(validation.loc[~validation.scorable,'reason']))))
        else:
            _require_reliable_flow_evidence(frame)
    names = detector['contract']['model_features']
    pipeline_out = list(pipeline.get_feature_names_out())
    prepared_frame = _prepare_flow_frame(frame, names, detector['contract'])
    if detector['contract'].get('true_missing_to_nan', False) or expected == 'universal_true_missing':
        if not set(names).issubset(pipeline_out):
            raise ValueError('Preprocessor feature order mismatch')
        transformed = pd.DataFrame(pipeline.transform(prepared_frame), columns=pipeline_out, index=frame.index)
    elif pipeline_out != names:
        raise ValueError('Preprocessor feature order mismatch')
    else:
        transformed = pd.DataFrame(pipeline.transform(prepared_frame), columns=names, index=frame.index)

    if host_tracker is not None:
        return predict_features(transformed, detector, host_tracker=host_tracker, raw_context=frame)
    return predict_features(transformed, detector)
