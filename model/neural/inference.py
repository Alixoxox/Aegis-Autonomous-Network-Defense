"""Reloadable flow IDS. Scores are logits/reconstruction errors, not probabilities."""
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


def build_classifier(n_features):
    layers = []
    for width in (128, 64, 32):
        layers.extend([nn.Linear(n_features, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(.1)])
        n_features = width
    return nn.Sequential(*layers, nn.Linear(n_features, 1))


def build_autoencoder(n_features):
    return nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(),
                         nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, n_features))


def prepare_values(values, names):
    values = np.array(values, dtype=np.float32, order='C', copy=True)
    if values.ndim != 2 or values.shape[1] != len(names) or not np.isfinite(values).all():
        raise ValueError('Model features must be finite and match the saved feature order')
    columns = [i for i, name in enumerate(names) if name.startswith('numeric__')]
    values[:, columns] = np.clip(values[:, columns], -10, 10)
    return values


def score_values(values, classifier, novelty, names, batch_size=32768):
    values = prepare_values(values, names)
    if isinstance(classifier, nn.Module):
        classifier.eval()
    else:
        from .tree_baseline import score_tree
    novelty.eval()
    scores, errors = [], []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            x = torch.from_numpy(values[start:start + batch_size])
            if isinstance(classifier, nn.Module):
                scores.append(classifier(x).flatten().numpy().astype(np.float64))
            else:
                scores.append(score_tree(classifier, x.numpy(), names))
            errors.append((novelty(x) - x).square().mean(1).numpy().astype(np.float64))
    return (np.concatenate(scores) if scores else np.empty(0),
            np.concatenate(errors) if errors else np.empty(0))


def load_detector(folder):
    folder = Path(folder)
    contract = json.loads((folder / 'contract.json').read_text(encoding='utf-8'))
    if contract.get('feature_profile', 'legacy') not in ('legacy', 'log_bytes', 'reliable_log_bytes'):
        raise ValueError('Unknown saved feature profile')
    backend = contract.get('classifier_backend', 'mlp')
    if backend not in ('mlp', 'xgboost'):
        raise ValueError('Unknown classifier backend')
    required = {'classifier.pt' if backend == 'mlp' else 'classifier.ubj',
                'novelty.pt', 'preprocessor.joblib', 'preprocessor.json'}
    if not required.issubset(contract['artifact_sha256']):
        raise ValueError('Incomplete classifier artifact hashes')
    manifest = json.loads((folder / 'preprocessor.json').read_text(encoding='utf-8'))
    if manifest.get('feature_profile', 'legacy') != contract.get('feature_profile', 'legacy'):
        raise ValueError('Preprocessor profile differs from detector contract')
    names = contract['model_features']
    if contract.get('feature_profile', 'legacy') != 'legacy' and 'model_features' not in manifest:
        raise ValueError('Repaired preprocessor needs an ordered feature manifest')
    if manifest.get('model_features', names) != names:
        raise ValueError('Preprocessor feature names differ from detector contract')
    if not names or len(names) != len(set(names)) or any(not isinstance(n, str) for n in names):
        raise ValueError('Invalid saved feature names')
    forbidden = {'label', 'attack_family', 'attack_category', 'attack_technique', 'source_dataset',
                 'timestamp', 'src_ip', 'dst_ip', 'is_synthetic'}
    if forbidden.intersection(names):
        raise ValueError('Metadata cannot be a predictor')
    if not all(np.isfinite(contract[key]) for key in ('threshold', 'novelty_threshold')):
        raise ValueError('Invalid saved threshold')
    for name, digest in contract['artifact_sha256'].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Artifact fingerprint mismatch: {name}')
    if backend == 'mlp':
        classifier = build_classifier(len(names))
        classifier.load_state_dict(torch.load(folder / 'classifier.pt', map_location='cpu', weights_only=True))
        classifier.eval()
    else:
        from .tree_baseline import load_tree
        classifier = load_tree(folder / 'classifier.ubj')
    novelty = build_autoencoder(len(names))
    novelty.load_state_dict(torch.load(folder / 'novelty.pt', map_location='cpu', weights_only=True))
    novelty.eval()
    return {'classifier': classifier, 'novelty': novelty, 'contract': contract, 'folder': folder}


def predict_features(frame, detector):
    if not isinstance(frame, pd.DataFrame) or frame.columns.duplicated().any():
        raise ValueError('Input must be a DataFrame with unique columns')
    contract = detector['contract']
    names = contract['model_features']
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f'Missing features: {sorted(missing)}')
    scores, errors = score_values(frame[names].to_numpy(), detector['classifier'], detector['novelty'], names)
    attack, unknown = scores >= contract['threshold'], errors >= contract['novelty_threshold']
    return pd.DataFrame({'attack_score': scores, 'label': attack.astype(np.uint8),
                         'novelty_score': errors, 'is_unknown': unknown,
                         'status': np.where(attack, 'attack', np.where(unknown, 'suspicious', 'benign'))},
                        index=frame.index)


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


def predict_flows(frame, detector):
    root = Path(__file__).resolve().parents[2]
    for path in (root, root / 'data/preProcessing'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    pipeline = joblib.load(detector['folder'] / 'preprocessor.joblib')
    expected = detector['contract'].get('feature_profile', 'legacy')
    actual = ('reliable_log_bytes' if getattr(pipeline, 'counter_reliability', False)
              else 'log_bytes' if getattr(pipeline, 'log_byte_features', False) else 'legacy')
    if actual != expected:
        raise ValueError('Preprocessor feature profile mismatch')
    if expected == 'reliable_log_bytes':
        _require_reliable_flow_evidence(frame)
    names = detector['contract']['model_features']
    if list(pipeline.get_feature_names_out()) != names:
        raise ValueError('Preprocessor feature order mismatch')
    return predict_features(pd.DataFrame(pipeline.transform(frame), columns=names, index=frame.index), detector)
