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
    classifier.eval()
    novelty.eval()
    scores, errors = [], []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            x = torch.from_numpy(values[start:start + batch_size])
            scores.append(classifier(x).flatten().numpy().astype(np.float64))
            errors.append((novelty(x) - x).square().mean(1).numpy().astype(np.float64))
    return (np.concatenate(scores) if scores else np.empty(0),
            np.concatenate(errors) if errors else np.empty(0))


def load_detector(folder):
    folder = Path(folder)
    contract = json.loads((folder / 'contract.json').read_text(encoding='utf-8'))
    names = contract['model_features']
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
    classifier, novelty = build_classifier(len(names)), build_autoencoder(len(names))
    classifier.load_state_dict(torch.load(folder / 'classifier.pt', map_location='cpu', weights_only=True))
    novelty.load_state_dict(torch.load(folder / 'novelty.pt', map_location='cpu', weights_only=True))
    classifier.eval(); novelty.eval()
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


def predict_flows(frame, detector):
    root = Path(__file__).resolve().parents[2]
    for path in (root, root / 'data/preProcessing'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    pipeline = joblib.load(detector['folder'] / 'preprocessor.joblib')
    names = detector['contract']['model_features']
    if list(pipeline.get_feature_names_out()) != names:
        raise ValueError('Preprocessor feature order mismatch')
    return predict_features(pd.DataFrame(pipeline.transform(frame), columns=names, index=frame.index), detector)
