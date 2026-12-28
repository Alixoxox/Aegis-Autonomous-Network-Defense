"""Reloadable binary flow detection. Attack scores are margins, not probabilities."""

import hashlib
from data.preProcessing.utils.hashing import sha256_stream
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd


def _validate_detector(detector):
    if not isinstance(detector, dict):
        raise ValueError("Detector must be a plain dictionary")
    required = {
        "classifier", "model_features", "threshold", "score_type",
        "preprocessor_manifest_sha256", "preprocessor_sha256",
    }
    missing = required - detector.keys()
    if missing:
        raise ValueError(f"Missing detector fields: {sorted(missing)}")
    names = detector["model_features"]
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("model_features must be a nonempty list of unique column names")
    classifier = detector["classifier"]
    if not callable(getattr(classifier, "decision_function", None)):
        raise ValueError("Classifier must provide decision_function")
    if not np.array_equal(getattr(classifier, "classes_", None), [0, 1]):
        raise ValueError("Classifier classes must be [0, 1] (benign, attack)")
    if getattr(classifier, "n_features_in_", len(names)) != len(names):
        raise ValueError("Classifier feature count differs from model_features")
    if hasattr(classifier, "feature_names_in_") and list(classifier.feature_names_in_) != names:
        raise ValueError("Classifier feature order differs from model_features")
    threshold = detector["threshold"]
    if (not isinstance(threshold, (int, float, np.integer, np.floating))
            or isinstance(threshold, (bool, np.bool_)) or not np.isfinite(threshold)):
        raise ValueError("threshold must be a finite number")
    if detector["score_type"] != "decision_function":
        raise ValueError("score_type must be decision_function")
    for key in ("preprocessor_manifest_sha256", "preprocessor_sha256"):
        value = detector[key]
        if (not isinstance(value, str) or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value.lower())):
            raise ValueError(f"{key} must be a SHA256 hexadecimal digest")
    return detector


def load_detector(path):
    """Load a trusted joblib bundle and validate its binary margin-score contract."""
    return _validate_detector(joblib.load(path))


def predict_features(frame, detector):
    """Score transformed features; attack_score is not a calibrated probability.

    Only the saved ordered model features enter the classifier. Label 1 means
    the decision margin is greater than or equal to the saved threshold.
    """
    _validate_detector(detector)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate input columns")
    names = detector["model_features"]
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    selected = frame.loc[:, names]
    try:
        values = selected.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError("Model features must be finite numeric values") from error
    if not np.isfinite(values).all():
        raise ValueError("Model features contain non-finite values")
    if len(frame):
        classifier = detector["classifier"]
        inputs = selected if hasattr(classifier, "feature_names_in_") else values
        scores = np.asarray(classifier.decision_function(inputs), dtype=np.float64)
        if scores.shape != (len(frame),) or not np.isfinite(scores).all():
            raise ValueError("Classifier returned invalid or non-finite binary scores")
    else:
        scores = np.empty(0, dtype=np.float64)
    return pd.DataFrame({
        "attack_score": scores,
        "label": (scores >= detector["threshold"]).astype(np.int8),
    }, index=frame.index)


def predict_flows(frame, detector, preprocessor_path):
    """Transform canonical flows without refitting, then return margin predictions.

    Load only trusted joblib files. The preprocessor must match the exact bytes
    recorded in the detector and expose the same ordered feature names.
    """
    _validate_detector(detector)
    path = Path(preprocessor_path)
    with path.open("rb") as stream:
        digest = sha256_stream(stream)
    if digest != detector["preprocessor_sha256"].lower():
        raise ValueError("Preprocessor SHA256 differs from detector bundle")
    # Saved custom transformers use the importable feature_engineering package.
    repo_root = Path(__file__).resolve().parents[2]
    for package_root in (repo_root, repo_root / "data" / "preProcessing"):
        if str(package_root) not in sys.path:
            sys.path.insert(0, str(package_root))
    preprocessor = joblib.load(path)
    names = list(preprocessor.get_feature_names_out())
    if names != detector["model_features"]:
        raise ValueError("Preprocessor feature order differs from detector bundle")
    values = preprocessor.transform(frame)
    if values.shape != (len(frame), len(names)):
        raise ValueError("Preprocessor returned an invalid feature shape")
    features = pd.DataFrame(values, columns=names, index=frame.index)
    return predict_features(features, detector)
