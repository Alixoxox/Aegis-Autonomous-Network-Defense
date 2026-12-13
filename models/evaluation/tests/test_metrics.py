import numpy as np

from models.evaluation.metrics import binary_metrics, evaluate_predictions


def test_binary_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = binary_metrics(y, scores, 0.5)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["tn"] == 2
    assert metrics["fn"] == 0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["fpr"] == 0.0
    assert metrics["auroc"] == 1.0


def test_grouped_evaluation_reports_macro_and_ci():
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.2, 0.3, 0.7, 0.8])
    groups = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    report = evaluate_predictions(y, scores, groups, 0.5, bootstrap_iterations=20)
    assert report["overall"]["f1"] == 1.0
    assert report["grouped"]["macro"]["recall"] == 1.0
    assert set(report["bootstrap_ci_95"]) == {"recall", "f1", "fpr", "auroc"}
