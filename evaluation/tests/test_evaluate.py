"""Tests for Person 7 evaluation logic (synthetic data, fast).
Run: python evaluation/tests/test_evaluate.py (or pytest).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import bootstrap_selection, metrics, tune_thresholds  # noqa: E402

rng = np.random.default_rng(0)


def _toy(n=400):
    y = (rng.random((n, 5)) < [0.45, 0.25, 0.25, 0.23, 0.12]).astype(int)
    p = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.18, (n, 5)), 0.01, 0.99)
    return y, p


def test_tune_thresholds_grid_and_gain():
    y, p = _toy()
    thr = tune_thresholds(y, p)
    assert thr.shape == (5,)
    assert ((thr >= 0.05) & (thr <= 0.95)).all()
    # tuned thresholds must not do worse than 0.5 on the tuning split
    assert metrics(y, p, thr)["macro_f1"] >= \
        metrics(y, p, np.full(5, 0.5))["macro_f1"] - 1e-9


def test_metrics_perfect_predictions():
    y, _ = _toy()
    m = metrics(y, y.astype(float), np.full(5, 0.5))
    assert m["macro_f1"] == 1.0 and m["macro_auroc"] == 1.0
    assert m["exact_match_accuracy"] == 1.0


def test_bootstrap_selection_ties_identical_models():
    y, p = _toy()
    patients = np.repeat(np.arange(200), 2)[:len(y)]
    sel = bootstrap_selection(y, {"a": p, "b": p.copy()}, patients,
                              n_boot=50, seed=1)
    assert set(sel["tied_models"]) == {"a", "b"}
    low, high = sel["auprc_diff_ci95_vs_top"][
        "b" if sel["top_auprc_model"] == "a" else "a"]
    assert low <= 0 <= high


if __name__ == "__main__":
    test_tune_thresholds_grid_and_gain()
    print("PASS test_tune_thresholds_grid_and_gain")
    test_metrics_perfect_predictions()
    print("PASS test_metrics_perfect_predictions")
    test_bootstrap_selection_ties_identical_models()
    print("PASS test_bootstrap_selection_ties_identical_models")
    print("\nAll 3 tests passed.")
