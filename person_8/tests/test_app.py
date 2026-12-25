"""Tests for Person 8 app integration.
Run: python person_8/tests/test_app.py (or pytest).
Real-model tests need torch and the repo layout (Cnn_model/,
ECG_Preprocessing/, evaluation/ next to person_8/); they are skipped
with a message if the checkpoint is not found.
"""

import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PERSON8 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PERSON8))

from model_integration import (  # noqa: E402
    CLASSES, LEAD_NAMES, ECGPredictor, ECGValidationError,
    generate_sample_ecg, parse_uploaded_file, validate_and_prepare)

EXPECTED_THRESHOLDS = {"NORM": 0.52, "MI": 0.64, "STTC": 0.71,
                       "CD": 0.75, "HYP": 0.69}


def test_sample_signal_shape():
    signal = generate_sample_ecg()
    assert signal.shape == (12, 1000) and np.isfinite(signal).all()


def test_csv_roundtrip_and_lead_reorder():
    signal = generate_sample_ecg()
    shuffled = list(reversed(LEAD_NAMES))
    csv = pd.DataFrame(signal[::-1].T, columns=shuffled).to_csv(index=False)
    raw = parse_uploaded_file("ecg.csv", csv.encode())
    prepared, warnings = validate_and_prepare(raw, sampling_rate=100)
    assert prepared.shape == (12, 1000) and warnings == []
    assert np.allclose(prepared, signal, atol=1e-5)


def test_csv_500hz_is_resampled():
    signal = np.repeat(generate_sample_ecg(), 5, axis=1)
    csv = pd.DataFrame(signal.T, columns=LEAD_NAMES).to_csv(index=False)
    prepared, warnings = validate_and_prepare(
        parse_uploaded_file("ecg500.csv", csv.encode()), sampling_rate=500)
    assert prepared.shape == (12, 1000)
    assert any("Resampled" in w for w in warnings)


def test_npy_and_invalid_inputs():
    buf = io.BytesIO()
    np.save(buf, generate_sample_ecg().T)
    prepared, _ = validate_and_prepare(
        parse_uploaded_file("ecg.npy", buf.getvalue()), sampling_rate=100)
    assert prepared.shape == (12, 1000)
    for bad in [np.zeros((1000, 3)), np.zeros((12, 1000)),
                np.full((12, 1000), np.nan)]:
        try:
            validate_and_prepare(bad, sampling_rate=100)
        except ECGValidationError:
            pass
        else:
            raise AssertionError("expected ECGValidationError")


def test_demo_mode_with_empty_explicit_dir():
    with tempfile.TemporaryDirectory() as empty:
        predictor = ECGPredictor(model_dir=empty)
    result = predictor.predict(generate_sample_ecg())
    assert result.mode == "demo"
    assert list(result.probabilities) == CLASSES
    assert all(0.0 <= p <= 1.0 for p in result.probabilities.values())


def test_real_model_thresholds_and_examples():
    predictor = ECGPredictor()
    if predictor.mode != "model":
        print("SKIP real-model test (checkpoint not found):",
              predictor.load_warnings)
        return
    assert predictor.thresholds == [EXPECTED_THRESHOLDS[c] for c in CLASSES], \
        predictor.thresholds
    assert predictor.load_warnings == [], predictor.load_warnings
    examples = json.loads(
        (PERSON8 / "sample_data" / "examples.json").read_text())
    for fname, meta in examples.items():
        raw = parse_uploaded_file(
            fname, (PERSON8 / "sample_data" / fname).read_bytes())
        signal, warnings = validate_and_prepare(raw, sampling_rate=100)
        result = predictor.predict(signal)
        assert result.mode == "model" and result.warnings == []
        # End-to-end: app probabilities must match Person 7 evaluation
        # probabilities for the same test record.
        for cls in CLASSES:
            assert abs(result.probabilities[cls]
                       - meta["expected_probabilities"][cls]) < 2e-3, \
                (fname, cls, result.probabilities[cls],
                 meta["expected_probabilities"][cls])
        assert set(result.predicted) == set(meta["true_labels"]), \
            (fname, result.predicted, meta["true_labels"])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("\nAll tests passed.")
