"""Tests for Person 2 preprocessing. Run from ECG_Preprocessing/:

    python -m pytest tests/ -q      (or: python tests/test_pipeline.py)

The prepare_data tests need only numpy/pandas. The pipeline tests need
torch + wfdb and are skipped when they are not installed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import prepare_data as prep  # noqa: E402

rng = np.random.default_rng(0)


def test_validate_signal_accepts_good_record():
    signal = rng.normal(size=(12, 1000)).astype(np.float32)
    assert prep.validate_signal(signal).shape == (12, 1000)
    # One flat lead is real data (PTB-XL train record 12722, flat V5)
    # and must pass; only an all-flat record is rejected.
    signal[10] = 0
    assert prep.validate_signal(signal).shape == (12, 1000)


def test_validate_signal_rejects_bad_records():
    for bad in [np.zeros((12, 999), dtype=np.float32),          # wrong length
                np.zeros((11, 1000), dtype=np.float32),         # missing lead
                np.full((12, 1000), np.nan, dtype=np.float32),  # NaNs
                np.zeros((12, 1000), dtype=np.float32)]:        # all flat
        try:
            prep.validate_signal(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_normalization_stats_match_numpy():
    signals = [rng.normal(loc=i, scale=1 + i / 10, size=(12, 1000))
               .astype(np.float32) for i in range(5)]
    mean, std = prep.compute_normalization_stats(
        range(len(signals)), lambda i: signals[i])
    stacked = np.concatenate(signals, axis=1)
    assert np.allclose(mean, stacked.mean(axis=1), atol=1e-5)
    assert np.allclose(std, stacked.std(axis=1), atol=1e-5)


def test_splits_are_patient_disjoint_and_complete():
    metadata = prep.default_metadata_path()
    if not metadata.exists():
        return  # repo layout without person_1 metadata; nothing to check
    labelled = prep.load_labelled(metadata)
    splits = prep.split_frames(labelled)  # asserts overlap/completeness
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 17084, "validation": 2146, "test": 2158}
    for frame in splits.values():
        assert (frame[prep.TARGET_CLASSES].sum(axis=1) > 0).all()


def test_pipeline_dataset_contract():
    try:
        import torch  # noqa: F401
        import wfdb  # noqa: F401
    except ImportError:
        print("SKIP pipeline test (torch/wfdb not installed)")
        return
    import ecg_data_pipeline as pipe
    from unittest.mock import patch

    frame = pd.DataFrame([{
        "signal_path": "00000/00001_lr",
        **{c: int(c == "MI") for c in pipe.TARGET_CLASSES},
    }])
    dataset = pipe.ECGDataset(frame, Path("/tmp"), pipe.TARGET_CLASSES,
                              pipe.channel_mean, pipe.channel_std)

    class FakeRecord:
        sig_name = pipe.LEAD_NAMES
        p_signal = rng.normal(size=(1000, 12)).astype(np.float32)

    with patch.object(Path, "exists", return_value=True), \
            patch.object(pipe.wfdb, "rdrecord", return_value=FakeRecord()):
        signal, labels = dataset[0]
    assert tuple(signal.shape) == (12, 1000)
    assert labels.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    expected = (FakeRecord.p_signal.T - pipe.channel_mean.numpy()[:, None]) \
        / (pipe.channel_std.numpy()[:, None] + 1e-8)
    assert np.allclose(signal.numpy(), expected, atol=1e-6)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
