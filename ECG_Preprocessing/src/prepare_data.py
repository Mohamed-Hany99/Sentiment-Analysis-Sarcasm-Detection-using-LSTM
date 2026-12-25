"""
Reproducible data preparation for Person 2 (Preprocessing & Data Pipeline).

What it does
------------
1. Reads Person 1's labelled metadata (person_1/metadata_labels.csv).
2. Drops the 411 records with no diagnostic superclass -> 21,388 records.
3. Splits by the official PTB-XL strat_fold (train 1-8 / val 9 / test 10)
   and asserts zero patient overlap between splits.
4. Adds signal_path / signal_exists for the 100 Hz WFDB records.
5. Computes per-lead normalization mean/std on the TRAINING split only
   (streaming, one record at a time) and writes:
       processed/train.csv, validation.csv, test.csv
       processed/normalization_stats.npz   (channel_mean, channel_std)
       processed/project_info.json

Usage
-----
    # Validate metadata/splits against the committed processed CSVs
    # (no signal files needed):
    python src/prepare_data.py --check-only

    # Full regeneration (needs PTB-XL records100 under data/records100/):
    python src/prepare_data.py

Download the signals first (see README.md), e.g.:
    aws s3 sync --no-sign-request \
        s3://physionet-open/ptb-xl/1.0.3/records100 data/records100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_SHAPE = (12, 1000)  # 12 leads x 10 s at 100 Hz

HERE = Path(__file__).resolve().parent
PREPROCESSING_ROOT = HERE.parent
REPO_ROOT = PREPROCESSING_ROOT.parent


def default_metadata_path() -> Path:
    for candidate in (REPO_ROOT / "person_1" / "metadata_labels.csv",
                      REPO_ROOT / "metadata_labels.csv"):
        if candidate.exists():
            return candidate
    return REPO_ROOT / "person_1" / "metadata_labels.csv"


def load_labelled(metadata_path: Path) -> pd.DataFrame:
    """Person 1 metadata -> only records with at least one superclass."""
    df = pd.read_csv(metadata_path, low_memory=False)
    missing = [c for c in TARGET_CLASSES + ["ecg_id", "patient_id",
               "strat_fold", "filename_lr"] if c not in df.columns]
    if missing:
        raise ValueError(f"Metadata is missing columns: {missing}")
    assert df["ecg_id"].is_unique, "duplicated ecg_id in metadata"
    assert set(df[TARGET_CLASSES].values.ravel()) <= {0, 1}, \
        "labels must be binary 0/1"
    labelled = df[df[TARGET_CLASSES].sum(axis=1) > 0].copy()
    return labelled


def split_frames(labelled: pd.DataFrame) -> dict[str, pd.DataFrame]:
    splits = {
        "train": labelled[labelled["strat_fold"].between(1, 8)],
        "validation": labelled[labelled["strat_fold"] == 9],
        "test": labelled[labelled["strat_fold"] == 10],
    }
    total = sum(len(part) for part in splits.values())
    assert total == len(labelled), \
        f"splits cover {total} of {len(labelled)} labelled records"
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(splits[a]["patient_id"]) & set(splits[b]["patient_id"])
            assert not overlap, f"patient leakage between {a} and {b}: {len(overlap)}"
    return {name: part.reset_index(drop=True) for name, part in splits.items()}


def add_signal_paths(frame: pd.DataFrame, signals_dir: Path) -> pd.DataFrame:
    frame = frame.drop(columns=["superclasses"], errors="ignore").copy()
    frame["signal_path"] = frame["filename_lr"].str.replace(
        "records100/", "", regex=False)
    frame["signal_exists"] = [
        (signals_dir / f"{path}.hea").exists()
        and (signals_dir / f"{path}.dat").exists()
        for path in frame["signal_path"]
    ]
    return frame


def validate_signal(signal: np.ndarray, source: str = "record") -> np.ndarray:
    """Return signal as float32 (12, 1000) or raise a clear error."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"{source}: expected signal shape {EXPECTED_SHAPE}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{source}: signal contains NaN/Inf values")
    if np.all(arr.std(axis=1) == 0):
        raise ValueError(f"{source}: all 12 leads are flat")
    return arr


def compute_normalization_stats(signal_paths, read_signal) -> tuple[np.ndarray, np.ndarray]:
    """Per-lead mean/std over the given (training) records, streaming.

    read_signal(path) must return a (12, 1000) array. Only training paths
    may be passed here — validation/test statistics must never leak in.
    """
    total = np.zeros(12, dtype=np.float64)
    total_sq = np.zeros(12, dtype=np.float64)
    count = 0
    for path in signal_paths:
        signal = validate_signal(read_signal(path), source=str(path))
        total += signal.sum(axis=1, dtype=np.float64)
        total_sq += (signal.astype(np.float64) ** 2).sum(axis=1)
        count += signal.shape[1]
    if count == 0:
        raise ValueError("No training signals provided for normalization stats")
    mean = total / count
    var = np.maximum(total_sq / count - mean ** 2, 0.0)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def wfdb_reader(signals_dir: Path):
    import wfdb  # local import: --check-only must work without wfdb

    def read(signal_path: str) -> np.ndarray:
        record = wfdb.rdrecord(str(signals_dir / signal_path))
        return record.p_signal.T

    return read


def project_info(total_records: int, splits: dict[str, pd.DataFrame]) -> dict:
    return {
        "dataset": "PTB-XL",
        "dataset_version": "1.0.3",
        "available_records": int(total_records),
        "used_records": int(sum(len(p) for p in splits.values())),
        "excluded_records": int(total_records
                                - sum(len(p) for p in splits.values())),
        "sampling_rate": 100,
        "signal_shape": [12, 1000],
        "lead_order": LEAD_NAMES,
        "labels": TARGET_CLASSES,
        "train_records": int(len(splits["train"])),
        "validation_records": int(len(splits["validation"])),
        "test_records": int(len(splits["test"])),
        "split_method": "Official PTB-XL strat_fold",
        "normalization": "Per-lead mean and standard deviation calculated "
                         "on training data only",
        "normalization_formula": "(signal - channel_mean[:, None]) / "
                                 "(channel_std[:, None] + 1e-8)",
        "multi_label": True,
        "generated_by": "ECG_Preprocessing/src/prepare_data.py",
    }


def check_against_committed(splits: dict[str, pd.DataFrame],
                            output_dir: Path) -> None:
    """--check-only: regenerated splits must match the committed CSVs."""
    for name, frame in splits.items():
        committed_path = output_dir / f"{name}.csv"
        if not committed_path.exists():
            print(f"[check] {name}: no committed {committed_path.name} to compare")
            continue
        committed = pd.read_csv(committed_path, low_memory=False)
        same_ids = list(committed["ecg_id"]) == list(frame["ecg_id"])
        same_labels = bool((committed[TARGET_CLASSES].to_numpy()
                            == frame[TARGET_CLASSES].to_numpy()).all())
        expected_paths = frame["filename_lr"].str.replace(
            "records100/", "", regex=False)
        same_paths = bool((committed["signal_path"] == expected_paths).all())
        status = "OK" if (same_ids and same_labels and same_paths) else "MISMATCH"
        print(f"[check] {name}: {len(frame)} records, ids={same_ids}, "
              f"labels={same_labels}, signal_path={same_paths} -> {status}")
        assert status == "OK", f"committed {name}.csv does not match metadata"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=default_metadata_path())
    parser.add_argument("--signals-dir", type=Path,
                        default=PREPROCESSING_ROOT / "data" / "records100")
    parser.add_argument("--output-dir", type=Path,
                        default=PREPROCESSING_ROOT / "processed")
    parser.add_argument("--check-only", action="store_true",
                        help="validate splits vs committed CSVs; "
                             "do not write anything, signals not needed")
    args = parser.parse_args()

    raw = pd.read_csv(args.metadata, low_memory=False)
    labelled = load_labelled(args.metadata)
    splits = split_frames(labelled)
    print(f"total={len(raw)} used={len(labelled)} "
          f"excluded={len(raw) - len(labelled)}")
    for name, frame in splits.items():
        print(f"{name}: {len(frame)} records, "
              f"{frame['patient_id'].nunique()} patients")

    if args.check_only:
        check_against_committed(splits, args.output_dir)
        print("Check passed. Nothing was written.")
        return

    prepared = {name: add_signal_paths(frame, args.signals_dir)
                for name, frame in splits.items()}
    missing = {name: int((~frame["signal_exists"]).sum())
               for name, frame in prepared.items()}
    if any(missing.values()):
        raise SystemExit(
            f"Missing WFDB signal files under {args.signals_dir}: {missing}. "
            "Download PTB-XL records100 first (see README.md).")

    mean, std = compute_normalization_stats(
        prepared["train"]["signal_path"], wfdb_reader(args.signals_dir))
    print("channel_mean:", np.round(mean, 4).tolist())
    print("channel_std: ", np.round(std, 4).tolist())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in prepared.items():
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
    np.savez(args.output_dir / "normalization_stats.npz",
             channel_mean=mean, channel_std=std)
    info = project_info(len(raw), splits)
    (args.output_dir / "project_info.json").write_text(
        json.dumps(info, indent=4) + "\n", encoding="utf-8")
    print(f"Wrote processed data to {args.output_dir}")


if __name__ == "__main__":
    main()
