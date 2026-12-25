"""
Person 2 — ECG signal preprocessing & data pipeline.

Contract (every model and the Streamlit app rely on this):
    input signal : float32 tensor [12, 1000]  (12 leads, 10 s, 100 Hz)
    lead order   : I, II, III, aVR, aVL, aVF, V1..V6
    labels       : float32 tensor [5] in TARGET_CLASSES order
    normalization: (signal - channel_mean[:, None])
                   / (channel_std[:, None] + 1e-8)
                   with per-lead statistics computed on the TRAINING
                   split only (processed/normalization_stats.npz).

Regenerate processed/ with src/prepare_data.py. Signal files live in
data/records100/ (git-ignored; download instructions in ../README.md).

Backward compatibility: train_dataset / val_dataset / test_dataset,
train_loader / val_loader / test_loader, TARGET_CLASSES, BATCH_SIZE,
channel_mean and channel_std keep their original names and meanings.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from torch.utils.data import DataLoader, Dataset

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SIGNALS_FOLDER = PROJECT_ROOT / "data" / "records100"
PROCESSED_FOLDER = PROJECT_ROOT / "processed"

TARGET_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_SHAPE = (12, 1000)
BATCH_SIZE = 32


class ECGDataError(RuntimeError):
    """Raised with a clear message when a signal file is missing/invalid."""


def _load_frame(name: str) -> pd.DataFrame:
    path = PROCESSED_FOLDER / name
    if not path.exists():
        raise ECGDataError(
            f"{path} not found. Run src/prepare_data.py first "
            "(see ECG_Preprocessing/README.md).")
    return pd.read_csv(path, low_memory=False)


train_df = _load_frame("train.csv")
val_df = _load_frame("validation.csv")
test_df = _load_frame("test.csv")

_stats_path = PROCESSED_FOLDER / "normalization_stats.npz"
if not _stats_path.exists():
    raise ECGDataError(
        f"{_stats_path} not found. Run src/prepare_data.py first.")
with np.load(_stats_path) as _stats:
    channel_mean = torch.tensor(_stats["channel_mean"], dtype=torch.float32)
    channel_std = torch.tensor(_stats["channel_std"], dtype=torch.float32)
assert channel_mean.shape == (12,) and channel_std.shape == (12,), \
    "normalization stats must be per-lead (12,)"


def validate_signal(signal: np.ndarray, source: str = "record") -> np.ndarray:
    """Check one raw signal; return it as float32 (12, 1000)."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.shape != EXPECTED_SHAPE:
        raise ECGDataError(
            f"{source}: expected signal shape {EXPECTED_SHAPE}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ECGDataError(f"{source}: signal contains NaN/Inf values")
    # A single flat lead is real PTB-XL data (train record 12722 has a
    # flat V5) and the models trained with it, so only an all-flat
    # record is rejected.
    if np.all(arr.std(axis=1) == 0):
        raise ECGDataError(f"{source}: all 12 leads are flat")
    return arr


def normalize_signal(signal: np.ndarray, mean, std) -> torch.Tensor:
    """The exact training normalization. mean/std: per-lead (12,) tensors."""
    tensor = torch.tensor(np.asarray(signal, dtype=np.float32))
    mean_t = torch.as_tensor(mean, dtype=torch.float32)
    std_t = torch.as_tensor(std, dtype=torch.float32)
    return (tensor - mean_t[:, None]) / (std_t[:, None] + 1e-8)


class ECGDataset(Dataset):
    """One PTB-XL record per item: (normalized signal [12,1000], labels [5])."""

    def __init__(self, dataframe, signals_folder,
                 target_classes, channel_mean, channel_std):
        self.dataframe = dataframe.reset_index(drop=True)
        self.signals_folder = Path(signals_folder)
        self.target_classes = list(target_classes)
        self.channel_mean = channel_mean
        self.channel_std = channel_std

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        record_path = self.signals_folder / row["signal_path"]

        if not (record_path.with_suffix(".hea").exists()
                and record_path.with_suffix(".dat").exists()):
            raise ECGDataError(
                f"Signal files not found: {record_path}.hea/.dat. "
                "Download PTB-XL records100 into "
                "ECG_Preprocessing/data/records100/ (see README.md).")

        record = wfdb.rdrecord(str(record_path))

        sig_names = getattr(record, "sig_name", None)
        if sig_names:
            found = [str(name).strip().upper() for name in sig_names]
            expected = [name.upper() for name in LEAD_NAMES]
            if found != expected:
                raise ECGDataError(
                    f"{record_path}: lead order {sig_names} does not match "
                    f"the expected {LEAD_NAMES}")

        signal = validate_signal(record.p_signal.T, source=str(record_path))
        signal = normalize_signal(signal, self.channel_mean, self.channel_std)

        labels = torch.tensor(
            row[self.target_classes].to_numpy(dtype="float32"))
        return signal, labels


train_dataset = ECGDataset(
    train_df, SIGNALS_FOLDER, TARGET_CLASSES, channel_mean, channel_std)
val_dataset = ECGDataset(
    val_df, SIGNALS_FOLDER, TARGET_CLASSES, channel_mean, channel_std)
test_dataset = ECGDataset(
    test_df, SIGNALS_FOLDER, TARGET_CLASSES, channel_mean, channel_std)


def get_dataloaders(batch_size: int = BATCH_SIZE, num_workers: int = 0,
                    seed: int = 42, pin_memory: bool = False):
    """Train/val/test loaders. Only the training loader shuffles."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=pin_memory)
    return (
        DataLoader(train_dataset, shuffle=True, generator=generator, **common),
        DataLoader(val_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
    )


train_loader, val_loader, test_loader = get_dataloaders()


if __name__ == "__main__":
    signals, labels = next(iter(train_loader))
    print("Signals shape:", tuple(signals.shape))
    print("Labels shape:", tuple(labels.shape))
    print("Classes:", TARGET_CLASSES)
    print("All values finite:", bool(torch.isfinite(signals).all()))
    print(f"Train {len(train_dataset)} | Val {len(val_dataset)} | "
          f"Test {len(test_dataset)}")
