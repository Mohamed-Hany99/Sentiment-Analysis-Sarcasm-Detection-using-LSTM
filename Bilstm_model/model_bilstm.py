"""Person 5 — BiLSTM for multi-label ECG classification.

Contract: input [Batch, 12, 1000] (or [Batch, 1000, 12]; transposed
internally), per-lead normalization with Person 2's training
statistics, output 5 logits in order NORM, MI, STTC, CD, HYP.
2-layer bidirectional LSTM (hidden 256/direction in the saved
checkpoint) -> mean+max pooling over time -> FC head. 2,195,845
parameters. Default data paths resolve against the repository layout;
signals must be downloaded first (see ECG_Preprocessing/README.md).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

_BILSTM_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BILSTM_DIR.parent
DEFAULT_CSV_DIR = _REPO_ROOT / "ECG_Preprocessing" / "processed"
DEFAULT_SIGNAL_ROOT = _REPO_ROOT / "ECG_Preprocessing" / "data"
DEFAULT_CACHE_DIR = _BILSTM_DIR / ".cache"
DEFAULT_STATS_PATH = DEFAULT_CSV_DIR / "normalization_stats.npz"

SEQ_LEN = 1000
N_FEATURES = 12
HIDDEN = 128
N_LAYERS = 2
LSTM_DROPOUT = 0.3
FC_DROPOUT = 0.5
N_CLASSES = 5
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]


class BiLSTMClassifier(nn.Module):
    def __init__(self, input_size=N_FEATURES, hidden_size=HIDDEN, num_layers=N_LAYERS,
                 fc_hidden=64, num_classes=N_CLASSES,
                 lstm_dropout=LSTM_DROPOUT, fc_dropout=FC_DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )
        pooled_dim = hidden_size * 2 * 2
        self.head = nn.Sequential(
            nn.Dropout(fc_dropout),
            nn.Linear(pooled_dim, fc_hidden),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x):
        if x.shape[-1] != N_FEATURES and x.shape[1] == N_FEATURES:
            x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_split(name, csv_dir, signal_root, cache_dir):
    import wfdb
    os.makedirs(cache_dir, exist_ok=True)
    df = pd.read_csv(f"{csv_dir}/{name}.csv", low_memory=False)
    cache = f"{cache_dir}/{name}_raw.npy"
    if os.path.exists(cache):
        X = np.load(cache)
        if X.shape != (len(df), SEQ_LEN, N_FEATURES):
            raise ValueError(
                f"cache {cache} has shape {X.shape}, expected "
                f"{(len(df), SEQ_LEN, N_FEATURES)}; delete it and re-run "
                "(processed splits may have changed).")
    else:
        X = np.stack([
            wfdb.rdrecord(f"{signal_root}/records100/{p}").p_signal
            for p in df.signal_path
        ]).astype(np.float32)
        np.save(cache, X)
    y = df[LABELS].values.astype(np.float32)
    return X, y


def load_arrays(csv_dir=DEFAULT_CSV_DIR, signal_root=DEFAULT_SIGNAL_ROOT,
                cache_dir=DEFAULT_CACHE_DIR, stats_path=DEFAULT_STATS_PATH):
    stats = np.load(stats_path)
    mean = stats["channel_mean"].astype(np.float32)
    std = stats["channel_std"].astype(np.float32)
    out = []
    for name in ["train", "validation", "test"]:
        X, y = load_split(name, csv_dir, signal_root, cache_dir)
        X = ((X - mean) / (std + 1e-8)).astype(np.float32)
        out += [X, y]
    return tuple(out) + (mean, std)


def make_loaders(arrays, batch_size=64):
    Xtr, ytr, Xva, yva, Xte, yte = arrays[:6]
    train_loader = DataLoader(ECGDataset(Xtr, ytr), batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(ECGDataset(Xva, yva), batch_size * 2)
    test_loader = DataLoader(ECGDataset(Xte, yte), batch_size * 2)
    return train_loader, val_loader, test_loader


def get_loaders(csv_dir=DEFAULT_CSV_DIR, signal_root=DEFAULT_SIGNAL_ROOT,
                cache_dir=DEFAULT_CACHE_DIR, stats_path=DEFAULT_STATS_PATH,
                batch_size=64):
    return make_loaders(load_arrays(csv_dir, signal_root, cache_dir, stats_path), batch_size)


def load_bilstm_checkpoint(path=None, device="cpu"):
    """Load bilstm_best.pth; return (model in eval mode, checkpoint).

    The checkpoint was re-saved with plain Python types and tensors
    only (weights bit-identical to the original), so weights_only=True
    is safe and sufficient.
    """
    path = Path(path) if path else _BILSTM_DIR / "bilstm_best.pth"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint["cfg"]
    model = BiLSTMClassifier(hidden_size=cfg["hidden"],
                             num_layers=cfg["layers"],
                             lstm_dropout=cfg["dropout"],
                             fc_dropout=cfg["dropout"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return model, checkpoint


if __name__ == "__main__":
    model = BiLSTMClassifier()
    print(model(torch.randn(4, SEQ_LEN, N_FEATURES)).shape)
    print(model(torch.randn(4, N_FEATURES, SEQ_LEN)).shape)
