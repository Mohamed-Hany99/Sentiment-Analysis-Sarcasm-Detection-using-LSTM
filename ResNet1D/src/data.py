"""Load Person 2's splits into memory, with a local tensor cache.

The cache (default ResNet1D/.cache/ecg_cache.pt, override with the
ECG_CACHE_PATH environment variable) is git-ignored and must be deleted
if ECG_Preprocessing/processed/ ever changes — cached tensors are not
invalidated automatically. Shapes are validated against the current
datasets on load so a stale cache fails loudly instead of silently
training on old data.
"""

import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm

RESNET_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = RESNET_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "ECG_Preprocessing" / "src"))
from ecg_data_pipeline import train_dataset, val_dataset, test_dataset  # noqa: E402

CACHE_PATH = Path(os.environ.get(
    "ECG_CACHE_PATH", RESNET_DIR / ".cache" / "ecg_cache.pt"))
_DATASETS = {"train": train_dataset, "val": val_dataset, "test": test_dataset}


def load_all(dataset):
    X = torch.empty(len(dataset), 12, 1000)
    Y = torch.empty(len(dataset), 5)
    for i in tqdm(range(len(dataset))):
        x, y = dataset[i]
        X[i] = x
        Y[i] = y
    return X, Y


def _validate(data):
    for split, dataset in _DATASETS.items():
        X, Y = data[split]
        expected = ((len(dataset), 12, 1000), (len(dataset), 5))
        if (tuple(X.shape), tuple(Y.shape)) != expected:
            raise ValueError(
                f"cache {CACHE_PATH} is stale for split '{split}': "
                f"got {tuple(X.shape)}/{tuple(Y.shape)}, expected "
                f"{expected}. Delete the cache and re-run.")


def get_data():
    if CACHE_PATH.exists():
        data = torch.load(CACHE_PATH, weights_only=True)
        _validate(data)
        return data
    data = {split: load_all(ds) for split, ds in _DATASETS.items()}
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, CACHE_PATH)
    return data
