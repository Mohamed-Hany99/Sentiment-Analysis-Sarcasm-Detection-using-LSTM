"""
Model integration layer for Person 8 (Streamlit App).

Project: ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning

Final deployed model: Person 3's 1D CNN, selected by Person 7's unified
evaluation (all four models statistically tied on macro-AUPRC by
patient-level bootstrap; CNN is smallest and fastest). This layer
therefore serves exactly that model — it does not carry look-alike
re-implementations of the other architectures.

Contract
--------
* Input : one 10-second, 12-lead ECG -> tensor [Batch, 12, 1000] (100 Hz),
          leads I, II, III, aVR, aVL, aVF, V1..V6
* Normalization: Person 2's per-lead training statistics,
          (x - channel_mean) / (channel_std + 1e-8), identical to training
* Output: 5 logits -> Sigmoid probabilities, class order fixed:
          CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
* Decision: probability >= per-class threshold tuned by Person 7 on
          validation only (evaluation/thresholds.json:
          NORM 0.52, MI 0.64, STTC 0.71, CD 0.75, HYP 0.69)

File discovery (first match wins), so the app works inside the repo
and standalone with files dropped into person_8/model_files/:
    model      model_files/best_model.pt (TorchScript) or
               model_files/cnn_best.pth or ../Cnn_model/cnn_best.pth
    thresholds model_files/thresholds.json or ../evaluation/thresholds.json
    stats      model_files/normalization_stats.npz or
               ../ECG_Preprocessing/processed/normalization_stats.npz
Checkpoints load with weights_only=True. If no model is found the app
runs in a clearly-labelled DEMO mode (placeholder probabilities from
signal statistics, no medical meaning) so the UI can still be shown.
"""

from __future__ import annotations

import io
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

CLASS_INFO = {
    "NORM": ("Normal ECG", "تخطيط قلب طبيعي",
             "No diagnostic abnormality detected in the recording."),
    "MI": ("Myocardial Infarction", "احتشاء عضلة القلب",
           "Damage to heart muscle, typically caused by a blocked coronary artery."),
    "STTC": ("ST/T Changes", "تغيرات ST/T",
             "Abnormalities in the ST segment / T wave, often linked to ischemia or strain."),
    "CD": ("Conduction Disturbance", "اضطرابات التوصيل القلبي",
           "Problems in how electrical impulses travel through the heart (e.g. bundle branch block)."),
    "HYP": ("Hypertrophy", "تضخم القلب",
           "Thickening / enlargement of a heart chamber wall."),
}

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]

TARGET_SAMPLES = 1000          # 10 seconds at 100 Hz
TARGET_FS = 100                # Hz, agreed starting version
DEFAULT_THRESHOLDS = [0.5, 0.5, 0.5, 0.5, 0.5]

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model_files")


# --------------------------------------------------------------------------
# 1) Reading + validating an uploaded ECG
# --------------------------------------------------------------------------

class ECGValidationError(ValueError):
    """Raised with a user-friendly message when the uploaded ECG is invalid."""


def _reorder_leads(df):
    """If the CSV header contains known lead names, return columns in the
    standard 12-lead order. Otherwise return None."""
    cols = {str(c).strip(): c for c in df.columns}
    lookup = {name.lower(): name for name in LEAD_NAMES}
    found = {}
    for raw, original in cols.items():
        key = raw.lower().replace("lead_", "").replace("lead", "").strip()
        if key in lookup:
            found[lookup[key]] = original
    if len(found) == 12:
        return df[[found[name] for name in LEAD_NAMES]].to_numpy(dtype=float)
    return None


def parse_uploaded_file(filename: str, data: bytes) -> np.ndarray:
    """Parse an uploaded .csv / .txt / .npy file into a 2-D float array.

    Accepted shapes: (samples, 12) or (12, samples). A CSV may have a header
    row with lead names, and may carry an extra leading time/index column.
    """
    name = (filename or "").lower()

    if name.endswith(".npy"):
        try:
            arr = np.load(io.BytesIO(data), allow_pickle=False)
        except Exception as exc:  # noqa: BLE001
            raise ECGValidationError(f"Could not read the .npy file: {exc}") from exc
        return np.asarray(arr, dtype=float)

    if name.endswith((".csv", ".txt")):
        import pandas as pd

        text = data.decode("utf-8", errors="ignore")
        if not text.strip():
            raise ECGValidationError("The uploaded file is empty.")
        sep = "," if "," in text.splitlines()[0] else r"\s+"

        # First try: header row present (lead names).
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
            reordered = _reorder_leads(df)
            if reordered is not None:
                return reordered
            numeric = df.apply(pd.to_numeric, errors="coerce")
            if numeric.notna().all().all() and numeric.shape[1] in (12, 13):
                arr = numeric.to_numpy(dtype=float)
                return arr[:, 1:] if arr.shape[1] == 13 else arr
        except Exception:  # noqa: BLE001 - fall through to headerless parse
            pass

        # Second try: no header, pure numbers.
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, header=None,
                             engine="python")
            arr = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        except Exception as exc:  # noqa: BLE001
            raise ECGValidationError(
                "Could not parse the file. Please upload a CSV with 12 numeric "
                f"columns (one per lead). Details: {exc}") from exc
        if arr.shape[1] == 13:      # leading time / index column
            arr = arr[:, 1:]
        return arr

    raise ECGValidationError(
        "Unsupported file type. Please upload a .csv, .txt or .npy file "
        "containing the 12 ECG leads.")


def _resample_to_target(signal: np.ndarray, target: int = TARGET_SAMPLES) -> np.ndarray:
    """Linear-interpolate each lead to `target` samples. signal: (12, N)."""
    n = signal.shape[1]
    if n == target:
        return signal
    old_x = np.linspace(0.0, 1.0, n)
    new_x = np.linspace(0.0, 1.0, target)
    return np.vstack([np.interp(new_x, old_x, lead) for lead in signal])


def validate_and_prepare(raw: np.ndarray, sampling_rate: float | None = None):
    """Validate a raw array and return (signal, warnings).

    signal   : float32 array shaped (12, 1000), NOT yet normalized
               (normalization is applied by the predictor, using the same
               statistics as training).
    warnings : list of human-readable notes (e.g. resampling happened).
    """
    warnings: list[str] = []
    arr = np.asarray(raw, dtype=float)

    if arr.ndim != 2:
        raise ECGValidationError(
            f"Expected a 2-D table of ECG samples, got shape {arr.shape}. "
            "The file should contain 12 leads over time.")
    if 12 not in arr.shape:
        raise ECGValidationError(
            f"Expected 12 ECG leads, but the file shape is {arr.shape}. "
            "Please upload a 12-lead recording (12 columns, or 12 rows).")

    # Orient to (12, samples). If both dims are 12 the recording is unusable.
    if arr.shape[0] == 12 and arr.shape[1] != 12:
        signal = arr
    elif arr.shape[1] == 12:
        signal = arr.T
    else:
        raise ECGValidationError("The recording is too short to be a 10-second ECG.")

    if signal.shape[1] < 100:
        raise ECGValidationError(
            f"Only {signal.shape[1]} samples found. A 10-second ECG needs "
            "at least 1000 samples at 100 Hz (or 5000 at 500 Hz).")

    if not np.isfinite(signal).all():
        bad = int((~np.isfinite(signal)).sum())
        raise ECGValidationError(
            f"The file contains {bad} missing / non-numeric values. "
            "Please clean the recording and upload it again.")

    flat = [LEAD_NAMES[i] for i in range(12) if np.std(signal[i]) < 1e-8]
    if len(flat) == 12:
        raise ECGValidationError("All 12 leads are flat (constant). "
                                 "This does not look like a real ECG recording.")
    if flat:
        warnings.append(f"Lead(s) {', '.join(flat)} look flat — check the recording.")

    # Duration / sampling-rate sanity, then resample to 100 Hz x 10 s.
    if sampling_rate:
        duration = signal.shape[1] / float(sampling_rate)
        if duration < 5 or duration > 20:
            warnings.append(
                f"At {sampling_rate:g} Hz this recording is {duration:.1f} s, "
                "not 10 s. It was resampled to 1000 samples anyway — "
                "double-check the sampling rate.")
    if signal.shape[1] != TARGET_SAMPLES:
        warnings.append(
            f"Resampled from {signal.shape[1]} to {TARGET_SAMPLES} samples "
            "(10 s at 100 Hz), matching the model input.")
        signal = _resample_to_target(signal)

    return signal.astype(np.float32), warnings


def generate_sample_ecg(seed: int = 7) -> np.ndarray:
    """Synthetic, clearly-labelled demo ECG shaped (12, 1000).

    Only for trying the interface without a real file. Not patient data.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(TARGET_SAMPLES) / TARGET_FS
    heart_rate = 72.0
    beat_period = 60.0 / heart_rate

    def beat(phase: np.ndarray) -> np.ndarray:
        # Small P wave, sharp QRS complex, rounded T wave.
        def gauss(center, width, amp):
            d = np.minimum(np.abs(phase - center), 1 - np.abs(phase - center))
            return amp * np.exp(-(d ** 2) / (2 * width ** 2))
        return (gauss(0.16, 0.020, 0.14)      # P
                + gauss(0.295, 0.006, -0.12)  # Q
                + gauss(0.310, 0.007, 1.00)   # R
                + gauss(0.325, 0.006, -0.22)  # S
                + gauss(0.48, 0.035, 0.28))   # T

    phase = (t / beat_period) % 1.0
    base = beat(phase)
    # Per-lead amplitude / polarity pattern resembling a real 12-lead layout.
    scales = [0.65, 1.00, 0.45, -0.60, 0.35, 0.75,
              -0.45, -0.15, 0.25, 0.70, 0.95, 0.85]
    signal = np.vstack([
        s * base + 0.03 * np.sin(2 * np.pi * 0.25 * t + i)
        + rng.normal(0, 0.012, TARGET_SAMPLES)
        for i, s in enumerate(scales)
    ])
    return signal.astype(np.float32)


# --------------------------------------------------------------------------
# 2) Selected model architecture (Person 3 1D CNN, exact copy of
#    Cnn_model/model_cnn.py so cnn_best.pth loads directly)
# --------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except Exception:  # noqa: BLE001 - app must still open in demo mode
    torch = None
    nn = None
    _HAS_TORCH = False


if _HAS_TORCH:

    class ECG1DCNN(nn.Module):
        """Person 3's exact architecture (Cnn_model/model_cnn.py in the team
        repo) — this is the model Person 7 selected, so its checkpoint
        (cnn_best.pth: {"model_state_dict": ..., "dropout_rate": ...})
        loads here directly. [B,12,1000] -> [B,5]"""

        def __init__(self, in_channels=12, num_classes=5,
                     dropout_rate=0.3, dropout=None):
            super().__init__()
            p = dropout_rate if dropout is None else dropout
            self.conv1 = nn.Conv1d(in_channels, 32, 7, padding=3, bias=False)
            self.bn1 = nn.BatchNorm1d(32)
            self.pool1 = nn.MaxPool1d(2)
            self.conv2 = nn.Conv1d(32, 64, 5, padding=2, bias=False)
            self.bn2 = nn.BatchNorm1d(64)
            self.pool2 = nn.MaxPool1d(2)
            self.conv3 = nn.Conv1d(64, 128, 5, padding=2, bias=False)
            self.bn3 = nn.BatchNorm1d(128)
            self.pool3 = nn.MaxPool1d(2)
            self.conv4 = nn.Conv1d(128, 256, 3, padding=1, bias=False)
            self.bn4 = nn.BatchNorm1d(256)
            self.pool4 = nn.MaxPool1d(2)
            self.relu = nn.ReLU(inplace=True)
            self.global_pool = nn.AdaptiveAvgPool1d(1)
            self.dropout1 = nn.Dropout(p)
            self.fc1 = nn.Linear(256, 128)
            self.dropout2 = nn.Dropout(p)
            self.fc2 = nn.Linear(128, num_classes)

        def forward(self, x):
            x = self.pool1(self.relu(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu(self.bn2(self.conv2(x))))
            x = self.pool3(self.relu(self.bn3(self.conv3(x))))
            x = self.pool4(self.relu(self.bn4(self.conv4(x))))
            x = self.global_pool(x).flatten(1)
            x = self.dropout1(x)
            x = self.relu(self.fc1(x))
            x = self.dropout2(x)
            return self.fc2(x)

    CNN1D = ECG1DCNN

    # Only the selected model's architecture is defined here. Any other
    # model must be supplied as TorchScript (best_model.pt).
    ARCHITECTURES = {"cnn": CNN1D, "1dcnn": CNN1D}
else:
    ARCHITECTURES = {}


# --------------------------------------------------------------------------
# 3) Predictor: real model if available, clearly-labelled demo otherwise
# --------------------------------------------------------------------------

@dataclass
class Prediction:
    probabilities: dict          # class -> probability in [0, 1]
    predicted: list              # classes at/above their threshold
    thresholds: dict             # class -> threshold used
    mode: str                    # "model" or "demo"
    model_name: str
    warnings: list = field(default_factory=list)


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return None


def _parse_thresholds(value):
    """Accept [0.5]*5 or {"NORM": 0.5, ...}; return list aligned to CLASSES."""
    if value is None:
        return None
    if isinstance(value, dict):
        out = [float(value.get(cls, 0.5)) for cls in CLASSES]
    else:
        out = [float(v) for v in value]
        if len(out) != len(CLASSES):
            return None
    return [min(max(v, 0.01), 0.99) for v in out]


class ECGPredictor:
    """Loads the best available model once; predict() is then cheap."""

    def __init__(self, model_dir: str | None = None):
        # None -> search model_files/ then the team-repo layout.
        # An explicit directory -> search only there (tests, standalone).
        self.model_dir = model_dir or MODEL_DIR
        self._explicit_dir = model_dir is not None
        self.mode = "demo"
        self.model_name = "Demo mode (no trained model connected yet)"
        self.thresholds = list(DEFAULT_THRESHOLDS)
        self._model = None
        self._mean = None
        self._std = None
        self.load_warnings: list[str] = []
        self._try_load()

    # -- loading -----------------------------------------------------------
    def _apply_config(self, config: dict | None):
        if not config:
            return
        thr = _parse_thresholds(config.get("thresholds"))
        if thr:
            self.thresholds = thr
        norm = config.get("normalization") or {}
        mean, std = norm.get("mean"), norm.get("std")
        if mean is not None and std is not None \
                and len(mean) == 12 and len(std) == 12:
            self._mean = np.asarray(mean, dtype=np.float32).reshape(12, 1)
            self._std = np.asarray(std, dtype=np.float32).reshape(12, 1)
            self._std[self._std == 0] = 1.0

    def _candidate_paths(self, *relative_names):
        """Search model_files/ first, then the team-repo layout, so the app
        works both standalone and dropped into the repo as person_8/:
            <repo>/person_8/app.py
            <repo>/Cnn_model/cnn_best.pth
            <repo>/ECG_Preprocessing/processed/normalization_stats.npz
        """
        roots = ([self.model_dir] if self._explicit_dir
                 else [self.model_dir, HERE, os.path.dirname(HERE)])
        seen, out = set(), []
        for root in roots:
            for rel in relative_names:
                path = os.path.normpath(os.path.join(root, rel))
                if path not in seen:
                    seen.add(path)
                    out.append(path)
        return out

    def _first_existing(self, *relative_names):
        for path in self._candidate_paths(*relative_names):
            if os.path.exists(path):
                return path
        return None

    def _load_normalization_npz(self):
        """Person 2's stats: normalization_stats.npz with channel_mean /
        channel_std (per-lead, training set only)."""
        path = self._first_existing(
            "normalization_stats.npz",
            os.path.join("ECG_Preprocessing", "processed",
                         "normalization_stats.npz"))
        if not path:
            return
        try:
            with np.load(path, allow_pickle=False) as stats:
                mean = np.asarray(stats["channel_mean"], dtype=np.float32)
                std = np.asarray(stats["channel_std"], dtype=np.float32)
            if mean.size == 12 and std.size == 12:
                self._mean = mean.reshape(12, 1)
                self._std = std.reshape(12, 1)
                self._std[self._std == 0] = 1.0
        except Exception as exc:  # noqa: BLE001
            self.load_warnings.append(
                f"Could not read normalization stats ({path}): {exc}")

    def _try_load(self):
        sidecar_config = _load_json(
            self._first_existing("model_config.json") or "")
        thresholds_path = self._first_existing(
            "thresholds.json",
            os.path.join("evaluation", "thresholds.json"))
        sidecar_thresholds = _parse_thresholds(
            _load_json(thresholds_path) if thresholds_path else None)

        torchscript = self._first_existing("best_model.pt")
        # Person 7 selected the 1D CNN (statistically tied on AUPRC with the
        # other three, smallest and fastest), so cnn_best.pth is the
        # expected final model in the team repo.
        checkpoint = self._first_existing(
            "best_model.pth",
            os.path.join("Cnn_model", "cnn_best.pth"),
            "cnn_best.pth")

        self._apply_config(sidecar_config)
        self._load_normalization_npz()
        if sidecar_thresholds:
            self.thresholds = sidecar_thresholds
        elif checkpoint:
            self.load_warnings.append(
                "thresholds.json (Person 7's tuned thresholds) was not found "
                "in the repo, so 0.50 is used for every class. Drop the file "
                "into model_files/ to use the tuned values.")

        if not _HAS_TORCH:
            if torchscript or checkpoint:
                self.load_warnings.append(
                    "A model file exists but PyTorch is not installed, so the "
                    "app is running in demo mode. Run: pip install -r requirements.txt")
            return

        try:
            if torchscript:
                self._model = torch.jit.load(torchscript, map_location="cpu")
                self._model.eval()
                self.mode = "model"
                self.model_name = "best_model.pt (TorchScript)"
            elif checkpoint:
                ckpt = torch.load(checkpoint, map_location="cpu",
                                  weights_only=True)
                state_keys = ("state_dict", "model_state_dict", "model")
                if not isinstance(ckpt, dict) or not any(
                        k in ckpt for k in state_keys):
                    raise ValueError(
                        f"{os.path.basename(checkpoint)} must be a dict "
                        "containing a state_dict (see model_integration.py "
                        "docstring), or export TorchScript best_model.pt.")
                config = {**ckpt, **(sidecar_config or {})}
                arch = str(config.get("architecture", "")).lower().replace(" ", "")
                if not arch and "dropout_rate" in ckpt:
                    arch = "cnn"      # Person 3 checkpoint format
                if arch not in ARCHITECTURES:
                    raise ValueError(
                        f"Unknown architecture '{arch}'. This app serves the "
                        "selected 1D CNN checkpoint; any other model must be "
                        "exported as TorchScript best_model.pt.")
                kwargs = dict(config.get("model_kwargs")
                              or config.get("config") or {})
                if arch == "cnn" and "dropout_rate" in ckpt:
                    kwargs.setdefault("dropout_rate", ckpt["dropout_rate"])
                # Only pass arguments the reference class actually accepts.
                import inspect
                accepted = inspect.signature(
                    ARCHITECTURES[arch].__init__).parameters
                kwargs = {k: v for k, v in kwargs.items() if k in accepted}
                model = ARCHITECTURES[arch](**kwargs)
                state = next(ckpt[k] for k in state_keys if k in ckpt)
                model.load_state_dict(state)
                model.eval()
                self._model = model
                self.mode = "model"
                self.model_name = ("1D CNN (Person 3, selected by Person 7) — "
                                   f"{os.path.basename(checkpoint)}")
                self._apply_config(config)
                if sidecar_thresholds:
                    self.thresholds = sidecar_thresholds
                self._load_normalization_npz()
        except Exception as exc:  # noqa: BLE001 - never crash the UI on load
            self._model = None
            self.mode = "demo"
            self.model_name = "Demo mode (model failed to load)"
            self.load_warnings.append(f"Could not load the trained model: {exc}")

    # -- inference ---------------------------------------------------------
    def _normalize(self, signal: np.ndarray):
        """Same normalization as training if stats were provided; otherwise
        per-record, per-lead z-score (with a warning, because Person 2's
        exact preprocessing must be matched for the final model)."""
        if self._mean is not None:
            return (signal - self._mean) / (self._std + 1e-8), []
        mean = signal.mean(axis=1, keepdims=True)
        std = signal.std(axis=1, keepdims=True)
        std[std == 0] = 1.0
        return (signal - mean) / std, [
            "No training normalization statistics found in model_files/, so "
            "per-lead z-score was used. Person 2 / Person 7 must provide the "
            "exact training mean/std for final results."]

    def _demo_probabilities(self, signal: np.ndarray) -> np.ndarray:
        """Deterministic placeholder from signal statistics. UI development
        only — these numbers carry no medical meaning."""
        lead_std = signal.std(axis=1)
        lead_range = signal.max(axis=1) - signal.min(axis=1)
        roughness = np.abs(np.diff(signal, axis=1)).mean(axis=1)

        def squash(x):
            return 1.0 / (1.0 + math.exp(-x))

        feats = np.array([
            1.2 - 2.0 * float(lead_range.mean()),          # NORM
            2.2 * float(lead_range[1]) - 1.6,              # MI  (lead II)
            18.0 * float(roughness.mean()) - 1.4,          # STTC
            2.6 * float(lead_std.std()) - 1.2,             # CD
            1.8 * float(lead_range[10]) - 1.7,             # HYP (V5)
        ])
        return np.array([squash(float(f)) for f in feats])

    def predict(self, signal: np.ndarray,
                thresholds: list | None = None) -> Prediction:
        """signal: (12, 1000) float array from validate_and_prepare()."""
        warnings = list(self.load_warnings)
        normalized, norm_warnings = self._normalize(
            np.asarray(signal, dtype=np.float32))

        if self.mode == "model" and self._model is not None:
            warnings += norm_warnings
            with torch.no_grad():
                x = torch.from_numpy(normalized).unsqueeze(0)   # [1, 12, 1000]
                logits = self._model(x)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            if probs.shape[0] != len(CLASSES):
                raise ECGValidationError(
                    f"The model returned {probs.shape[0]} outputs, expected "
                    f"{len(CLASSES)} (one per class).")
        else:
            probs = self._demo_probabilities(normalized)

        thr = _parse_thresholds(thresholds) or self.thresholds
        probabilities = {cls: float(min(max(p, 0.0), 1.0))
                         for cls, p in zip(CLASSES, probs)}
        threshold_map = {cls: float(t) for cls, t in zip(CLASSES, thr)}
        predicted = [cls for cls in CLASSES
                     if probabilities[cls] >= threshold_map[cls]]
        return Prediction(probabilities=probabilities, predicted=predicted,
                          thresholds=threshold_map, mode=self.mode,
                          model_name=self.model_name, warnings=warnings)
