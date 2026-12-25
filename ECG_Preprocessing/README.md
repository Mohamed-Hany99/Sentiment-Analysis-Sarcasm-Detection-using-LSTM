# Person 2 — ECG Signal Preprocessing & Data Pipeline

**Project:** ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning
**Dataset:** PTB-XL v1.0.3 (PhysioNet, CC BY 4.0) — Wagner et al., *Scientific Data* 2020

Turns Person 1's labelled metadata + the raw 100 Hz WFDB signals into the
exact tensors every model (Persons 3–6), the evaluation (Person 7) and the
Streamlit app (Person 8) consume.

## Contract (do not change without retraining everything)
| | |
|---|---|
| Input signal | float32 `[Batch, 12, 1000]` — 12 leads × 10 s × 100 Hz |
| Lead order | I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6 |
| Labels | float32 `[Batch, 5]`, order **NORM, MI, STTC, CD, HYP** |
| Normalization | `(signal − channel_mean[:,None]) / (channel_std[:,None] + 1e-8)` |
| Statistics | per-lead mean/std computed on the **training split only** |

No filtering, resampling or augmentation is applied: signals are used raw
(mV) apart from the normalization above. Class-imbalance handling
(`pos_weight`) is each model owner's choice, not the pipeline's.

## Data
- 21,799 PTB-XL records → 411 with no diagnostic superclass excluded →
  **21,388 used**
- Official `strat_fold` split: train folds 1–8 (**17,084**),
  validation fold 9 (**2,146**), test fold 10 (**2,158**)
- No patient appears in more than one split (asserted in `prepare_data.py`)
- Class prevalence is nearly identical across splits
  (NORM ≈44.5%, MI ≈25.6%, STTC ≈24.5%, CD ≈22.9%, HYP ≈12.4%)

## Setup
```bash
cd ECG_Preprocessing
pip install -r requirements.txt

# 1) Download the 100 Hz signals (~21.8k records, git-ignored):
aws s3 sync --no-sign-request \
    s3://physionet-open/ptb-xl/1.0.3/records100 data/records100
#    (or download PTB-XL from https://physionet.org/content/ptb-xl/1.0.3/
#     and place its records100/ folder under data/)

# 2) Regenerate processed/ from Person 1's labels:
python src/prepare_data.py

#    …or only validate the committed processed/ files (no signals needed):
python src/prepare_data.py --check-only

# 3) Smoke-test the pipeline:
python src/ecg_data_pipeline.py
python tests/test_pipeline.py
```

## Usage from a model
```python
import sys; sys.path.insert(0, "ECG_Preprocessing/src")
from ecg_data_pipeline import (
    TARGET_CLASSES, channel_mean, channel_std,
    train_dataset, val_dataset, test_dataset, get_dataloaders,
)

train_loader, val_loader, test_loader = get_dataloaders(
    batch_size=64, num_workers=4, seed=42)
signals, labels = next(iter(train_loader))   # [64,12,1000], [64,5]
```
`train_loader` / `val_loader` / `test_loader` (batch size 32) also exist
for backward compatibility. Only the training loader shuffles.

Every record is validated on load: shape must be 12×1000, values finite,
not all leads flat (one flat lead is real data — train record 12722 has
a flat V5 — and passes), and the WFDB lead names must match the contract order —
otherwise a clear `ECGDataError` is raised instead of a cryptic crash
mid-training. Missing signal files raise an error pointing at the
download step above.

## Files
```
ECG_Preprocessing/
├── README.md                  this file
├── requirements.txt
├── src/
│   ├── prepare_data.py        regenerates processed/ reproducibly
│   └── ecg_data_pipeline.py   ECGDataset + DataLoaders + normalization
├── tests/test_pipeline.py
├── processed/
│   ├── train.csv / validation.csv / test.csv   splits + labels + signal_path
│   ├── normalization_stats.npz                 channel_mean / channel_std
│   └── project_info.json                       dataset facts + contract
└── data/records100/           WFDB signals (git-ignored, download above)
```

## Notes / limitations
- Reading WFDB files per epoch is slow; Persons 4/6 cache tensors in
  memory (`ecg_cache.pt`, git-ignored). The cache must be rebuilt if
  `processed/` ever changes.
- Noise annotations (baseline drift, static/burst noise, electrode
  problems) are not used to exclude records — models see the data as-is.
- Inference must apply the identical normalization with the committed
  `normalization_stats.npz`; per-record normalization would silently
  shift the input distribution away from training.

## Likely defense questions
- **Why normalize per lead, and why training statistics only?** Leads
  have very different amplitudes (V2 std 0.33 mV vs aVR 0.14 mV);
  per-lead standardization puts them on one scale. Statistics come
  from training data only — using validation/test would leak their
  distribution into training. We re-derived the committed stats from
  the raw training signals and they matched exactly.
- **Why 100 Hz, not 500 Hz?** PTB-XL's records100 is the standard
  benchmark resolution; 1000 samples/record keeps models fast, and
  diagnostic morphology is preserved. 500 Hz is future work.
- **Why no filtering/augmentation?** Deliberate baseline: raw signal +
  normalization only, so architecture comparison is not confounded by
  preprocessing choices. Noise annotations were kept, not excluded.
- **What breaks if inference normalizes differently?** The model only
  ever saw this exact scaling; per-record normalization shifts the
  input distribution and silently degrades predictions.
