# ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning

Team project (8 members) classifying 12-lead ECG recordings into five
diagnostic superclasses — **NORM, MI, STTC, CD, HYP** — as a multi-label
problem (a record can carry several diagnoses at once).

**Dataset:** [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
(PhysioNet, CC BY 4.0). 21,799 records → 21,388 with a diagnostic
superclass → official `strat_fold` split: **17,084 train / 2,146
validation / 2,158 test**, no patient in more than one split.
Input contract everywhere: float32 `[Batch, 12, 1000]`
(12 leads × 10 s × 100 Hz), per-lead normalization from training data
only, output 5 logits in the class order above.

## Approach
Four architectures were trained on identical data, splits, labels and
normalization, then compared in one unified evaluation (Person 7) with
per-class thresholds tuned on validation and patient-level bootstrap
confidence intervals:

| Model | Owner | Macro F1 | Micro F1 | AUROC | AUPRC | Params | CPU latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **1D CNN (selected)** | Person 3 | 0.7525 | 0.7809 | 0.9286 | 0.8129 | 186,693 | 2.4 ms |
| ResNet1D | Person 4 | 0.7517 | 0.7832 | 0.9287 | 0.8183 | 246,213 | 2.6 ms |
| BiLSTM | Person 5 | 0.7543 | 0.7856 | 0.9271 | 0.8164 | 2,195,845 | 210.3 ms |
| CNN+BiLSTM Hybrid | Person 6 | 0.7538 | 0.7816 | 0.9266 | 0.8164 | 543,045 | 5.5 ms |

Validation metrics with tuned thresholds. AUPRC differences were not
statistically significant (all bootstrap 95% CIs included zero), so the
smallest, fastest tied model — the 1D CNN — was selected for deployment
in the Streamlit app (Person 8). Training recipes were not perfectly
controlled across models (e.g. `pos_weight` in CNN/Hybrid only); this is
documented as a limitation in the evaluation.

## Repository map
| Folder | Owner | Contents |
|---|---|---|
| `person_1/` | Person 1 | Dataset analysis, SCP→superclass labels, distributions |
| `ECG_Preprocessing/` | Person 2 | Splits, normalization stats, data pipeline |
| `Cnn_model/` | Person 3 | 1D CNN — **selected final model** (`cnn_best.pth`) |
| `ResNet1D/` | Person 4 | 1D ResNet |
| `Bilstm_model/` | Person 5 | Bidirectional LSTM |
| `Hybrid_Model/` | Person 6 | CNN + BiLSTM hybrid |
| `evaluation/` + `Evaluation0.ipynb` | Person 7 | Unified evaluation, thresholds, model selection |
| `person_8/` | Ahmed (Person 8) | Streamlit app / integration & deployment |

Each folder has its own README with method, results, limitations and
reproduction steps. Raw signals are not committed (git-ignored);
`ECG_Preprocessing/README.md` explains how to download them.

## Quick start
```bash
pip install -r requirements.txt
# 1) download PTB-XL records100 signals (see ECG_Preprocessing/README.md)
# 2) verify the committed splits/statistics without retraining:
python ECG_Preprocessing/src/prepare_data.py --check-only
python ECG_Preprocessing/tests/test_pipeline.py
python Cnn_model/tests/test_model_cnn.py
```

## Notes
- Decision thresholds are tuned on validation only; the test set is
  never used for tuning or model selection.
- Educational project — not a medical device, not for clinical use.
- Citation: Wagner, P. et al. (2020). *PTB-XL, a large publicly
  available electrocardiography dataset.* Scientific Data 7, 154.
