# Person 3 — 1D CNN (selected final model)

**Project:** ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning
**Data:** PTB-XL v1.0.3 via Person 2's pipeline — 17,084 train / 2,146
validation / 2,158 test, input `[Batch, 12, 1000]`, labels
**NORM, MI, STTC, CD, HYP**. Person 7's unified evaluation selected this
model as the final one (statistically tied AUPRC with the other three,
smallest and fastest), so `cnn_best.pth` is what the Person 8 app serves.

## Architecture — `model_cnn.py: ECG1DCNN` (186,693 parameters)
| Block | Layers | Output length |
|---|---|---|
| 1 | Conv1d 12→32, k=7, p=3 · BatchNorm · ReLU · MaxPool2 | 1000 → 500 |
| 2 | Conv1d 32→64, k=5, p=2 · BatchNorm · ReLU · MaxPool2 | 500 → 250 |
| 3 | Conv1d 64→128, k=5, p=2 · BatchNorm · ReLU · MaxPool2 | 250 → 125 |
| 4 | Conv1d 128→256, k=3, p=1 · BatchNorm · ReLU · MaxPool2 | 125 → 62 |
| Head | Global average pool · Dropout · FC 256→128 · ReLU · Dropout · FC 128→5 | 5 logits |

Receptive field before global pooling: 62 samples (0.62 s at 100 Hz).
Convs have no bias (BatchNorm follows). Output is **logits** — apply
sigmoid for probabilities and Person 7's per-class thresholds for
decisions; 0.5 was only this notebook's reporting threshold.

## Training recipe (`train_cnn.ipynb`)
- Loss: `BCEWithLogitsLoss` with per-class `pos_weight = neg/pos` from
  the training split (NORM 1.25, MI 2.90, STTC 3.08, CD 3.37, HYP 7.06)
  to counter class imbalance
- Adam, batch size 32 (Person 2 pipeline), max 30 epochs, early stopping
  patience 7 on **validation loss** (min_delta 1e-4); best-epoch weights
  are kept, seed 42 re-set before each experiment
- No augmentation, LR scheduler or weight decay
- Original run: RTX 4060 Laptop GPU

### Experiments (selection by best validation loss)
| Experiment | LR | Dropout | Epochs | Best val loss | Val Macro F1 @0.5 | Val Macro AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **Exp1 (saved)** | 1e-3 | 0.3 | 15 (best @8) | **0.5115** | 0.7142 | 0.9286 |
| Exp2 | 5e-4 | 0.3 | 16 | 0.5145 | 0.7149 | 0.9268 |
| Exp3 | 1e-3 | 0.5 | 20 | 0.5197 | 0.7157 | 0.9277 |

Note the honest nuance: Exp2/Exp3 edge out Exp1 on Macro F1 @0.5 by
≤0.0015, but Exp1 wins on the pre-declared selection criterion
(validation loss) and AUROC. All three are within noise of each other.

## Results of the saved checkpoint @ threshold 0.5
| Split | Macro Precision | Macro Recall | Macro F1 | Macro AUROC |
|---|---:|---:|---:|---:|
| Validation (2,146) | 0.6162 | 0.8711 | 0.7142 | 0.9286 |
| Test (2,158) | 0.6172 | 0.8630 | 0.7126 | 0.9243 |

Per-class numbers are in `results.json`. High recall / lower precision
is the expected effect of `pos_weight`; Person 7's tuned thresholds
raise validation Macro F1 to 0.7525. The test numbers above are a
one-time report at 0.5 — thresholds must never be tuned on test; the
final test evaluation with tuned thresholds belongs to Person 7.

Weakest class is HYP (test F1 0.519, precision 0.381): rarest class
(12.4%) with the largest pos_weight, so it over-fires at 0.5.

## Checkpoint — `cnn_best.pth` (744 KB)
Dict with `model_state_dict`, `exp_name`, `lr`, `dropout_rate`,
`best_val_loss`, `pos_weight`, `target_classes`. Load safely:

```python
import sys; sys.path.insert(0, "Cnn_model")
from model_cnn import load_cnn_checkpoint
model, meta = load_cnn_checkpoint("Cnn_model/cnn_best.pth")  # eval mode
logits = model(normalized_signal)        # [Batch, 12, 1000] -> [Batch, 5]
probs = logits.sigmoid()
```
Normalization must be Person 2's per-lead stats
(`ECG_Preprocessing/processed/normalization_stats.npz`), exactly as in
training — no per-record normalization.

## Files
```
Cnn_model/
├── model_cnn.py               ECG1DCNN + load_cnn_checkpoint
├── cnn_best.pth               Exp1 best-epoch checkpoint (final model)
├── train_cnn.ipynb            training + experiments (original outputs)
├── cnn_training_curves.png    loss curves
├── results.json               machine-readable experiments + metrics
├── requirements.txt
└── tests/test_model_cnn.py    shape / params / checkpoint / determinism
```

## Reproduce
```bash
pip install -r Cnn_model/requirements.txt
# download signals + verify processed/ first: see ../ECG_Preprocessing/README.md
python Cnn_model/model_cnn.py          # shape + parameter sanity check
python Cnn_model/tests/test_model_cnn.py
# then run train_cnn.ipynb top to bottom (repo root or Cnn_model/)
```
Retraining overwrites `cnn_best.pth` — back it up first; the committed
checkpoint is the one Person 7 evaluated and the app serves.

## Limitations
- Checkpoint selection by validation loss, not F1/AUPRC; single seed,
  no cross-validation or ensembling
- No augmentation (noise, cropping, lead dropout) and no LR schedule —
  likely headroom, deliberately left as the simple baseline
- Trained on raw signals with only per-lead normalization (Person 2
  contract); paced rhythms are effectively out of scope (see Person 1)

## Likely defense questions
- **Why did the simplest model win?** It didn't win on raw score — all
  four models tied within bootstrap confidence intervals. With equal
  performance, the smallest (187k params) and fastest (2.4 ms) model
  is the rational deployment choice; complexity must earn its keep.
- **Why pos_weight, and what did it cost?** It up-weights rare-class
  positives (HYP ×7.1), buying recall (macro 0.87) at the price of
  precision (0.62) at threshold 0.5. Person 7's tuned thresholds
  rebalance that trade-off per class.
- **Why global average pooling?** It makes the head independent of
  signal length, removes most parameters a flatten+FC would need, and
  acts as a regularizer on 17k training records.
- **Receptive field 0.62 s — enough?** It covers a QRS complex and its
  surroundings; global pooling then aggregates evidence over the full
  10 s. Longer context is exactly what the BiLSTM/Hybrid tested, and
  they did not significantly beat it.
- **Biggest weakness?** HYP precision and single-seed training with
  checkpoint selection by validation loss rather than AUPRC/F1.
