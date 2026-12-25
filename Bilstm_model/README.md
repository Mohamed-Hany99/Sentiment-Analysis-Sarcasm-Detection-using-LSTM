# Person 5 — BiLSTM (ECG multi-label classification, PTB-XL)

Bidirectional LSTM over the raw 1000-step sequence: 2 layers, hidden
256 per direction, mean+max pooling over time, FC head 1024→64→5.
**2,195,845 parameters** — the largest and by far the slowest of the
four models (~180 ms/sample CPU measured locally; 210 ms in Person 7's
evaluation, vs 2.4 ms for the selected CNN).

Contract: input `[Batch, 12, 1000]` (the model also accepts
`[Batch, 1000, 12]` and transposes), per-lead normalization with
Person 2's training statistics (verified identical to the mean/std
stored in the checkpoint), output 5 logits in order
**NORM, MI, STTC, CD, HYP**. Data: PTB-XL v1.0.3, official strat_fold
split 17,084 / 2,146 / 2,158, no patient overlap.

## Training
- Loss `BCEWithLogitsLoss` (no pos_weight), AdamW lr 1e-3, wd 1e-4,
  batch 64, gradient clipping 1.0, ReduceLROnPlateau, dropout 0.3
  (LSTM inter-layer and FC head), seed 42
- 7 one-at-a-time experiments (lr, hidden, layers), selected by
  validation loss; hidden 256 won. Final run up to 40 epochs,
  patience 7, best checkpoint at **epoch 10** by validation loss
  (0.2778, val macro AUROC 0.9271); validation loss rose afterwards
  while training loss kept falling — classic overfitting, correctly
  handled by keeping the best-epoch checkpoint

| Experiment | Best epoch | Val loss | Val AUROC |
|---|---:|---:|---:|
| **hidden 256 (selected)** | 8 | **0.2738** | 0.9266 |
| lr 3e-4 | 15 | 0.2747 | 0.9240 |
| layers 3 | 11 | 0.2757 | 0.9243 |
| base (h128 L2 lr1e-3) | 9 | 0.2770 | 0.9242 |
| layers 1 | 12 | 0.2814 | 0.9204 |
| hidden 64 | 10 | 0.2827 | 0.9201 |
| lr 1e-4 | 15 | 0.3087 | 0.9044 |

## Results
Validation @ threshold 0.5 (`val_results.csv`): macro AUROC 0.9271,
macro F1 0.7313, exact-match accuracy 0.6323. Per class F1:
NORM 0.860, MI 0.705, STTC 0.758, CD 0.752, HYP 0.582. Without
pos_weight the model is precision-leaning (macro precision 0.786,
recall 0.694; MI recall 0.609, HYP 0.511).

The notebook also tuned per-class thresholds on validation
(NORM 0.60, MI 0.33, STTC 0.48, CD 0.39, HYP 0.41) and applied them
once to test: macro F1 0.7471, macro AUROC 0.9240, exact-match
0.6237. In Person 7's unified evaluation (their own tuned thresholds)
this model had the highest validation Macro F1 (0.7543) and Micro F1
(0.7856) of the four — but AUPRC differences were not statistically
significant and it costs ~90x the CNN's latency, so it was not
selected for deployment.

## Files
- `model_bilstm.py` — model + own data loading (bypasses Person 2
  pipeline; same splits/stats, verified) + `load_bilstm_checkpoint`
- `train_bilstm.ipynb` — experiments + final training (original Colab outputs)
- `bilstm_best.pth` — epoch-10 checkpoint (cfg, epoch, val metrics,
  normalization mean/std)
- `val_results.csv`, `training_curves.jpeg`
- `results.json` — machine-readable summary of the above

## Usage / reproduce
```python
import sys; sys.path.insert(0, "Bilstm_model")
from model_bilstm import load_bilstm_checkpoint
model, meta = load_bilstm_checkpoint()   # weights_only=True, eval mode
probs = model(x).sigmoid()              # x: [batch, 12, 1000] normalized
```
The checkpoint was re-saved with plain Python types/tensors only
(weights verified bit-identical, outputs identical), so it now loads
safely like the other three models. Data-path defaults resolve against
the repo layout. Tests: `python Bilstm_model/tests/test_bilstm.py`.

Remaining caveats: several notebook outputs (`comparison.csv`,
`test_results.csv`, `val_results_tuned_thresholds.csv`, `history.json`,
`best_config.json`) were never committed — their numbers are preserved
in `results.json` above — and the final run was not re-seeded after
the experiment sweep, so exact reproduction means running the whole
notebook in order.

## Limitations
- Sequential processing of 1000 steps: ~90x slower than the CNN and
  12x its parameters for statistically tied performance
- No downsampling/front-end convolution, no pos_weight, no
  augmentation; mean+max pooling discards where in the 10 s the
  evidence occurred
- Selection by validation loss; single seed

## Likely defense questions
- **Why BiLSTM on raw 1000 steps?** To test whether explicit temporal
  modelling over the full 10 s beats convolutional feature extraction.
  Answer from the experiment: it tied on ranking metrics and won
  slightly on tuned-threshold F1, at ~90x latency — a useful negative
  result for deployment.
- **Why mean+max pooling?** Mean captures overall rhythm burden, max
  captures the single most abnormal beat; concatenation keeps both.
  Cost: no localization/attention over time.
- **Why hidden 256 over 128?** Lowest validation loss in the sweep
  (0.2738 vs 0.2770) — but note the gap is small and single-seed.
- **Overfitting?** Yes after epoch 10 (val loss 0.278 -> 0.304 by
  epoch 17 while train loss fell to 0.17); best-epoch checkpointing
  and dropout are the mitigations used.
- **Why is recall low for MI/HYP?** No pos_weight and threshold 0.5;
  tuned thresholds (MI 0.33, HYP 0.41) recover much of it, as the
  test macro F1 0.747 shows.
