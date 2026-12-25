# Person 6 — Hybrid: ResNet1D → BiLSTM → Attention (PTB-XL)

Convolutional front-end downsamples 1000 steps to 63, a BiLSTM models
that sequence, and additive attention pools it into one context vector.

```
input (B,12,1000) → stem conv k15 s2 + maxpool s2 → (B,32,250)
→ 3 residual stages (32/64/128) → (B,128,63) → transpose (B,63,128)
→ BiLSTM hidden 128 → (B,63,256) → attention over 63 steps → (B,256)
→ dropout → FC 256→64 → dropout → FC 64→5 logits
```
**543,045 parameters.** Contract: `[Batch, 12, 1000]` normalized with
Person 2's per-lead training statistics, 5 logits in order
**NORM, MI, STTC, CD, HYP** (sigmoid + Person 7 thresholds for
decisions). PTB-XL v1.0.3, official split 17,084 / 2,146 / 2,158.

The backbone layout (`stem`, `layers`) intentionally matches Person 4's
ResNet1D, so `load_resnet_weights()` can initialise it from their
checkpoint — verified: all 90 backbone tensors copy exactly. (The
selected run did **not** use this initialisation; `init_resnet=None`.)

## Training
Same recipe as Person 4 for a fair comparison: AdamW lr 1e-3, wd 1e-2,
OneCycleLR, batch 64, 20 epochs, patience 6, seed 42, plus gradient
clipping 1.0 for the LSTM. Best checkpoint by validation macro AUROC.
Selected run: **pos_weight** variant, best epoch 16. Its saved config
is `{}` because it used every model default — documented here so
nobody has to guess.

## Experiments (validation, selection by AUROC)
| Run | Params | Best epoch | Val AUROC | Val F1@0.5 |
|---|---:|---:|---:|---:|
| **posw (selected)** | 543,045 | 16 | **0.9266** | 0.7343 |
| lr 3e-3 | 543,045 | 17 | 0.9261 | 0.7348 |
| attention dot | 526,789 | 14 | 0.9255 | 0.7326 |
| LSTM hidden 256 | 1,102,149 | 14 | 0.9253 | 0.7234 |
| attention 5 heads | 608,837 | 15 | 0.9249 | 0.7367 |
| LSTM hidden 64 | 361,797 | 14 | 0.9233 | 0.7236 |
| LSTM 2 layers | 938,309 | 16 | 0.9218 | 0.7237 |
| baseline h128 additive | 543,045 | 15 | 0.9217 | 0.7371 |

Note: baseline/5-heads beat the selected run on F1@0.5; selection was
pre-declared by AUROC. All gaps are within ~0.005 — treat rankings as
indicative, single seed.

## Attention ablation (same config incl. pos_weight, 3 seeds)
| | Val AUROC mean ± std | Val F1 mean ± std |
|---|---|---|
| With attention | 0.9269 ± 0.0010 | 0.7384 ± 0.0026 |
| Mean pooling | 0.9251 ± 0.0022 | 0.7373 ± 0.0036 |

Paired per-seed AUROC difference: −0.0010, +0.0052, +0.0012
(mean +0.0018). Honest reading: attention helps slightly on average
but the effect is within seed noise — not a proven win. Consistent
with that, the trained attention is diffuse: max weight over 63 steps
was 0.022–0.034 on sampled records vs 0.016 for uniform pooling, so
`attention_examples.png` is a qualitative illustration, not evidence
the model "looks at" specific beats.

## Final results (selected posw checkpoint)
Validation: AUROC 0.9266, AUPRC 0.8164, Macro F1@0.5 0.7343.
Test @0.5: AUROC 0.9221, AUPRC 0.8120, Macro F1 0.7314.
Test with validation-tuned thresholds (NORM 0.46, MI 0.54, STTC 0.65,
CD 0.56, HYP 0.72): Macro F1 0.7478. Full per-class numbers in
`final_metrics_hybrid.json`. Error analysis (test, tuned): exact-match
accuracy falls from 0.645 (single-label records) to ~0.35–0.38
(multi-label), and HYP precision is lowest (0.569) — the usual
rare-class/pos_weight trade-off. In Person 7's unified evaluation:
Macro F1 0.7538, AUROC 0.9266, AUPRC 0.8164, 5.5 ms/sample — tied
with the others, ~3x the CNN's size and latency, not selected.

## Files
- `model_hybrid.py` — model, attention variants, `load_resnet_weights`,
  `load_hybrid_checkpoint`, self-test (`python model_hybrid.py`)
- `train_hybrid.ipynb` — data, experiments, ablation, error analysis
  (original outputs; paths fixed to repo layout)
- `hybrid_best.pth` — selected checkpoint (identical to `results/posw.pt`)
- `final_metrics_hybrid.json`, `hybrid_training_curves.png`,
  `attention_examples.png`
- `results/` — per-run checkpoints (35 MB) + `experiments_hybrid.csv`
  + `ablation_attention.csv`; kept as evidence for the tables above
- `tests/test_hybrid.py`

## Usage / reproduce
```python
import sys; sys.path.insert(0, "Hybrid_Model")
from model_hybrid import load_hybrid_checkpoint
model, meta = load_hybrid_checkpoint()        # weights_only=True, eval
logits, weights = model(x, return_attention=True)  # x [batch,12,1000]
```
Signals must be downloaded first (ECG_Preprocessing/README.md); the
notebook caches tensors in `ecg_cache.pt` (git-ignored, shape-validated,
delete if processed/ changes).

## Limitations
- Complexity without payoff: 543k params / 5.5 ms for performance tied
  with the 187k-param CNN — the hybrid hypothesis is not supported on
  this dataset size, which is itself the finding
- Attention gain within seed noise; attention weights diffuse
- Single seed for experiments (3 seeds only for the ablation),
  selection by AUROC, no augmentation, ResNet-initialisation path
  implemented and verified but never actually run as an experiment

## Likely defense questions
- **Why hybrid at all?** Hypothesis: conv features + sequence modelling
  + attention pooling should beat either alone. Result: tied within
  noise. Reporting that honestly, with the ablation, is the
  contribution — not every architecture bet pays off.
- **Does attention work?** +0.0018 AUROC averaged over 3 seeds, paired
  differences inconsistent in sign, weights near-uniform. Claim:
  "small, not conclusive" — anything stronger would overstate n=3.
- **Why downsample to 63 steps before the LSTM?** Makes sequence
  modelling cheap (vs Person 5's 1000 steps / 210 ms) while each step
  still covers ~0.16 s with a ~2.2 s receptive field from the backbone.
- **Why pos_weight run selected if baseline F1 was higher?** Selection
  criterion was declared before: validation AUROC (ranking quality);
  F1@0.5 depends on an arbitrary threshold that Person 7 re-tunes.
- **Did you initialise from Person 4's ResNet?** The code path exists
  and is verified tensor-exact, but the selected run trained from
  scratch (`init_resnet=None`); transfer initialisation is untested
  future work, not a claimed result.
