# Person 7 — Unified Evaluation & Model Selection

All four models scored on identical validation/test records, labels and
normalization, with per-class thresholds tuned on validation only and
a patient-level bootstrap deciding whether performance differences are
real. **Selected model: 1D CNN (Person 3).**

`../Evaluation0.ipynb` is the original Colab notebook (kept as record);
`evaluate.py` reproduces it repo-locally from raw signals through
Person 2's pipeline — no Drive cache. Independent reproduction on
25 Dec 2026 matched every headline number and bootstrap CI in the
notebook exactly, which also validates that the Drive cache it used
was faithful.

## Results (validation, thresholds tuned on validation)
| Model | Precision | Recall | Macro F1 | Micro F1 | AUROC | AUPRC | Params | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet1D | 0.7232 | 0.7851 | 0.7517 | 0.7832 | 0.9287 | **0.8183** | 246,213 | 2.3 |
| Hybrid | 0.7105 | 0.8051 | 0.7538 | 0.7816 | 0.9266 | 0.8164 | 543,045 | 3.7 |
| BiLSTM | 0.7702 | 0.7414 | **0.7543** | **0.7856** | 0.9271 | 0.8164 | 2,195,845 | 170.5 |
| **1D CNN (selected)** | 0.7294 | 0.7816 | 0.7525 | 0.7809 | 0.9286 | 0.8129 | **186,693** | **1.1** |

Latency = median single-sample CPU on the reproduction machine
(notebook machine: CNN 2.4 ms, BiLSTM 210 ms — same ordering).

## Selection rule and outcome
Top macro-AUPRC model is ResNet1D. Patient-level bootstrap
(1000 resamples of validation patients, seed 42) of the AUPRC
difference ResNet − other:

- ResNet − CNN: 95% CI [−0.0038, +0.0148]
- ResNet − BiLSTM: 95% CI [−0.0066, +0.0100]
- ResNet − Hybrid: 95% CI [−0.0057, +0.0100]

Every CI includes zero ⇒ all four are statistically tied on ranking
quality. Pre-declared tie-break: smallest model ⇒ **CNN**
(186,693 params, fastest). Complexity that does not significantly
improve AUPRC does not earn deployment.

## Thresholds (validation-tuned, grid 0.05–0.95 step 0.01, max per-class F1)
| Model | NORM | MI | STTC | CD | HYP |
|---|---:|---:|---:|---:|---:|
| **CNN (`thresholds.json`, for the app)** | 0.52 | 0.64 | 0.71 | 0.75 | 0.69 |
| ResNet1D | 0.44 | 0.39 | 0.24 | 0.39 | 0.29 |
| BiLSTM | 0.60 | 0.33 | 0.48 | 0.39 | 0.41 |
| Hybrid | 0.46 | 0.54 | 0.65 | 0.56 | 0.72 |

Thresholds above 0.5 for CNN/Hybrid reflect pos_weight training
(probabilities shifted up); below 0.5 for ResNet/BiLSTM reflect
precision-leaning unweighted training. This is expected, not an error.

## Final test report (thresholds from validation, test scored once)
| Model | Test AUROC | Test AUPRC | Test Macro F1 @tuned | @0.5 |
|---|---:|---:|---:|---:|
| ResNet1D | 0.9259 | 0.8253 | 0.7500 | 0.7392 |
| Hybrid | 0.9221 | 0.8120 | 0.7478 | 0.7314 |
| BiLSTM | 0.9240 | 0.8181 | 0.7471 | 0.7347 |
| **CNN (selected)** | 0.9243 | 0.8125 | 0.7384 | 0.7126 |

Honest nuance: on test the CNN's tuned F1 is the lowest of the four
(−0.012 vs ResNet). That does not invalidate the selection — it was
made on validation by a pre-declared rule, and re-picking by test
would be test-set selection. It does mean "tied on validation, chosen
for size/speed" is the correct claim, not "best model". CNN test
per-class F1 @tuned: NORM 0.859, MI 0.739, STTC 0.765, CD 0.750,
HYP 0.580; exact-match accuracy 0.596.

## Methodology caveats
- Headline validation F1 uses thresholds tuned on the same split, so
  it is mildly optimistic; AUROC/AUPRC are threshold-free and the
  test column above is the unbiased operating-point estimate.
- Bootstrap CIs are vs the top model only, no multiple-comparison
  correction; with differences this small the tie conclusion is
  robust either way.
- Training recipes differed across models (pos_weight CNN/Hybrid
  only, batch 32 vs 64, checkpoint criteria AUROC vs loss), so this
  compares *submitted models*, not pure architectures.
- Single validation split; no cross-validation. AUPRC is the right
  primary metric under class imbalance (HYP 12.4%).

## Files / reproduce
- `evaluate.py` — full pipeline (`--skip-bilstm` for a quick run)
- `results.json` — everything: per-model val/test @0.5 and @tuned,
  per-class metrics, thresholds, bootstrap selection
- `evaluation_results.csv`, `per_class_results.csv`
- `thresholds.json` — selected CNN thresholds for Person 8's app
  (+ `thresholds_<model>.json` for all four)
- `predictions.npz` — regenerated probabilities (git-ignored)
- `tests/test_evaluate.py` — threshold/metric/selection logic

```bash
pip install -r evaluation/requirements.txt
# signals in ECG_Preprocessing/data/records100 (see its README)
python evaluation/tests/test_evaluate.py
python evaluation/evaluate.py
```

## Likely defense questions
- **Why AUPRC as primary metric?** With HYP at 12.4% prevalence,
  AUROC is flattered by abundant true negatives; AUPRC focuses on
  ranking actual positives. Both are reported.
- **Why bootstrap patients, not records?** Records from one patient
  are correlated; resampling records would pretend 2,146 independent
  samples and shrink CIs dishonestly. Patient-level resampling
  respects the correlation structure.
- **CNN has the lowest AUPRC — why select it?** Its deficit vs the top
  model is inside the bootstrap CI (includes zero), so the data do
  not establish that ResNet ranks better. Among tied models, smallest
  and fastest is the rational deployment choice.
- **Isn't tuned-threshold F1 on validation cheating?** It is
  optimistic as an estimate, which is why thresholds come from
  validation and the unbiased number is test F1 with those frozen
  thresholds (CNN 0.7384). Tuning on test would be cheating; this
  is not.
- **What would change the conclusion?** More seeds per architecture,
  controlled training recipes, or a larger/external test set — any
  of these could separate models that are tied here.
