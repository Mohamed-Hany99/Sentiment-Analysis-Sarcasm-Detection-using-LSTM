# Person 8 — Streamlit App, Integration & Deployment (Ahmed)

Web app that turns the team's selected model into something usable:
upload a 10-second 12-lead ECG, see the 12 leads plotted, and get
per-class probabilities with the tuned decision thresholds marked.

**Deployed model:** Person 3's 1D CNN (`../Cnn_model/cnn_best.pth`),
selected by Person 7 (statistically tied macro-AUPRC with the other
three models by patient-level bootstrap; smallest and fastest).
**Thresholds:** Person 7's validation-tuned values from
`../evaluation/thresholds.json` — NORM 0.52, MI 0.64, STTC 0.71,
CD 0.75, HYP 0.69. **Normalization:** Person 2's per-lead training
statistics, `(x − mean) / (std + 1e-8)`, byte-for-byte the training
formula. End-to-end test verifies app probabilities match Person 7's
evaluation probabilities on the same test records to <0.002.

## Run
```bash
cd person_8
pip install -r requirements.txt
streamlit run app.py
```
Inside the repo the app auto-discovers the checkpoint
(`../Cnn_model/cnn_best.pth`), thresholds (`../evaluation/`) and
normalization stats (`../ECG_Preprocessing/processed/`). Standalone:
drop those three files into `person_8/model_files/`. With no model
found it opens in a clearly-labelled demo mode (placeholder
probabilities, no medical meaning) instead of crashing.
Deployment (e.g. Streamlit Community Cloud): point it at
`person_8/app.py` with `person_8/requirements.txt`; the repo layout
above must be preserved so auto-discovery finds the model files.
CPU-only, ~1–2 ms inference per record.

## Input contract
- CSV / TXT / NPY, 12 leads × 10 s: `(1000, 12)` at 100 Hz or
  `(5000, 12)` at 500 Hz (sidebar sampling-rate selector; resampled
  to 1000 samples by linear interpolation)
- Optional header with lead names (columns are reordered to
  I, II, III, aVR, aVL, aVF, V1–V6) and optional leading time column
- Validation rejects wrong lead count, NaNs, all-flat signals and
  too-short recordings with a readable message; a single flat lead
  only warns (real PTB-XL record 12722 has a flat V5)
- Output: 5 sigmoid probabilities (multi-label — classes can
  co-exist), predicted classes at their thresholds (adjustable in
  the sidebar for demonstration), JSON/CSV export

## Built-in examples
`sample_data/` holds four **real PTB-XL test-fold records** with known
labels (`examples.json`: ecg_id, true labels, expected probabilities)
— NORM, CD, STTC+HYP, and a four-label MI+STTC+CD+HYP case — plus a
synthetic template CSV. The examples were never trained on; the app
shows their true labels next to the prediction for the demo. All four
are predicted exactly correctly at the tuned thresholds (they were
chosen as clear cases; overall test Macro F1 is 0.7384 — see
`../evaluation/README.md`, do not quote the examples as performance).

## Design decisions
- **Integration layer separate from UI** (`model_integration.py` vs
  `app.py`): parsing/validation/normalization/inference are testable
  without Streamlit, and the UI never touches tensors.
- **Only the selected architecture is defined** in the integration
  layer (exact copy of Person 3's CNN). An earlier draft carried
  look-alike ResNet/BiLSTM/Hybrid definitions that did not match the
  teammates' real models; they were removed rather than risk silently
  loading a checkpoint into the wrong network. Any other model must
  arrive as TorchScript (`model_files/best_model.pt`).
- **Safe loading:** checkpoints load with `weights_only=True`;
  a failed load degrades to labelled demo mode with the error shown,
  never a stack trace.
- **Model cached** with `st.cache_resource`: loaded once per server,
  not per interaction.
- **Honesty in UI:** demo mode, resampling, flat leads and threshold
  provenance are all surfaced as warnings; educational-use disclaimer
  is always visible. This is not a diagnostic tool.

## Tests
```bash
python person_8/tests/test_app.py
```
Covers parsing/lead-reordering, 500 Hz resampling, NPY orientation,
invalid-input errors, demo-mode contract, and the real model:
thresholds equal Person 7's values, no load warnings, and app
probabilities/predictions match evaluation on all four example
records. The Streamlit UI itself was verified headless (AppTest:
model connected, example selection renders predictions; plus a real
`streamlit run` serving HTTP 200).

## Limitations
- Accepts CSV/TXT/NPY, not raw WFDB (.hea/.dat) pairs
- Resampling is linear interpolation; a 500 Hz record is downsampled
  without anti-alias filtering (matches the 100 Hz training data
  closely enough for a demo, not a clinical pipeline)
- Probabilities are the CNN's raw sigmoids — not calibrated
  (pos_weight training shifts them up, which the >0.5 thresholds
  compensate at the decision level)
- Single-record inference; no batch mode, accounts, or persistence

## Likely defense questions
- **How do you know preprocessing matches training?** Same stats file,
  same formula including the `+1e-8`, same lead/class order — and a
  test asserting app probabilities equal Person 7's evaluation
  probabilities on identical records.
- **Why sigmoid, not softmax?** Multi-label: MI and STTC can co-exist
  in one record (24% of PTB-XL used records have ≥2 labels), so each
  class needs an independent probability and its own threshold.
- **Why thresholds above 0.5?** The CNN trained with pos_weight, so
  its probabilities run high; Person 7 tuned thresholds on validation
  to the F1-optimal operating point per class. The sliders exist to
  demonstrate the precision/recall trade-off live.
- **What if the user uploads garbage?** Validation layer rejects it
  with a specific message (lead count, NaNs, flat, too short); the
  app never crashes on input or on model-load failure.
- **Why not serve the BiLSTM with the best F1?** Its F1 edge is inside
  the bootstrap CI, at 12x parameters and ~100x latency. Deployment
  picks the smallest tied model — that was Person 7's pre-declared
  rule, and the app shows the comparison table.
