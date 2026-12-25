"""Person 7 — unified evaluation of the four models (reproducible).

Replaces the Colab/Drive workflow of ../Evaluation0.ipynb (kept as the
original record) with a repo-local script:

    python evaluation/evaluate.py            # full run (~minutes on CPU,
                                            # BiLSTM dominates)
    python evaluation/evaluate.py --skip-bilstm   # quick check

Methodology (identical to the notebook):
- Same validation/test records, labels and per-lead normalization for
  every model, loaded through Person 2's pipeline from raw signals
  (no opaque Drive cache).
- Per-class thresholds tuned on VALIDATION only: grid 0.05..0.95
  step 0.01 maximising per-class F1.
- Headline comparison on validation with tuned thresholds. Note this
  F1 is mildly optimistic (thresholds fit and scored on the same
  split); AUROC/AUPRC are threshold-free. Test is scored once with
  the validation-tuned thresholds for the final report.
- Model selection: patient-level bootstrap (1000 resamples, seed 42)
  of macro-AUPRC difference vs the top model; models whose 95% CI
  includes zero are tied, and the smallest tied model is selected.
- CPU latency: median of 50 single-sample runs after 5 warmups.

Outputs (this folder): results.json, evaluation_results.csv,
per_class_results.csv, thresholds_<model>.json, thresholds.json
(selected model, consumed by Person 8's app), predictions.npz
(git-ignored, regenerable).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

EVAL_DIR = Path(__file__).resolve().parent
REPO = EVAL_DIR.parent
for _p in [REPO / "ECG_Preprocessing" / "src", REPO / "Cnn_model",
           REPO / "ResNet1D" / "src", REPO / "Bilstm_model",
           REPO / "Hybrid_Model"]:
    sys.path.insert(0, str(_p))

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
MODEL_NAMES = ["cnn", "resnet", "bilstm", "hybrid"]


def load_models(skip_bilstm=False):
    from model_cnn import load_cnn_checkpoint
    from resnet1d import load_resnet_checkpoint
    from model_hybrid import load_hybrid_checkpoint
    models = {
        "cnn": load_cnn_checkpoint(REPO / "Cnn_model" / "cnn_best.pth")[0],
        "resnet": load_resnet_checkpoint(
            REPO / "ResNet1D" / "results" / "resnet1d_best.pt")[0],
        "hybrid": load_hybrid_checkpoint()[0],
    }
    if not skip_bilstm:
        from model_bilstm import load_bilstm_checkpoint
        models["bilstm"] = load_bilstm_checkpoint()[0]
    return {name: models[name] for name in MODEL_NAMES if name in models}


def load_split(dataset):
    X = torch.stack([dataset[i][0] for i in range(len(dataset))])
    Y = np.stack([dataset[i][1].numpy() for i in range(len(dataset))])
    return X, Y.astype(int)


@torch.no_grad()
def predict_probs(model, X, batch=128):
    model.eval()
    outs = []
    for i in range(0, len(X), batch):
        out = model(X[i:i + batch])
        logits = out[0] if isinstance(out, tuple) else out
        outs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outs, axis=0)


def tune_thresholds(y, p):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    return np.array([
        grid[int(np.argmax([f1_score(y[:, k], p[:, k] >= t, zero_division=0)
                            for t in grid]))]
        for k in range(len(CLASSES))])


def metrics(y, p, thr):
    pred = (p >= np.asarray(thr)).astype(int)
    per_class = {}
    for k, c in enumerate(CLASSES):
        per_class[c] = {
            "support": int(y[:, k].sum()),
            "threshold": float(np.asarray(thr)[k]) if np.ndim(thr) else float(thr),
            "precision": float(precision_score(y[:, k], pred[:, k], zero_division=0)),
            "recall": float(recall_score(y[:, k], pred[:, k], zero_division=0)),
            "f1": float(f1_score(y[:, k], pred[:, k], zero_division=0)),
            "auroc": float(roc_auc_score(y[:, k], p[:, k])),
            "auprc": float(average_precision_score(y[:, k], p[:, k])),
        }
    macro = {m: float(np.mean([per_class[c][m] for c in CLASSES]))
             for m in ["precision", "recall", "f1", "auroc", "auprc"]}
    return {
        "per_class": per_class,
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "macro_f1": macro["f1"],
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "macro_auroc": macro["auroc"],
        "macro_auprc": macro["auprc"],
        "exact_match_accuracy": float((pred == y).all(axis=1).mean()),
    }


@torch.no_grad()
def latency_ms(model, X, runs=50):
    model.eval()
    times = []
    for i in range(runs + 5):
        start = time.perf_counter()
        model(X[:1])
        if i >= 5:
            times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def bootstrap_selection(y, probs, patient_ids, n_boot=1000, seed=42):
    """Patient-level bootstrap of macro-AUPRC vs the top model."""
    macro_auprc = {m: average_precision_score(y, p, average="macro")
                   for m, p in probs.items()}
    top = max(macro_auprc, key=macro_auprc.get)
    ids = np.unique(patient_ids)
    groups = [np.flatnonzero(patient_ids == i) for i in ids]
    rng = np.random.default_rng(seed)
    diffs = {m: [] for m in probs if m != top}
    for _ in range(n_boot):
        idx = np.concatenate([groups[j] for j in
                              rng.integers(0, len(ids), len(ids))])
        best = average_precision_score(y[idx], probs[top][idx], average="macro")
        for m in diffs:
            diffs[m].append(
                best - average_precision_score(y[idx], probs[m][idx],
                                               average="macro"))
    ci = {m: [float(v) for v in np.percentile(d, [2.5, 97.5])]
          for m, d in diffs.items()}
    tied = [top] + [m for m, (low, _) in ci.items() if low <= 0]
    return {"top_auprc_model": top, "macro_auprc": macro_auprc,
            "auprc_diff_ci95_vs_top": ci, "tied_models": tied,
            "n_bootstrap": n_boot, "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bilstm", action="store_true",
                        help="skip the slow BiLSTM (results then cover 3 models)")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    import ecg_data_pipeline as pipe
    assert list(pipe.TARGET_CLASSES) == CLASSES
    print("loading validation/test signals through Person 2 pipeline...")
    X_val, y_val = load_split(pipe.val_dataset)
    X_test, y_test = load_split(pipe.test_dataset)
    patient_ids = pipe.val_dataset.dataframe["patient_id"].to_numpy()
    print(f"val {tuple(X_val.shape)} test {tuple(X_test.shape)}")

    models = load_models(skip_bilstm=args.skip_bilstm)
    results, probs_val, probs_test, thresholds = {}, {}, {}, {}
    for name, model in models.items():
        print(f"evaluating {name} ...", flush=True)
        p_val = predict_probs(model, X_val)
        p_test = predict_probs(model, X_test)
        thr = tune_thresholds(y_val, p_val)
        probs_val[name], probs_test[name], thresholds[name] = p_val, p_test, thr
        results[name] = {
            "params": int(sum(q.numel() for q in model.parameters())),
            "cpu_latency_ms_median": latency_ms(model, X_val),
            "thresholds": dict(zip(CLASSES, map(float, thr))),
            "validation_at_0.5": metrics(y_val, p_val, np.full(5, 0.5)),
            "validation_tuned": metrics(y_val, p_val, thr),
            "test_at_0.5": metrics(y_test, p_test, np.full(5, 0.5)),
            "test_tuned": metrics(y_test, p_test, thr),
        }
        r = results[name]["validation_tuned"]
        print(f"  val AUROC {r['macro_auroc']:.4f} AUPRC {r['macro_auprc']:.4f} "
              f"MacroF1@tuned {r['macro_f1']:.4f} thr={np.round(thr, 2).tolist()}")

    selection = bootstrap_selection(y_val, probs_val, patient_ids,
                                    n_boot=args.n_boot)
    tied = selection["tied_models"]
    chosen = min(tied, key=lambda m: results[m]["params"])
    selection["selected_model"] = chosen
    selection["rule"] = ("smallest model among those tied with the top "
                         "macro-AUPRC model (patient bootstrap 95% CI "
                         "of the difference includes zero)")
    print("selection:", json.dumps(selection, indent=2))

    out = {"classes": CLASSES,
           "splits": {"validation_records": int(len(y_val)),
                      "test_records": int(len(y_test))},
           "models": results, "selection": selection}
    (EVAL_DIR / "results.json").write_text(json.dumps(out, indent=2))
    for name, thr in thresholds.items():
        (EVAL_DIR / f"thresholds_{name}.json").write_text(
            json.dumps(dict(zip(CLASSES, map(float, thr))), indent=2))
    (EVAL_DIR / "thresholds.json").write_text(
        json.dumps(results[chosen]["thresholds"], indent=2))
    np.savez_compressed(
        EVAL_DIR / "predictions.npz", y_val=y_val, y_test=y_test,
        **{f"{m}_val_probs": p for m, p in probs_val.items()},
        **{f"{m}_test_probs": p for m, p in probs_test.items()})

    summary = pd.DataFrame([{
        "model": name,
        "precision": r["validation_tuned"]["macro_precision"],
        "recall": r["validation_tuned"]["macro_recall"],
        "macro_f1": r["validation_tuned"]["macro_f1"],
        "micro_f1": r["validation_tuned"]["micro_f1"],
        "auroc": r["validation_tuned"]["macro_auroc"],
        "auprc": r["validation_tuned"]["macro_auprc"],
        "test_macro_f1_tuned": r["test_tuned"]["macro_f1"],
        "params": r["params"],
        "cpu_ms": r["cpu_latency_ms_median"],
    } for name, r in results.items()]).sort_values("auprc", ascending=False)
    summary.to_csv(EVAL_DIR / "evaluation_results.csv", index=False)
    print(summary.round(4).to_string(index=False))

    rows = []
    for name, r in results.items():
        for split in ["validation_at_0.5", "validation_tuned",
                      "test_at_0.5", "test_tuned"]:
            for cls, m in r[split]["per_class"].items():
                rows.append({"model": name, "split": split, "class": cls, **m})
    pd.DataFrame(rows).to_csv(EVAL_DIR / "per_class_results.csv", index=False)
    print(f"\nwrote results to {EVAL_DIR} | selected: {chosen}")


if __name__ == "__main__":
    main()
