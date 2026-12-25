"""Train/evaluate ResNet1D. Selected run: lr 3e-3, base 32, dropout 0.5,
AdamW + OneCycleLR, 20 epochs, best checkpoint by validation macro AUROC.

Reproduce (from repo root or ResNet1D/; signals must be downloaded, see
ECG_Preprocessing/README.md):
    python ResNet1D/src/train.py --name repro_lr3e-3 --lr 3e-3
    python ResNet1D/src/train.py --name repro_posw --lr 3e-3 --pos-weight
Existing checkpoints are never overwritten without --overwrite: the
committed resnet1d_best.pt is the one Person 7 evaluated.
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resnet1d import ResNet1D  # noqa: E402

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(X[i:i + bs].to(device))).cpu())
    return torch.cat(out).numpy()


def evaluate(y, probs, threshold=0.5):
    auroc = [roc_auc_score(y[:, k], probs[:, k]) for k in range(5)]
    auprc = [average_precision_score(y[:, k], probs[:, k]) for k in range(5)]
    pred = (probs >= threshold).astype(int)
    return {
        "macro_auroc": float(np.mean(auroc)),
        "macro_auprc": float(np.mean(auprc)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "auroc_per_class": dict(zip(CLASSES, [float(a) for a in auroc])),
    }


def train_model(name, data, base=32, kernel=3, dropout=0.5, lr=1e-3, wd=1e-2,
                epochs=20, bs=64, seed=42, patience=6, pos_weight=False,
                overwrite=False):
    out_path = RESULTS_DIR / f"{name}.pt"
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"{out_path} already exists; pass overwrite=True / --overwrite "
            "only if you really mean to replace a committed checkpoint.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    X_train, y_train = X_train.to(device), y_train.to(device)

    model = ResNet1D(base=base, kernel=kernel, dropout=dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pw = (len(y_train) - y_train.sum(0)) / y_train.sum(0) if pos_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(X_train) + bs - 1) // bs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps)

    history = {"train_loss": [], "val_loss": [], "val_auroc": [], "val_f1": []}
    best_auroc, best_epoch, bad = 0.0, 0, 0
    config = {"base": base, "kernel": kernel, "dropout": dropout}

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train), device=device)
        total = 0.0
        for i in range(0, len(X_train), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                scheduler.step()
                continue
            optimizer.zero_grad()
            loss = criterion(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)

        probs = predict(model, X_val)
        val_loss = F.binary_cross_entropy(
            torch.from_numpy(probs).clamp(1e-7, 1 - 1e-7), y_val
        ).item()
        m = evaluate(y_val.numpy(), probs)

        history["train_loss"].append(total / len(X_train))
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(m["macro_auroc"])
        history["val_f1"].append(m["macro_f1"])
        print(f"{name} | epoch {epoch:2d} | train {total / len(X_train):.3f} | "
              f"val {val_loss:.3f} | AUROC {m['macro_auroc']:.3f} | F1 {m['macro_f1']:.3f}")

        if m["macro_auroc"] > best_auroc:
            best_auroc, best_epoch, bad = m["macro_auroc"], epoch, 0
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": config,
                        "epoch": epoch, "val": m}, out_path)
        else:
            bad += 1
            if bad >= patience:
                break

    print(f"{name}: best val AUROC {best_auroc:.4f} at epoch {best_epoch} ({n_params:,} params)")
    return {"name": name, "params": n_params, "best_epoch": best_epoch,
            "best_val_auroc": best_auroc, "history": history, "config": config}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="checkpoint name (results/<name>.pt)")
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--kernel", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pos-weight", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from data import get_data
    result = train_model(
        args.name, get_data(), base=args.base, kernel=args.kernel,
        dropout=args.dropout, lr=args.lr, wd=args.wd, epochs=args.epochs,
        bs=args.bs, seed=args.seed, pos_weight=args.pos_weight,
        overwrite=args.overwrite)
    print(f"saved {RESULTS_DIR / (args.name + '.pt')} "
          f"(best val AUROC {result['best_val_auroc']:.4f} "
          f"at epoch {result['best_epoch']})")


if __name__ == "__main__":
    main()
