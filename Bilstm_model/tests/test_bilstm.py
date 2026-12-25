"""Tests for Person 5 BiLSTM. Run: python Bilstm_model/tests/test_bilstm.py
(or pytest). Needs torch; uses the committed checkpoint.
Note: forward passes over 1000 steps are slow on CPU (~0.2 s/sample).
"""

import sys
from pathlib import Path

import torch

BILSTM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BILSTM_DIR))

from model_bilstm import BiLSTMClassifier, LABELS, load_bilstm_checkpoint  # noqa: E402


def test_output_shape_params_and_orientation():
    model = BiLSTMClassifier(hidden_size=256, num_layers=2,
                             lstm_dropout=0.3, fc_dropout=0.3).eval()
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        out = model(x)
        out_t = model(x.transpose(1, 2))
    assert out.shape == (2, 5)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, out_t, atol=1e-6)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == 2_195_845, params


def test_committed_checkpoint_loads_safely_and_is_deterministic():
    model, meta = load_bilstm_checkpoint()  # weights_only=True inside
    assert meta["target_classes"] == LABELS
    assert meta["cfg"]["hidden"] == 256 and meta["epoch"] == 10
    assert abs(meta["val_auc"] - 0.9271) < 1e-3
    assert not model.training
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        probs_a, probs_b = model(x).sigmoid(), model(x).sigmoid()
    assert torch.equal(probs_a, probs_b)
    assert ((probs_a >= 0) & (probs_a <= 1)).all()


if __name__ == "__main__":
    test_output_shape_params_and_orientation()
    print("PASS test_output_shape_params_and_orientation")
    test_committed_checkpoint_loads_safely_and_is_deterministic()
    print("PASS test_committed_checkpoint_loads_safely_and_is_deterministic")
    print("\nAll 2 tests passed.")
