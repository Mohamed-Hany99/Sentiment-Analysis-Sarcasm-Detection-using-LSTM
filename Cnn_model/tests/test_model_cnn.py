"""Tests for Person 3 ECG1DCNN. Run: python Cnn_model/tests/test_model_cnn.py
(or pytest). Needs torch; checkpoint test uses the committed cnn_best.pth.
"""

import sys
from pathlib import Path

import torch

CNN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CNN_DIR))

from model_cnn import ECG1DCNN, TARGET_CLASSES, load_cnn_checkpoint  # noqa: E402


def test_output_shape_and_params():
    model = ECG1DCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(4, 12, 1000))
    assert out.shape == (4, 5)
    assert torch.isfinite(out).all()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == 186_693, params


def test_gradient_flows():
    model = ECG1DCNN().train()
    loss = model(torch.randn(2, 12, 1000)).sum()
    loss.backward()
    assert model.conv1.weight.grad is not None
    assert torch.isfinite(model.conv1.weight.grad).all()


def test_committed_checkpoint_loads_strict_and_is_deterministic():
    model, meta = load_cnn_checkpoint(CNN_DIR / "cnn_best.pth")
    assert meta["target_classes"] == TARGET_CLASSES
    assert meta["exp_name"] == "Exp1_LR1e-3_Drop0.3"
    assert meta["dropout_rate"] == 0.3
    assert not model.training
    x = torch.randn(3, 12, 1000)
    with torch.no_grad():
        probs_a = model(x).sigmoid()
        probs_b = model(x).sigmoid()
    assert torch.equal(probs_a, probs_b)          # eval mode: no dropout
    assert ((probs_a >= 0) & (probs_a <= 1)).all()


if __name__ == "__main__":
    test_output_shape_and_params()
    print("PASS test_output_shape_and_params")
    test_gradient_flows()
    print("PASS test_gradient_flows")
    test_committed_checkpoint_loads_strict_and_is_deterministic()
    print("PASS test_committed_checkpoint_loads_strict_and_is_deterministic")
    print("\nAll 3 tests passed.")
