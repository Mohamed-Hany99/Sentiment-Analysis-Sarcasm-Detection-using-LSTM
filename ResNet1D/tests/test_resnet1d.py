"""Tests for Person 4 ResNet1D. Run: python ResNet1D/tests/test_resnet1d.py
(or pytest). Needs torch; uses the committed checkpoints.
"""

import sys
from pathlib import Path

import torch

RESNET_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RESNET_DIR / "src"))

from resnet1d import ResNet1D, load_resnet_checkpoint  # noqa: E402


def test_output_shape_and_params():
    model = ResNet1D().eval()
    with torch.no_grad():
        out = model(torch.randn(4, 12, 1000))
    assert out.shape == (4, 5)
    assert torch.isfinite(out).all()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params == 246_213, params


def test_gradient_flows_through_shortcuts():
    model = ResNet1D().train()
    model(torch.randn(2, 12, 1000)).sum().backward()
    assert model.stem[0].weight.grad is not None
    assert torch.isfinite(model.stem[0].weight.grad).all()


def test_committed_checkpoints_load_strict_and_are_deterministic():
    for name, expected_auroc in [("resnet1d_best.pt", 0.9287),
                                 ("lr3e-3_posw.pt", 0.9296)]:
        model, meta = load_resnet_checkpoint(RESNET_DIR / "results" / name)
        assert meta["config"] == {"base": 32, "kernel": 3, "dropout": 0.5}
        assert abs(meta["val"]["macro_auroc"] - expected_auroc) < 1e-3
        assert not model.training
        x = torch.randn(3, 12, 1000)
        with torch.no_grad():
            probs_a, probs_b = model(x).sigmoid(), model(x).sigmoid()
        assert torch.equal(probs_a, probs_b)
        assert ((probs_a >= 0) & (probs_a <= 1)).all()


if __name__ == "__main__":
    test_output_shape_and_params()
    print("PASS test_output_shape_and_params")
    test_gradient_flows_through_shortcuts()
    print("PASS test_gradient_flows_through_shortcuts")
    test_committed_checkpoints_load_strict_and_are_deterministic()
    print("PASS test_committed_checkpoints_load_strict_and_are_deterministic")
    print("\nAll 3 tests passed.")
