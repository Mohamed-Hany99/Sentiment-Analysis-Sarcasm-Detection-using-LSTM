"""Tests for Person 6 Hybrid. Run: python Hybrid_Model/tests/test_hybrid.py
(or pytest). Needs torch; uses committed checkpoints incl. Person 4's.
"""

import sys
from pathlib import Path

import torch

HYBRID_DIR = Path(__file__).resolve().parent.parent
REPO = HYBRID_DIR.parent
sys.path.insert(0, str(HYBRID_DIR))

from model_hybrid import HybridECG, TARGET_CLASSES, count_params, load_hybrid_checkpoint  # noqa: E402


def test_output_shape_params_attention():
    model = HybridECG().eval()
    x = torch.randn(3, 12, 1000)
    with torch.no_grad():
        logits, weights = model(x, return_attention=True)
        logits_t = model(x.transpose(1, 2))
    assert logits.shape == (3, 5)
    assert weights.shape == (3, 63, 1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(3, 1), atol=1e-5)
    assert torch.allclose(logits, logits_t, atol=1e-5)
    assert count_params(model) == 543_045


def test_variants_forward():
    x = torch.randn(2, 12, 1000)
    for kwargs in [{"attn_mode": "dot"}, {"attn_heads": 5},
                   {"use_attention": False}, {"lstm_hidden": 64},
                   {"lstm_layers": 2}]:
        with torch.no_grad():
            assert HybridECG(**kwargs).eval()(x).shape == (2, 5)


def test_committed_checkpoint_loads_strict_and_is_deterministic():
    model, meta = load_hybrid_checkpoint()
    assert meta["epoch"] == 16
    assert abs(meta["val"]["macro_auroc"] - 0.9266) < 1e-3
    assert not model.training
    x = torch.randn(2, 12, 1000)
    with torch.no_grad():
        a, b = model(x).sigmoid(), model(x).sigmoid()
    assert torch.equal(a, b)
    assert ((a >= 0) & (a <= 1)).all()


def test_resnet_backbone_initialisation_is_exact():
    resnet_ckpt = REPO / "ResNet1D" / "results" / "resnet1d_best.pt"
    if not resnet_ckpt.exists():
        print("SKIP resnet init test (Person 4 checkpoint not present)")
        return
    model = HybridECG()
    config = model.load_resnet_weights(resnet_ckpt)
    assert config == {"base": 32, "kernel": 3, "dropout": 0.5}
    reference = torch.load(resnet_ckpt, map_location="cpu",
                           weights_only=True)["state_dict"]
    backbone = [k for k in reference if k.startswith(("stem.", "layers."))]
    assert len(backbone) == 90
    assert all(torch.equal(model.state_dict()[k], reference[k])
               for k in backbone)


if __name__ == "__main__":
    test_output_shape_params_attention()
    print("PASS test_output_shape_params_attention")
    test_variants_forward()
    print("PASS test_variants_forward")
    test_committed_checkpoint_loads_strict_and_is_deterministic()
    print("PASS test_committed_checkpoint_loads_strict_and_is_deterministic")
    test_resnet_backbone_initialisation_is_exact()
    print("PASS test_resnet_backbone_initialisation_is_exact")
    print("\nAll 4 tests passed.")
