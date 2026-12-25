"""
Hybrid ECG classifier (Person 6): ResNet1D -> BiLSTM -> Attention -> 5 logits.

Tensor flow (defaults: base=32, lstm_hidden=128, input (B, 12, 1000)):

    input                     (B, 12, 1000)
    stem  (conv s2 + pool s2) (B,  32,  250)
    residual stages (2x s2)   (B, 128,   63)   <- C=128 channels, T=63 time steps
    transpose                 (B,  63,  128)   <- (batch, time, features) for the LSTM
    BiLSTM                    (B,  63,  256)   <- 2 * lstm_hidden
    attention (softmax on T)  weights (B, 63, 1) -> context (B, 256)
    head                      (B, 5)           <- raw logits (use BCEWithLogitsLoss)

The module names `stem` and `layers` match the teammate's ResNet1D, so its
checkpoint can be loaded into the backbone with `load_resnet_weights`.
"""
from pathlib import Path

import torch
from torch import nn

N_CHANNELS = 12
SEQ_LEN = 1000
N_CLASSES = 5
TARGET_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


# ----------------------------------------------------------------------------
# 1) ResNet1D backbone (feature extractor, no pooling / no classifier)
# ----------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


# ----------------------------------------------------------------------------
# 2) Attention over the time dimension
# ----------------------------------------------------------------------------
class TemporalAttention(nn.Module):
    """
    Input : h of shape (B, T, D)  (BiLSTM outputs)
    Output: context (B, n_heads * D), weights (B, T, n_heads)

    mode="additive": score_t = v^T tanh(W h_t)        (Bahdanau-style)
    mode="dot"     : score_t = q^T h_t / sqrt(D)      (learned query)
    n_heads > 1 gives several independent attention distributions
    (their contexts are concatenated).
    """

    def __init__(self, dim, attn_dim=64, n_heads=1, mode="additive"):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.mode = mode
        if mode == "additive":
            self.proj = nn.Linear(dim, attn_dim)
            self.score = nn.Linear(attn_dim, n_heads, bias=False)
        elif mode == "dot":
            self.query = nn.Parameter(torch.randn(n_heads, dim))
        else:
            raise ValueError(f"unknown attention mode: {mode}")

    def forward(self, h):
        if self.mode == "additive":
            scores = self.score(torch.tanh(self.proj(h)))          # (B, T, H)
        else:
            scores = torch.einsum("btd,hd->bth", h, self.query) / self.dim ** 0.5
        weights = torch.softmax(scores, dim=1)                     # softmax over T
        context = torch.einsum("bth,btd->bhd", weights, h)         # (B, H, D)
        return context.flatten(1), weights


# ----------------------------------------------------------------------------
# 3) Full hybrid model
# ----------------------------------------------------------------------------
class HybridECG(nn.Module):
    def __init__(self, in_ch=N_CHANNELS, n_classes=N_CLASSES,
                 base=32, kernel=3,
                 lstm_hidden=128, lstm_layers=1, lstm_dropout=0.3,
                 use_attention=True, attn_dim=64, attn_heads=1, attn_mode="additive",
                 fc_hidden=64, dropout=0.5):
        super().__init__()
        self.in_ch = in_ch
        self.use_attention = use_attention

        # --- ResNet1D feature extractor (same layout as the teammate's model)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, base, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base),
            nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        self.layers = nn.Sequential(
            ResidualBlock(base, base, kernel),
            ResidualBlock(base, base, kernel),
            ResidualBlock(base, base * 2, kernel, stride=2),
            ResidualBlock(base * 2, base * 2, kernel),
            ResidualBlock(base * 2, base * 4, kernel, stride=2),
            ResidualBlock(base * 4, base * 4, kernel),
        )

        # --- BiLSTM over the (downsampled) time axis
        self.lstm = nn.LSTM(
            input_size=base * 4,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out = lstm_hidden * 2

        # --- Attention (or mean pooling for the ablation)
        if use_attention:
            self.attn = TemporalAttention(lstm_out, attn_dim, attn_heads, attn_mode)
            pooled_dim = lstm_out * attn_heads
        else:
            self.attn = None
            pooled_dim = lstm_out

        # --- Classification head -> raw logits
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, n_classes),
        )

    def forward(self, x, return_attention=False):
        # accept (B, 12, 1000) or (B, 1000, 12)
        if x.shape[1] != self.in_ch and x.shape[2] == self.in_ch:
            x = x.transpose(1, 2)

        feats = self.layers(self.stem(x))      # (B, C, T)
        feats = feats.transpose(1, 2)          # (B, T, C)
        seq, _ = self.lstm(feats)              # (B, T, 2H)

        if self.use_attention:
            pooled, weights = self.attn(seq)   # (B, H*2H), (B, T, H)
        else:
            pooled, weights = seq.mean(dim=1), None

        logits = self.head(pooled)             # (B, 5)
        if return_attention:
            return logits, weights
        return logits

    def load_resnet_weights(self, path, map_location="cpu"):
        """Initialise stem + residual layers from the teammate's ResNet1D checkpoint
        (requires the same `base` / `kernel`). Returns the checkpoint's config.

        Fails loudly if the backbone keys/shapes do not match exactly,
        instead of silently leaving layers at random init.
        """
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        state = ckpt.get("state_dict", ckpt)
        state = {k: v for k, v in state.items() if k.startswith(("stem.", "layers."))}
        own = {k: v for k, v in self.state_dict().items()
               if k.startswith(("stem.", "layers."))}
        if set(state) != set(own) or any(state[k].shape != own[k].shape for k in own):
            raise ValueError(
                "ResNet backbone mismatch: checkpoint stem/layers keys or "
                "shapes differ from this model (check base/kernel).")
        self.load_state_dict(state, strict=False)
        return ckpt.get("config") if isinstance(ckpt, dict) else None


def load_hybrid_checkpoint(path=None, device="cpu"):
    """Load hybrid_best.pth; return (model in eval mode, checkpoint dict).

    Note the saved config is {} for the selected run: it used every
    HybridECG default (base=32, lstm_hidden=128, 1 layer, additive
    attention, dropout 0.5) with pos_weight training.
    """
    path = Path(path) if path else Path(__file__).resolve().parent / "hybrid_best.pth"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = HybridECG(**checkpoint.get("config", {}))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# Self-test: python model_hybrid.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B = 4
    x = torch.randn(B, N_CHANNELS, SEQ_LEN)

    model = HybridECG().eval()
    with torch.no_grad():
        s = model.stem(x)
        f = model.layers(s)
        seq, _ = model.lstm(f.transpose(1, 2))
        ctx, w = model.attn(seq)
        logits = model.head(ctx)
    print("input      ", tuple(x.shape))
    print("stem       ", tuple(s.shape))
    print("resnet out ", tuple(f.shape), "-> (B, C, T)")
    print("bilstm out ", tuple(seq.shape))
    print("attn w     ", tuple(w.shape), "| context", tuple(ctx.shape))
    print("logits     ", tuple(logits.shape))

    assert logits.shape == (B, N_CLASSES)
    assert torch.allclose(w.sum(dim=1), torch.ones(B, 1), atol=1e-5), "attention must sum to 1 over T"

    # both input layouts give the same result
    with torch.no_grad():
        assert torch.allclose(model(x), model(x.transpose(1, 2)), atol=1e-5)

    # forward + backward with the project's loss
    model.train()
    y = torch.randint(0, 2, (B, N_CLASSES)).float()
    loss = nn.BCEWithLogitsLoss()(model(x), y)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters()), "some params got no gradient"
    print("loss       ", round(loss.item(), 4))

    # ablation + attention variants
    variants: dict[str, dict] = {
        "attention additive": {},
        "attention dot": {"attn_mode": "dot"},
        "attention 5 heads": {"attn_heads": 5},
        "no attention (mean pool)": {"use_attention": False},
        "hidden 64": {"lstm_hidden": 64},
        "hidden 256": {"lstm_hidden": 256},
    }
    for name, kw in variants.items():
        m = HybridECG(**kw).eval()
        with torch.no_grad():
            assert m(x).shape == (B, N_CLASSES)
        print(f"{name:26s} params = {count_params(m):,}")
    print("OK")