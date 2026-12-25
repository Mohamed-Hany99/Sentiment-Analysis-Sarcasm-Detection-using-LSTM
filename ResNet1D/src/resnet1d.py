"""Person 4 — ResNet1D for multi-label ECG classification.

Contract (shared with Person 2 preprocessing and Person 7 evaluation):
    input   float tensor [Batch, 12, 1000], leads
            I, II, III, aVR, aVL, aVF, V1..V6, normalized per lead with
            ECG_Preprocessing/processed/normalization_stats.npz
    output  logits [Batch, 5] in class order NORM, MI, STTC, CD, HYP
            (sigmoid for probabilities; thresholds tuned on validation)

Stem (conv k=15 s=2 + maxpool) -> 3 stages x 2 residual blocks
(32/64/128 channels, k=3) -> global average pool -> dropout -> FC.
246,213 parameters at the default base=32. Receptive field ~219
samples (2.19 s). Layer names are part of the checkpoint format and
are reused by Person 6's hybrid backbone: do not rename them.
"""

from pathlib import Path

import torch
import torch.nn as nn

TARGET_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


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


class ResNet1D(nn.Module):
    def __init__(self, in_ch=12, n_classes=5, base=32, kernel=3, dropout=0.5):
        super().__init__()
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
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base * 4, n_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def load_resnet_checkpoint(path, device="cpu"):
    """Load a ResNet1D checkpoint; return (model in eval mode, dict).

    Checkpoints hold only tensors and plain metadata (config, epoch,
    val metrics), so weights_only=True is safe and sufficient.
    """
    checkpoint = torch.load(Path(path), map_location=device,
                            weights_only=True)
    model = ResNet1D(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint
