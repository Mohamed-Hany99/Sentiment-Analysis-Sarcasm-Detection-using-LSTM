"""Person 3 — 1D CNN for multi-label ECG classification (selected model).

Contract (shared with Person 2 preprocessing, Person 7 evaluation and
the Person 8 app):
    input   float tensor [Batch, 12, 1000], leads
            I, II, III, aVR, aVL, aVF, V1..V6, normalized per lead with
            ECG_Preprocessing/processed/normalization_stats.npz
    output  logits [Batch, 5] in class order NORM, MI, STTC, CD, HYP
            (apply sigmoid for probabilities; decision thresholds come
            from Person 7's validation tuning, not a fixed 0.5)

Architecture: 4 conv blocks (32/64/128/256 channels, kernels 7/5/5/3,
BatchNorm + ReLU + MaxPool2) -> global average pool -> dropout ->
FC 256->128 -> dropout -> FC 128->5. 186,693 trainable parameters.
The layer names are part of the checkpoint format: do not rename them
without re-saving cnn_best.pth.
"""

from pathlib import Path

import torch
import torch.nn as nn

TARGET_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


class ECG1DCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=32,
            kernel_size=7,
            stride=1,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=5,
            stride=1,
            padding=2,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=5,
            stride=1,
            padding=2,
            bias=False,
        )
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv4 = nn.Conv1d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn4 = nn.BatchNorm1d(256)
        self.relu4 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool1d(output_size=1)
        self.flatten = nn.Flatten(start_dim=1)

        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.fc1 = nn.Linear(in_features=256, out_features=128)
        self.relu_fc = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.pool4(self.relu4(self.bn4(self.conv4(x))))

        x = self.flatten(self.global_pool(x))

        x = self.dropout1(x)
        x = self.relu_fc(self.fc1(x))
        x = self.dropout2(x)
        logits = self.fc2(x)

        return logits


def load_cnn_checkpoint(path, device="cpu"):
    """Load cnn_best.pth; return (model in eval mode, checkpoint dict).

    Uses weights_only=True: the checkpoint holds only tensors and plain
    metadata (exp_name, lr, dropout_rate, best_val_loss, pos_weight,
    target_classes), so no arbitrary code execution on load.
    """
    checkpoint = torch.load(Path(path), map_location=device,
                            weights_only=True)
    classes = checkpoint.get("target_classes", TARGET_CLASSES)
    if list(classes) != TARGET_CLASSES:
        raise ValueError(
            f"checkpoint class order {classes} != {TARGET_CLASSES}")
    model = ECG1DCNN(in_channels=12, num_classes=len(TARGET_CLASSES),
                     dropout_rate=checkpoint["dropout_rate"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint


if __name__ == "__main__":
    dummy_input = torch.randn(4, 12, 1000)
    model = ECG1DCNN(in_channels=12, num_classes=5, dropout_rate=0.3)
    output = model(dummy_input)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Input shape : {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Trainable parameters: {total_params:,}")