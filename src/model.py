"""OfficeNet detects a single office object in a 320 by 320 RGB input."""
import torch
from torch import nn


INPUT_SIZE = 320
NUM_CLASSES = 4
PARAMETER_LIMIT = 2_000_000


def conv(in_channels, out_channels, kernel=3, stride=1):
    """Convolution followed by batch normalization and a ReLU activation."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                  padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class Residual(nn.Module):
    """Learn a correction to a feature map while preserving its dimensions."""

    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return torch.relu(x + self.body(x))


class OfficeNet(nn.Module):
    """Return raw class scores and a normalized box for each input photo.

    The order is Stapler, Pen, Pencil, Glasses. The box uses center x,
    center y, width and height relative to the padded 320 by 320 input.
    """

    def __init__(self):
        super().__init__()
        channels = (32, 48, 64, 128, 192)
        layers = [conv(3, channels[0], stride=2)]
        for previous, current in zip(channels, channels[1:]):
            layers.extend([conv(previous, current, stride=2), Residual(current)])
        self.backbone = nn.Sequential(*layers)

        # Pool over locations for classification. Cross-entropy expects logits.
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(channels[-1], NUM_CLASSES),
        )
        # Keep the spatial grid so the box predictor can learn object location.
        grid = INPUT_SIZE // (2 ** len(channels))
        self.box_head = nn.Sequential(
            conv(channels[-1], 32, kernel=1),
            nn.Flatten(),
            nn.Linear(32 * grid * grid, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (3, INPUT_SIZE, INPUT_SIZE):
            raise ValueError(f"Expected a batch shaped (N, 3, {INPUT_SIZE}, {INPUT_SIZE}).")
        features = self.backbone(x)
        return self.cls_head(features), torch.sigmoid(self.box_head(features))


def trainable_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = OfficeNet()
    count = trainable_parameters(net)
    print(f"Trainable parameters: {count:,}")
    if count >= PARAMETER_LIMIT:
        raise ValueError("OfficeNet exceeds the project parameter budget.")
