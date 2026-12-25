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
        self.detail = nn.Sequential(conv(3,16,5,4), conv(16,24,3,2),
                                    conv(24,40,3,2), Residual(40))
        self.context = nn.Sequential(conv(40,64,3,2), Residual(64), Residual(64))
        self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Dropout(.2), nn.Linear(64,4))
        self.box_head = nn.Sequential(conv(104,16,1), nn.Flatten(),
                                      nn.Linear(6400,64), nn.ReLU(), nn.Linear(64,4))

    def forward(self, x):
        detail = self.detail(x)
        context = self.context(detail)
        up = nn.functional.interpolate(context, scale_factor=2, mode="nearest")
        spatial = torch.cat([detail, up], dim=1)
        return self.cls_head(context), self.box_head(spatial).sigmoid()


def trainable_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = OfficeNet()
    count = trainable_parameters(net)
    print(f"Trainable parameters: {count:,}")
    if count >= PARAMETER_LIMIT:
        raise ValueError("OfficeNet exceeds the project parameter budget.")
