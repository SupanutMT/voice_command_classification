"""
DS-CNN: depthwise-separable CNN for keyword spotting (Zhang et al. 2017, "Hello Edge")

A normal 3x3 convolution is split into two cheap steps:
    depthwise 3x3   one filter per channel, looks at a small time x frequency patch
    pointwise 1x1   mixes the channels
which needs about 8x fewer parameters, the reason this design is used on microcontrollers.

    input (batch, 40 mel bands, 101 frames)
      -> conv 5x3, stride 2, `width` channels       (batch, width, 20, 51)
      -> `depth` x depthwise-separable block        (batch, width, 20, 51)
      -> average over time and frequency            (batch, width)
      -> dropout -> linear                          (batch, 22) one score per class
"""
from torch import nn


def ds_block(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),   # depthwise 3x3
        nn.BatchNorm2d(channels), nn.ReLU(),
        nn.Conv2d(channels, channels, 1, bias=False),                              # pointwise 1x1
        nn.BatchNorm2d(channels), nn.ReLU())


class DSCNN(nn.Module):
    def __init__(self, width=64, depth=4, dropout=0.2, n_classes=22):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, (5, 3), stride=2, padding=(2, 1), bias=False),
            nn.BatchNorm2d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[ds_block(width) for _ in range(depth)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(width, n_classes))

    def forward(self, x):                       # x: (batch, 40, 101)
        x = self.stem(x.unsqueeze(1))           # add the image-channel axis
        return self.head(self.blocks(x))


def build(width=64, depth=4, dropout=0.2):
    return DSCNN(width, depth, dropout)
