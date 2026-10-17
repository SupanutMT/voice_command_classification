"""
Plain CNN: ordinary 2D convolutions, the simple baseline

Every block looks at 3x3 patches of the log-mel "image" with all channels at once, then halves the
size with max-pooling, so later blocks see longer stretches of time and wider frequency ranges.

    input (batch, 40 mel bands, 101 frames)
      -> `depth` x [conv 3x3 -> BN -> ReLU -> max-pool 2x2]   (batch, width, 40/2^depth, 101/2^depth)
      -> average over time and frequency                      (batch, width)
      -> dropout -> linear                                    (batch, 22) one score per class
"""
from torch import nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2))


class PlainCNN(nn.Module):
    def __init__(self, width=64, depth=3, dropout=0.2, n_classes=22):
        super().__init__()
        self.blocks = nn.Sequential(*[conv_block(1 if i == 0 else width, width) for i in range(depth)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(width, n_classes))

    def forward(self, x):                       # x: (batch, 40, 101)
        return self.head(self.blocks(x.unsqueeze(1)))


def build(width=64, depth=3, dropout=0.2):
    return PlainCNN(width, depth, dropout)
