"""
TC-ResNet: temporal-convolution ResNet for keyword spotting (Choi et al. 2019)

The 40 mel bands are used as 40 input channels, so every convolution is 1D and slides along time only.
One filter sees the whole frequency range at once, which makes the network small and fast.

    input (batch, 40 mel bands, 101 frames) = 40 channels x 101 time steps
      -> conv 1D k=3, `width` channels                         (batch, width, 101)
      -> `depth` x residual block, each halves the time steps  (batch, channels, 101/2^depth)
            main path: conv k=9 stride 2 -> BN -> ReLU -> conv k=9 -> BN
            shortcut:  conv 1x1 stride 2 -> BN
            output:    ReLU(main + shortcut)
      -> average over time -> dropout -> linear                (batch, 22) one score per class
channels grow by half of `width` per block: width 16 -> 24, 32, 40, ...
"""
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel=9):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel, stride=2, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(c_out), nn.ReLU(),
            nn.Conv1d(c_out, c_out, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(c_out))
        self.shortcut = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=2, bias=False), nn.BatchNorm1d(c_out))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.main(x) + self.shortcut(x))


class TCResNet(nn.Module):
    def __init__(self, width=16, depth=3, dropout=0.2, n_mels=40, n_classes=22):
        super().__init__()
        channels = [width + i * width // 2 for i in range(depth + 1)]
        self.stem = nn.Conv1d(n_mels, channels[0], 3, padding=1, bias=False)
        self.blocks = nn.Sequential(*[ResBlock(channels[i], channels[i + 1]) for i in range(depth)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(channels[-1], n_classes))

    def forward(self, x):                       # x: (batch, 40, 101), mel bands = channels
        return self.head(self.blocks(self.stem(x)))


def build(width=16, depth=3, dropout=0.2):
    return TCResNet(width, depth, dropout)
