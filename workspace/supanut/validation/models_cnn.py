"""
models_cnn.py - Method 3: a small depthwise-separable CNN (DS-CNN) on log-mel spectrograms

The network looks at the 40 x 101 log-mel "image" of a clip and learns its own features.
DS-CNN is the standard keyword-spotting design for microcontrollers (Zhang et al. 2017, "Hello Edge"):
every normal 3x3 convolution is split into
    depthwise 3x3  (one small filter per channel: looks at time/frequency patterns)
    pointwise 1x1  (mixes the channels)
which needs about 8x fewer parameters than a normal convolution with the same channels.

    DSCNN()                         the network (about 22k parameters)
    layer_table(model)              every layer with its output shape and parameter count
    train_cnn(X, y_id, tr, va, ...) train on rows tr, score rows va after every epoch -> model, history
    predict(model, X)               class ids
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

EPOCHS = 30
BATCH = 64
LR = 3e-3
CHANNELS = 64


def ds_block(c_in, c_out, stride):
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False),   # depthwise 3x3
        nn.BatchNorm2d(c_in), nn.ReLU(),
        nn.Conv2d(c_in, c_out, 1, bias=False),                          # pointwise 1x1
        nn.BatchNorm2d(c_out), nn.ReLU())


class DSCNN(nn.Module):
    """
    input (batch, 40 mel bands, 101 frames)
      -> conv 5x3, stride 2, 64 channels    (batch, 64, 20, 51)
      -> 4 x depthwise-separable block      (batch, 64, 20, 51)
      -> average over time and frequency    (batch, 64)
      -> dropout 0.2 -> linear              (batch, 22) = one score per class
    """

    def __init__(self, n_classes=22, c=CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, c, (5, 3), (2, 2), (2, 1), bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            ds_block(c, c, 1), ds_block(c, c, 1), ds_block(c, c, 1), ds_block(c, c, 1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.net(x.unsqueeze(1))          # add the "image channel" axis


def layer_table(model, input_shape=(1, 40, 101)):
    """one row per layer: name, output shape, parameters"""
    rows, hooks = [], []
    for name, mod in model.net.named_modules():
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(lambda m, i, o, name=name: rows.append({
                "layer": name, "type": type(m).__name__, "output shape": tuple(o.shape[1:]),
                "parameters": sum(p.numel() for p in m.parameters())})))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    return pd.DataFrame(rows)


def predict(model, X, device, batch=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.as_tensor(X[i:i + batch]).to(device)).argmax(1).cpu()
                          for i in range(0, len(X), batch)]).numpy()


def train_cnn(X, y_id, tr, va, seed, device, epochs=EPOCHS):
    """
    X: (n, 40, 101) float32 features for ALL clips, y_id: class ids. trains on rows tr only.
    after every epoch the validation fold is scored, ONLY to draw the training curve: the model we keep
    is the one after the last epoch (choosing the best epoch by the validation fold would be cheating).
    returns model, history (epoch, train_loss, val_macro_f1)
    """
    torch.manual_seed(seed)
    model = DSCNN().to(device)
    Xt, yt, tr_t = torch.tensor(X), torch.tensor(y_id), torch.tensor(tr)
    counts = np.bincount(y_id[tr], minlength=22).clip(min=1)
    weights = torch.tensor(len(tr) / (22 * counts), dtype=torch.float32, device=device)   # rare class = bigger weight
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for idx in torch.randperm(len(tr)).split(BATCH):
            b = tr_t[idx]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b].to(device)), yt[b].to(device))
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(b), n + len(b)
        val = predict(model, X[va], device)
        history.append({"epoch": epoch + 1, "train_loss": total / n,
                        "val_macro_f1": f1_score(y_id[va], val, labels=range(22), average="macro", zero_division=0)})
    return model, pd.DataFrame(history)
