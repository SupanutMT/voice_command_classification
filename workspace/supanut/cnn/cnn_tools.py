"""
cnn_tools.py - the code every CNN notebook in this folder shares

    X, y = load_logmel("train")              raw log-mel (clips, 40, 101) + class ids, cached in cnn/cache/
    noise = load_noise_logmel()              1 s windows of dataset_v1/noise/ as log-mel, for augmentation
    run_cv(build, cfg, results_dir, ...)     5-fold CV of one config -> results/runs/<config name>/
    table = summarise(results_dir)           one row per config, ranked, with the chosen one -> summary.csv
    fit(build, cfg, X, y, rows, ...)         train one model (used by run_cv and by the final training)

Preprocessing, in order:
    1. wav, 16 kHz, 1 s = 16,000 samples
    2. log-mel: 40 mel bands x 101 frames (25 ms window, 10 ms hop)          shared/features.py logmel
    3. augmentation, training batches only (cfg["aug"]):                     Augment
         time shift +-100 ms, background noise at 5-20 dB SNR, SpecAugment masks
    4. normalise every mel band to mean 0 / std 1, with the mean and std of the TRAINING rows only.
       The mean and std are stored inside the model (Normalise), so the saved .pth takes raw log-mel.

Selection rule (DECISIONS #28), used by summarise():
    top = highest mean macro-F1. Candidates = configs whose mean is within 1 std of the top.
    A candidate that loses to the top in 4 or 5 of the 5 folds is out.
    From the remaining candidates the smallest model (fewest parameters) wins; same size -> higher mean.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support, precision_score,
                             recall_score)
from torch import nn

from shared import data, evaluate, features

CNN_DIR = Path(__file__).resolve().parent
CACHE = CNN_DIR / "cache"
N_CLASSES = len(data.CLASSES)
TRAIN_DEFAULTS = {"epochs": 30, "batch": 128, "seed": 0}
SHORT = {"width": "w", "depth": "d", "kernel": "k", "lr": "lr", "dropout": "drop"}

# augmentation settings
SHIFT_FRAMES = 10            # +-100 ms
NOISE_PROB = 0.8
NOISE_SNR_DB = (5, 20)
FREQ_MASKS, FREQ_MASK_MAX = 2, 5      # mel bands
TIME_MASKS, TIME_MASK_MAX = 2, 10     # frames


# ---------------------------------------------------------------- data
def load_logmel(split="train"):
    """raw log-mel (clips, 40, 101) float32 and class ids, in the row order of train.csv / test.csv"""
    df = data.load_train() if split == "train" else data.load_test()
    X = features.cached(f"logmel_{split}", lambda: features.batch(features.logmel, data.load_audio(df)),
                        cache_dir=CACHE)
    return X, data.encode(df["label"]), df


def load_noise_logmel():
    """every noise file cut into 1 s windows (hop 0.5 s) -> log-mel (windows, 40, 101)"""
    def compute():
        wins = []
        for f in sorted((data.find_dataset() / "noise").glob("*.wav")):
            x = data.load_wav(f)
            wins += [x[s:s + data.SR] for s in range(0, len(x) - data.SR + 1, data.SR // 2)]
        return features.batch(features.logmel, np.stack(wins), progress=False)
    return features.cached("logmel_noise", compute, cache_dir=CACHE)


# ---------------------------------------------------------------- model wrapper and augmentation
class Normalise(nn.Module):
    """per mel band: (x - mean) / std, with the statistics of the training rows (saved in the .pth)"""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class Augment:
    """random changes to a training batch of raw log-mel (batch, 40, 101), on the GPU"""

    def __init__(self, noise, device):
        self.noise_power = torch.exp(torch.as_tensor(noise, device=device))      # mel power of noise windows

    def __call__(self, x):
        b, n_mels, n_frames = x.shape
        dev = x.device

        # 1. time shift: move the clip up to 100 ms left or right, repeat the edge frame
        shift = torch.randint(-SHIFT_FRAMES, SHIFT_FRAMES + 1, (b, 1), device=dev)
        idx = (torch.arange(n_frames, device=dev) - shift).clamp(0, n_frames - 1)
        x = torch.gather(x, 2, idx[:, None, :].expand(b, n_mels, n_frames))

        # 2. background noise: add the power of a random noise window at a random SNR
        power = torch.exp(x)
        noise = self.noise_power[torch.randint(len(self.noise_power), (b,), device=dev)]
        snr_db = torch.empty(b, device=dev).uniform_(*NOISE_SNR_DB)
        gain = power.sum((1, 2)) / noise.sum((1, 2)) / 10 ** (snr_db / 10)
        gain = gain * (torch.rand(b, device=dev) < NOISE_PROB)
        x = torch.log(power + gain[:, None, None] * noise)

        # 3. SpecAugment: hide a few mel bands and a few time stripes (filled with the clip mean)
        fill = x.mean((1, 2), keepdim=True)
        for size, n_masks, axis in [(n_mels, FREQ_MASKS, 1), (n_frames, TIME_MASKS, 2)]:
            max_w = FREQ_MASK_MAX if axis == 1 else TIME_MASK_MAX
            pos = torch.arange(size, device=dev)[None, :]
            for _ in range(n_masks):
                w = torch.randint(0, max_w + 1, (b, 1), device=dev)
                start = (torch.rand(b, 1, device=dev) * (size - w + 1)).long()
                hide = (pos >= start) & (pos < start + w)
                hide = hide[:, :, None] if axis == 1 else hide[:, None, :]
                x = torch.where(hide, fill, x)
        return x


# ---------------------------------------------------------------- training
def split_config(build, cfg):
    """config -> (architecture arguments for build(), training settings)"""
    import inspect
    arch_keys = inspect.signature(build).parameters
    arch = {k: v for k, v in cfg.items() if k in arch_keys}
    train = {**TRAIN_DEFAULTS, **{k: v for k, v in cfg.items() if k not in arch_keys}}
    return arch, train


def config_name(cfg):
    """{'width': 64, 'depth': 4, 'lr': 0.003, 'aug': True} -> 'w64_d4_lr0.003_aug'"""
    parts = []
    for k, v in cfg.items():
        if k == "aug":
            parts.append("aug" if v else "noaug")
        elif k not in TRAIN_DEFAULTS:
            parts.append(f"{SHORT.get(k, k)}{v:g}" if isinstance(v, float) else f"{SHORT.get(k, k)}{v}")
    return "_".join(parts)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def layer_table(model, input_shape=(1, 40, 101)):
    """one row per layer: name, type, output shape, parameters"""
    rows, hooks = [], []
    for name, mod in model.named_modules():
        if not list(mod.children()):
            hooks.append(mod.register_forward_hook(lambda m, i, o, name=name: rows.append({
                "layer": name, "type": type(m).__name__, "output shape": tuple(o.shape[1:]),
                "parameters": sum(p.numel() for p in m.parameters())})))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    for h in hooks:
        h.remove()
    return pd.DataFrame(rows)


def predict(model, X, batch=1024):
    """class ids for X (numpy or tensor of raw log-mel), on the model's device"""
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.as_tensor(X[i:i + batch]).to(dev)).argmax(1).cpu()
                          for i in range(0, len(X), batch)]).numpy()


def fit(build, cfg, X, y, train_rows, device, noise=None, val_rows=None):
    """
    trains build(**arch) on X[train_rows] for a fixed number of epochs (no early stopping).
    X, y: numpy arrays for ALL clips. val_rows (optional) are scored after every epoch, ONLY to draw the
    learning curve; the model after the last epoch is the one we keep.
    returns model, curve (epoch, train_loss, val_macro_f1)
    """
    arch, tr_cfg = split_config(build, cfg)
    torch.manual_seed(tr_cfg["seed"])

    Xg = torch.as_tensor(X, device=device)
    yg = torch.as_tensor(y, device=device)
    rows = torch.as_tensor(train_rows, device=device)
    band_mean = Xg[rows].mean((0, 2))
    band_std = Xg[rows].std((0, 2))
    model = nn.Sequential(Normalise(band_mean, band_std), build(**arch)).to(device)

    counts = torch.bincount(yg[rows], minlength=N_CLASSES).clamp(min=1).float()
    loss_fn = nn.CrossEntropyLoss(weight=len(rows) / (N_CLASSES * counts))      # rare class = bigger weight
    opt = torch.optim.Adam(model.parameters(), lr=tr_cfg["lr"])
    steps = tr_cfg["epochs"] * ((len(rows) + tr_cfg["batch"] - 1) // tr_cfg["batch"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    augment = Augment(noise, device) if tr_cfg.get("aug") else None

    curve = []
    for epoch in range(1, tr_cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for b in rows[torch.randperm(len(rows), device=device)].split(tr_cfg["batch"]):
            xb = augment(Xg[b]) if augment else Xg[b]
            loss = loss_fn(model(xb), yg[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        point = {"epoch": epoch, "train_loss": total / len(rows)}
        if val_rows is not None:
            pred = predict(model, Xg[torch.as_tensor(val_rows, device=device)])
            point["val_macro_f1"] = f1_score(y[val_rows], pred, labels=range(N_CLASSES), average="macro",
                                             zero_division=0)
        curve.append(point)
    return model, pd.DataFrame(curve)


def load_model(build, cfg, path, device):
    """rebuild Normalise + build(**arch) and load saved weights (.pth written by fit's caller)"""
    arch, _ = split_config(build, cfg)
    model = nn.Sequential(Normalise(torch.zeros(features.N_MELS), torch.ones(features.N_MELS)), build(**arch))
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def ms_per_clip_cpu(model, X, n=100):
    """CPU, one clip at a time (like the microcontroller), log-mel already computed"""
    cpu = model.to("cpu").eval()
    with torch.no_grad():
        return evaluate.ms_per_clip(lambda Xb: [cpu(torch.as_tensor(Xb[i:i + 1])) for i in range(len(Xb))], X, n)


def metric_row(y_true, y_pred):
    labels = range(N_CLASSES)
    kw = {"labels": labels, "average": "macro", "zero_division": 0}
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, **kw),
            "macro_precision": precision_score(y_true, y_pred, **kw),
            "macro_recall": recall_score(y_true, y_pred, **kw)}


# ---------------------------------------------------------------- cross-validation of one config
def run_cv(build, cfg, results_dir, X, y, df, device, noise=None, folds=range(5)):
    """
    5-fold CV with the team's fixed folds. Writes results_dir/runs/<config name>/:
        config.json  folds.csv  curves.csv  oof_predictions.csv  fold<k>.pth (not in git)
    resumable: a fold already in folds.csv is skipped. returns the run folder.
    """
    name = config_name(cfg)
    run = Path(results_dir) / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    arch, tr_cfg = split_config(build, cfg)
    full_cfg = {"name": name, "model": Path(results_dir).resolve().parent.name, **arch, **tr_cfg}
    if (run / "config.json").exists():
        assert json.loads((run / "config.json").read_text()) == full_cfg, f"{run} holds a different config"
    (run / "config.json").write_text(json.dumps(full_cfg, indent=2))

    done = set(pd.read_csv(run / "folds.csv")["fold"]) if (run / "folds.csv").exists() else set()
    for k, (tr, va) in enumerate(data.get_folds(df)):
        if k not in folds or k in done:
            continue
        t0 = time.time()
        model, curve = fit(build, {**cfg, "seed": tr_cfg["seed"] + k}, X, y, tr, device, noise, va)
        pred = predict(model, X[va])
        seconds = time.time() - t0
        torch.save(model.state_dict(), run / f"fold{k}.pth")
        params = count_params(model[1])
        row = {"config": name, "fold": k, **metric_row(y[va], pred), "n_train": len(tr), "n_eval": len(va),
               "params": params, "size_kb": params * 4 / 1024, "ms_per_clip": ms_per_clip_cpu(model, X[va]),
               "seconds": round(seconds, 1)}
        for file, table in [("folds.csv", pd.DataFrame([row])),
                            ("curves.csv", curve.assign(fold=k)),
                            ("oof_predictions.csv", pd.DataFrame({
                                "file": df["file"].to_numpy()[va], "fold": k,
                                "true": np.array(data.CLASSES)[y[va]], "pred": np.array(data.CLASSES)[pred]}))]:
            path = run / file
            table.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"  {name} fold {k}: macro-F1 {row['macro_f1']:.3f}  ({seconds:.0f} s)")
    return run


# ---------------------------------------------------------------- summary and choice
def choose(table, folds):
    """apply the selection rule to a summary table; adds columns rank, lost_folds_vs_top, chosen, reason"""
    table = table.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    top = table.iloc[0]
    top_f1 = folds[folds.config == top.config].set_index("fold")["macro_f1"]
    reasons, lost, candidates = [], [], []
    for _, r in table.iterrows():
        f1 = folds[folds.config == r.config].set_index("fold")["macro_f1"]
        n_lost = int((top_f1 > f1.reindex(top_f1.index)).sum())
        lost.append(n_lost)
        if r.config == top.config:
            reasons.append("highest mean macro-F1")
            candidates.append(r)
        elif r.macro_f1_mean < top.macro_f1_mean - top.macro_f1_std:
            reasons.append("more than 1 std below the top")
        elif n_lost >= 4:
            reasons.append(f"within 1 std, but lost {n_lost} of 5 folds to the top")
        else:
            reasons.append(f"within 1 std of the top, lost only {n_lost} of 5 folds")
            candidates.append(r)
    best = min(candidates, key=lambda r: (r.params, -r.macro_f1_mean))
    table["lost_folds_vs_top"] = lost
    table["chosen"] = np.where(table.config == best.config, "yes", "")
    if best.config != top.config:
        reasons[int(best["rank"]) - 1] += f" -> smallest of the close ones ({int(best.params):,} params)"
    table["reason"] = reasons
    return table


def summarise(results_dir, configs=None):
    """
    reads every complete run (5 folds) in results_dir/runs/ (or only the given config names) ->
    one row per config, ranked with choose(). Writes summary.csv and best_config.json.
    """
    results_dir = Path(results_dir).resolve()
    folds = pd.concat([pd.read_csv(p) for p in sorted(results_dir.glob("runs/*/folds.csv"))], ignore_index=True)
    complete = folds.groupby("config").fold.nunique().loc[lambda s: s == 5].index
    folds = folds[folds.config.isin(complete if configs is None else [c for c in configs if c in complete])]
    metrics = ["macro_f1", "accuracy", "macro_precision", "macro_recall"]
    table = folds.groupby("config")[metrics].agg(["mean", "std"])
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    cost = folds.groupby("config")[["params", "size_kb", "ms_per_clip", "seconds"]].mean()
    table = choose(table.join(cost).reset_index(), folds)
    if configs is None:
        table.round(4).to_csv(results_dir / "summary.csv", index=False)
        best = table[table.chosen == "yes"].iloc[0]
        run = results_dir / "runs" / best.config
        (results_dir / "best_config.json").write_text(json.dumps({
            "run": str(run.relative_to(CNN_DIR)).replace("\\", "/"),
            "config": json.loads((run / "config.json").read_text()),
            "cv": {m: round(float(best[f"{m}_mean"]), 4) for m in metrics},
            "cv_std": {m: round(float(best[f"{m}_std"]), 4) for m in metrics},
            "params": int(best.params), "size_kb": round(float(best.size_kb), 1),
            "ms_per_clip": round(float(best.ms_per_clip), 2), "reason": best.reason}, indent=2))
    return table


def per_class(true, pred):
    """class names -> one row per class: precision, recall, F1, clips (support), predicted"""
    p, r, f, n = precision_recall_fscore_support(true, pred, labels=data.CLASSES, zero_division=0)
    predicted = pd.Series(pred).value_counts().reindex(data.CLASSES, fill_value=0).to_numpy()
    return pd.DataFrame({"class": data.CLASSES, "precision": p, "recall": r, "f1": f, "clips": n,
                         "predicted": predicted}).round(4)


def save_confusion(true, pred, title, png, show=True):
    """
    confusion matrix with the % of each row written in every cell (rows = true class).
    writes <png> and the counts as <png>.csv; returns the counts
    """
    import matplotlib.pyplot as plt
    from shared import plots
    cm = evaluate.confusion(true, pred)
    pct = 100 * cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    ax = plots.confusion_matrix(cm, title=title)
    ax.figure.set_size_inches(9, 8)
    for i in range(len(pct)):
        for j in range(len(pct)):
            v = pct.iat[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 50 else plots.TEXT)
    ax.figure.tight_layout()
    ax.figure.savefig(png)
    cm.to_csv(Path(png).with_suffix(".csv"))
    plt.show() if show else plt.close(ax.figure)
    return cm


def load_run(results_dir, name):
    """folds, curves and out-of-fold predictions of one run"""
    run = Path(results_dir) / "runs" / name
    return (pd.read_csv(run / "folds.csv"), pd.read_csv(run / "curves.csv"),
            pd.read_csv(run / "oof_predictions.csv"))
