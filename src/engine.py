"""Training, evaluation, plotting and export helpers."""
import copy
import json
import math
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from . import config as C

sns.set_theme(style="whitegrid")


def set_seed(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)


@torch.no_grad()
def evaluate(model, loader, device=None):
    device = device or get_device()
    model.to(device).eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).float().cpu())
        labels.append(y)
    logits, labels = torch.cat(logits), torch.cat(labels)
    probs = logits.softmax(1)
    preds = probs.argmax(1)
    return {"loss": nn.functional.cross_entropy(logits, labels).item(),
            "acc": (preds == labels).float().mean().item(),
            "preds": preds.numpy(), "probs": probs.numpy(), "labels": labels.numpy()}


def fit(model, train_loader, val_loader, epochs, optimizer, scheduler=None,
        label="run", freeze_batchnorm=False):
    """Train and return a history DataFrame. The best-validation weights are restored."""
    device = get_device()
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best_acc, best_state = [], -1.0, None

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        if freeze_batchnorm:  # keep pretrained running statistics fixed
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        total = correct = loss_sum = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
                loss = loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += y.size(0)
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
        if scheduler:
            scheduler.step()

        val = evaluate(model, val_loader, device)
        row = {"run": label, "epoch": epoch, "train_loss": loss_sum / total,
               "train_acc": correct / total, "val_loss": val["loss"],
               "val_acc": val["acc"], "seconds": time.time() - start}
        history.append(row)
        print(f"[{label}] {epoch}/{epochs}  train {row['train_acc']:.3f}  "
              f"val {row['val_acc']:.3f}  loss {row['train_loss']:.3f}  {row['seconds']:.0f}s")

        if val["acc"] > best_acc:
            best_acc, best_state = val["acc"], copy.deepcopy(model.state_dict())
        if not math.isfinite(row["train_loss"]):
            print(f"[{label}] loss is not finite: training diverged, stopping.")
            break

    model.load_state_dict(best_state)
    return pd.DataFrame(history)


def plot_history(history, title="Training curves"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, name in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        for split, style in (("train", "--"), ("val", "-")):
            sns.lineplot(data=history, x="epoch", y=f"{split}_{metric}", ax=ax,
                         label=split, linestyle=style, marker="o")
        ax.set_title(name)
        ax.set_ylabel(name)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_comparison(history, title):
    """One line per run: training loss and validation accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, col, name in zip(axes, ("train_loss", "val_acc"),
                             ("Training loss", "Validation accuracy")):
        sns.lineplot(data=history, x="epoch", y=col, hue="run", marker="o", ax=ax)
        ax.set_title(name)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def summary_table(history):
    """Best validation accuracy, final train-val gap and time for each run."""
    rows = []
    for run, h in history.groupby("run", sort=False):
        last = h.iloc[-1]
        rows.append({"run": run, "best_val_acc": h.val_acc.max(),
                     "final_train_acc": last.train_acc,
                     "gap": last.train_acc - last.val_acc,
                     "final_train_loss": last.train_loss,
                     "total_seconds": h.seconds.sum()})
    return pd.DataFrame(rows).set_index("run").round(3)


def per_class_report(result):
    """Confusion matrix and per-class accuracy. Returns a Series sorted low to high."""
    cm = confusion_matrix(result["labels"], result["preds"], labels=range(10))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", ax=axes[0],
                xticklabels=C.CLASSES, yticklabels=C.CLASSES)
    axes[0].set(title="Confusion matrix (row-normalised)", xlabel="Predicted",
                ylabel="True")
    acc = pd.Series(norm.diagonal(), index=C.CLASSES).sort_values()
    sns.barplot(x=acc.values, y=acc.index, ax=axes[1])
    axes[1].set(title="Accuracy per class", xlim=(0, 1))
    plt.tight_layout()
    plt.show()
    off = norm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"Hardest class: {acc.index[0]} ({acc.iloc[0]:.1%}). "
          f"Easiest: {acc.index[-1]} ({acc.iloc[-1]:.1%}).")
    print(f"Most common mistake: {C.CLASSES[i]} predicted as {C.CLASSES[j]} "
          f"({off[i, j]:.1%} of {C.CLASSES[i]} images).")
    return acc


def save_result(name, **values):
    C.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (C.RESULT_DIR / f"{name}.json").write_text(json.dumps(values, indent=2))
