"""CIFAR-10 loading and splitting."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2

from . import config as C


class ArrayDataset(Dataset):
    """Wraps uint8 images (N, 32, 32, 3). Returns float tensors (3, 32, 32) in [0, 1].

    Normalisation is NOT done here. It lives inside the model, so the API you build
    later cannot apply a different preprocessing from the one used in training.
    """

    def __init__(self, images, labels, augment=False):
        self.images, self.labels = images, labels
        self.aug = v2.Compose([v2.RandomCrop(32, padding=4),
                               v2.RandomHorizontalFlip()]) if augment else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i].copy()).permute(2, 0, 1).float() / 255
        if self.aug:
            x = self.aug(x)
        return x, int(self.labels[i])


def _fake(n, seed):
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 10
    images = rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)
    return images, labels


def load_arrays():
    """Return dict with train / val / test as (images, labels).

    The 50,000 official training images are split into train and validation.
    The 10,000 test images are kept for the final score only.
    """
    if C.SMOKE:
        return {"train": _fake(200, 0), "val": _fake(100, 1), "test": _fake(100, 2)}

    tr = datasets.CIFAR10(C.DATA_DIR, train=True, download=True)
    te = datasets.CIFAR10(C.DATA_DIR, train=False, download=True)
    x, y = tr.data, np.array(tr.targets)
    x_test, y_test = te.data, np.array(te.targets)

    order = np.random.default_rng(C.SEED).permutation(len(y))
    train_idx, val_idx = order[:45000], order[45000:]
    n_train, n_val, n_test = (5000, 1000, 2000) if C.FAST_RUN else (45000, 5000, 10000)
    train_idx, val_idx = train_idx[:n_train], val_idx[:n_val]
    return {"train": (x[train_idx], y[train_idx]),
            "val": (x[val_idx], y[val_idx]),
            "test": (x_test[:n_test], y_test[:n_test])}


def make_loaders(augment=True, batch_size=C.BATCH_SIZE, train_size=None):
    arrays = load_arrays()
    xtr, ytr = arrays["train"]
    if train_size:
        xtr, ytr = xtr[:train_size], ytr[:train_size]
    kw = dict(num_workers=C.NUM_WORKERS, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(ArrayDataset(xtr, ytr, augment), batch_size, shuffle=True, **kw),
        DataLoader(ArrayDataset(*arrays["val"]), batch_size, **kw),
        DataLoader(ArrayDataset(*arrays["test"]), batch_size, **kw),
    )
