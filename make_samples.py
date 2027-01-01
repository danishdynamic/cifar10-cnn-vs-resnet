# make_samples.py
from pathlib import Path
from torchvision import datasets
from src import config as C

test = datasets.CIFAR10(C.DATA_DIR, train=False)
out = Path("samples")
out.mkdir(exist_ok=True)

saved = set()
for image, label in test:
    if label not in saved:
        image.save(out / f"{C.CLASSES[label]}.png")
        saved.add(label)
    if len(saved) == 10:
        break