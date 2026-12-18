"""Find NEU-CLS images, assign labels, and make a reproducible stratified split."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
# NEU-CLS file prefixes (e.g. "Cr_12.bmp") and common folder names used by mirrors
ALIASES = {
    "cr": "crazing", "crazing": "crazing",
    "in": "inclusion", "inclusion": "inclusion",
    "pa": "patches", "patches": "patches",
    "ps": "pitted_surface", "pitted_surface": "pitted_surface", "pitted": "pitted_surface",
    "rs": "rolled-in_scale", "rolled-in_scale": "rolled-in_scale", "rolled": "rolled-in_scale",
    "sc": "scratches", "scratches": "scratches",
}
EXTS = {".bmp", ".jpg", ".jpeg", ".png"}


def label_of(path: Path):
    stem_prefix = path.stem.split("_")[0].lower()
    if stem_prefix in ALIASES:
        return ALIASES[stem_prefix]
    for parent in path.parents:
        key = parent.name.lower()
        if key in ALIASES:
            return ALIASES[key]
    return None


def discover(root):
    items = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in EXTS:
            lab = label_of(p)
            if lab is not None:
                items.append((str(p), CLASSES.index(lab)))
    if not items:
        raise SystemExit(f"No labelled images found under {root}. See README > Data.")
    return items


def make_split(root, out="results/split.json", seed=42):
    """70/15/15 stratified split, saved so every script uses the same test images."""
    items = discover(root)
    paths, labels = zip(*items)
    tr_p, tmp_p, tr_y, tmp_y = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=seed)
    va_p, te_p, va_y, te_y = train_test_split(tmp_p, tmp_y, test_size=0.50, stratify=tmp_y, random_state=seed)
    split = {k: list(zip(p, y)) for k, p, y in
             [("train", tr_p, tr_y), ("val", va_p, va_y), ("test", te_p, te_y)]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(split))
    counts = {k: np.bincount([y for _, y in v], minlength=len(CLASSES)).tolist() for k, v in split.items()}
    print("Split sizes per class:", counts)
    return split


def load_split(path="results/split.json"):
    split = json.loads(Path(path).read_text())
    # split.json was written on Windows; "/" works on every OS, so the same split loads anywhere
    return {k: [(p.replace("\\", "/"), y) for p, y in v] for k, v in split.items()}


MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def tfms(train: bool, size=224):
    base = [transforms.Grayscale(num_output_channels=3), transforms.Resize((size, size))]
    aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()] if train else []
    return transforms.Compose(base + aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class DefectDataset(Dataset):
    def __init__(self, items, train=False, size=224, extra=None):
        self.items, self.t, self.extra = items, tfms(train, size), extra

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("L")
        if self.extra is not None:          # used by robustness tests (blur / noise)
            img = self.extra(img)
        return self.t(img), torch.tensor(y)
