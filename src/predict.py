r"""Classify your own image(s) with a trained model.

python -m src.predict path\to\image.jpg                  # uses mobilenet_v2
python -m src.predict img1.png img2.bmp --arch resnet18
python -m src.predict some_folder\                       # every image in the folder
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from .data import CLASSES, EXTS, tfms
from .models import build


def expand(paths):
    """Files stay as they are; folders are replaced by every image inside them."""
    files = []
    for p in map(Path, paths):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    return files


def load(arch="mobilenet_v2", device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path("results") / f"{arch}_best.pt"
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found. Train first: python -m src.train --data data/NEU-CLS --arch {arch}")
    model, _ = build(arch, len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval(), device


@torch.no_grad()
def predict_files(files, arch="mobilenet_v2"):
    """Return one softmax probability vector (length 6, order = CLASSES) per file."""
    model, device = load(arch)
    t = tfms(train=False)   # same preprocessing as the test set: grayscale -> 3 channels, 224 px, ImageNet norm
    out = []
    for f in files:
        x = t(Image.open(f).convert("L")).unsqueeze(0).to(device)
        out.append(torch.softmax(model(x), 1)[0].cpu())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="image files or folders")
    ap.add_argument("--arch", default="mobilenet_v2", choices=["resnet18", "mobilenet_v2"])
    a = ap.parse_args()

    files = expand(a.paths)
    for f, probs in zip(files, predict_files(files, a.arch)):
        top = probs.argsort(descending=True)[:3]
        print(f"{f.name}: {CLASSES[top[0]]} ({probs[top[0]]:.1%})  |  next: "
              + ", ".join(f"{CLASSES[i]} {probs[i]:.1%}" for i in top[1:]))


if __name__ == "__main__":
    main()
