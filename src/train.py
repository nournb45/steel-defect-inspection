"""Fine-tune one architecture, keep the best epoch on validation, evaluate once on test.

python -m src.train --data data/NEU-CLS --arch resnet18 --epochs 12
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import make_split, load_split, DefectDataset, CLASSES
from .models import build


def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        ps.append(out.argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/NEU-CLS")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)        # ~2-3 GB VRAM at 224px with AMP
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=2)     # Windows: keep small
    ap.add_argument("--no-pretrained", action="store_true", help="only for offline smoke tests")
    a = ap.parse_args()

    seed_all()
    out = Path("results"); out.mkdir(exist_ok=True)
    split = load_split() if (out / "split.json").exists() else make_split(a.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    dl = lambda k, tr: DataLoader(DefectDataset(split[k], train=tr), batch_size=a.bs, shuffle=tr,
                                  num_workers=a.workers, pin_memory=device.type == "cuda")
    tr_dl, va_dl, te_dl = dl("train", True), dl("val", False), dl("test", False)

    model, _ = build(a.arch, len(CLASSES), pretrained=not a.no_pretrained)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    best, history, t0 = -1.0, [], time.time()
    ckpt = out / f"{a.arch}_best.pt"
    for ep in range(1, a.epochs + 1):
        model.train(); total = 0.0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item() * len(y)
        sched.step()
        yv, pv = predict(model, va_dl, device)
        va_acc = accuracy_score(yv, pv)
        history.append({"epoch": ep, "train_loss": total / len(tr_dl.dataset), "val_acc": va_acc})
        print(f"epoch {ep:2d}  loss {history[-1]['train_loss']:.4f}  val_acc {va_acc:.4f}")
        if va_acc > best:
            best = va_acc; torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    yt, pt = predict(model, te_dl, device)
    cm = confusion_matrix(yt, pt, labels=range(len(CLASSES)))
    plot_cm(cm, out / f"{a.arch}_confusion_matrix.png", f"{a.arch} - test set (n={len(yt)})")
    metrics = {
        "arch": a.arch, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "pretrained": not a.no_pretrained, "epochs": a.epochs, "batch_size": a.bs,
        "train_time_s": round(time.time() - t0, 1),
        "best_val_accuracy": best,
        "test_accuracy": accuracy_score(yt, pt),
        "test_macro_f1": f1_score(yt, pt, average="macro"),
        "test_n": int(len(yt)),
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "confusion_matrix": cm.tolist(),
        "history": history,
    }
    (out / f"{a.arch}_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / f"{a.arch}_report.txt").write_text(classification_report(yt, pt, target_names=CLASSES, digits=4))
    print(f"TEST accuracy {metrics['test_accuracy']:.4f}  macro-F1 {metrics['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
