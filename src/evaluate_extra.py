"""Robustness test, Grad-CAM, ONNX export and CPU latency for the chosen model.

python -m src.evaluate_extra            # picks the model with best validation accuracy
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageFilter
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import load_split, DefectDataset, CLASSES, tfms, MEAN, STD
from .models import build
from .train import predict

OUT = Path("results")


def pick_best():
    ms = {p.stem.replace("_metrics", ""): json.loads(p.read_text()) for p in OUT.glob("*_metrics.json")}
    if not ms:
        raise SystemExit("Train at least one model first (python -m src.train ...)")
    best = max(ms, key=lambda k: ms[k]["best_val_accuracy"])   # chosen on validation, not test
    return best, ms


def load_model(arch, device):
    m, layer = build(arch, len(CLASSES), pretrained=False)
    m.load_state_dict(torch.load(OUT / f"{arch}_best.pt", map_location=device))
    return m.to(device).eval(), layer


class AddNoise:
    def __init__(self, sigma, seed=0): self.sigma, self.rng = sigma, np.random.default_rng(seed)
    def __call__(self, img):
        a = np.asarray(img, dtype=np.float32) + self.rng.normal(0, self.sigma, np.asarray(img).shape)
        from PIL import Image
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def robustness(model, items, device):
    cases = {"clean": None,
             "blur r=1": lambda im: im.filter(ImageFilter.GaussianBlur(1)),
             "blur r=2": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
             "noise sigma=10": AddNoise(10), "noise sigma=25": AddNoise(25)}
    res = {}
    for name, f in cases.items():
        y, p = predict(model, DataLoader(DefectDataset(items, extra=f), batch_size=64), device)
        res[name] = accuracy_score(y, p)
        print(f"  {name:15s} acc={res[name]:.4f}")
    return res


def gradcam(model, layer, items, device, path, n_per_class=2):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    t = tfms(False)
    chosen = []
    for c in range(len(CLASSES)):
        chosen += [it for it in items if it[1] == c][:n_per_class]
    fig, axes = plt.subplots(2, len(chosen) // 2, figsize=(2.2 * len(chosen) // 2, 4.8))
    from PIL import Image
    for ax, (p, y) in zip(axes.T.flatten(), chosen):
        img = Image.open(p).convert("L")
        x = t(img).unsqueeze(0).to(device).requires_grad_(True)
        model.zero_grad(); out = model(x); pred = out.argmax(1).item()
        out[0, pred].backward()
        w = grads["g"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * acts["a"]).sum(1)).squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)) / 255.0
        ax.imshow(img, cmap="gray"); ax.imshow(cam, cmap="jet", alpha=0.4); ax.axis("off")
        ax.set_title(f"true {CLASSES[y][:9]}\npred {CLASSES[pred][:9]}", fontsize=8,
                     color="black" if pred == y else "red")
    h1.remove(); h2.remove()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def export_and_time(model, arch, n=200):
    import onnxruntime as ort
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    path = OUT / f"{arch}.onnx"
    torch.onnx.export(model, dummy, str(path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    with torch.no_grad():
        diff = float(np.abs(sess.run(None, {"image": x})[0] - model(torch.from_numpy(x)).numpy()).max())
    for _ in range(20):
        sess.run(None, {"image": x})
    times = []
    for _ in range(n):
        t0 = time.perf_counter(); sess.run(None, {"image": x}); times.append((time.perf_counter() - t0) * 1000)
    return {"file": path.name, "size_mb": path.stat().st_size / 1e6, "max_abs_diff_vs_torch": diff,
            "cpu_latency_ms_mean": float(np.mean(times)), "cpu_latency_ms_p95": float(np.percentile(times, 95)),
            "runs": n, "batch_size": 1}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arch"); a = ap.parse_args()
    best, ms = pick_best()
    arch = a.arch or best
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = load_split()
    model, layer = load_model(arch, device)
    print(f"Robustness ({arch}, test set):")
    rob = robustness(model, split["test"], device)
    gradcam(model, layer, split["test"], device, OUT / f"{arch}_gradcam.png")
    onnx_info = export_and_time(model, arch)
    print("ONNX:", onnx_info)
    summary = {
        "best_model": arch,
        "models": {k: {kk: v[kk] for kk in ["test_accuracy", "test_macro_f1", "best_val_accuracy",
                                            "params_m", "train_time_s", "device", "gpu", "pretrained"]}
                   for k, v in ms.items()},
        "robustness_test_accuracy": rob,
        "onnx": onnx_info,
        "cpu": __import__("platform").processor() or __import__("platform").machine(),
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("Wrote results/metrics.json")


if __name__ == "__main__":
    main()
