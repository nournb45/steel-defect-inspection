"""One-command check that a trained model loads and predicts sensibly.

python scripts/smoke_test.py                 # mobilenet_v2
python scripts/smoke_test.py --arch resnet18

Needs: results/split.json, results/<arch>_best.pt and the images under data/NEU-CLS/
(the checkpoint and images are not in git; run the training first).
Takes the first 5 images of the test split (deterministic), runs src.predict on them and checks
that every output is a valid class with probabilities that sum to 1. Exit code 0 = pass.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CLASSES, load_split  # noqa: E402
from src.predict import predict_files  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v2", choices=["resnet18", "mobilenet_v2"])
    ap.add_argument("-n", type=int, default=5)
    a = ap.parse_args()

    os.chdir(ROOT)                   # paths in split.json are relative to the repo root
    items = load_split()["test"][: a.n]
    missing = [p for p, _ in items if not Path(p).exists()]
    if missing:
        sys.exit(f"FAIL: images not found (put NEU images in data/NEU-CLS/): {missing}")

    probs = predict_files([Path(p) for p, _ in items], a.arch)
    failures, correct = 0, 0
    for (path, label), pr in zip(items, probs):
        ok = len(pr) == len(CLASSES) and bool((pr >= 0).all()) and abs(float(pr.sum()) - 1.0) < 1e-4
        pred = int(pr.argmax())
        correct += pred == label
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {Path(path).name:28s} true={CLASSES[label]:16s} "
              f"pred={CLASSES[pred]:16s} p={float(pr[pred]):.3f} sum={float(pr.sum()):.6f}")

    print(f"{a.arch}: {len(items) - failures}/{len(items)} valid outputs, {correct}/{len(items)} correct")
    if failures:
        sys.exit(1)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
