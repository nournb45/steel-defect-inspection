"""Create a tiny FAKE dataset with NEU-style file names, only to check that the pipeline runs.
Numbers produced on it mean nothing and must never be reported."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/_synthetic")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
for k, prefix in enumerate(["Cr", "In", "Pa", "PS", "RS", "Sc"]):
    for i in range(20):
        a = rng.normal(120, 20, (200, 200))
        a[:, k * 30:(k * 30) + 20] += 60          # class-dependent stripe so it is learnable
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(out / f"{prefix}_{i + 1}.bmp")
print("wrote", out)
