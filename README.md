# Steel Surface Defect Inspection

**Six-class steel surface defect classifier: 99.26% test accuracy with MobileNetV2 (2.23 M parameters), 3.61 ms per image on a laptop CPU through ONNX Runtime (8.90 MB model).**

On a hot-rolled steel line, a camera sees thousands of strip images per shift. This project asks a small, practical question: can a compact CNN sort six common defect types reliably enough to be a first filter, run on a CPU next to the line, and show *where* it is looking? It also measures where that answer stops being true (blur, noise, unseen conditions).

Classes: **crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.**

## Data
- **NEU surface defect database**, by K. Song and Y. Yan, Northeastern University (China). Grayscale 200 × 200 px images, 300 per class.
- **Copy used here:** the Kaggle mirror [`kaustubhdikshit/neu-surface-defect-database`](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) (NEU-DET release: same six classes and images as JPEG, plus box annotations that are not used). Its `train/` and `validation/` folders are merged and re-split by this project.
- **Duplicate removed:** `patches_105.jpg` is a byte-for-byte copy of `patches_101.jpg` (same SHA-256), so it was deleted to stop one image landing in both train and test. **1,799 images remain** (patches has 299).
- **Split:** stratified 70 / 15 / 15 with seed 42, saved in [`results/split.json`](results/split.json) so every script and both models use exactly the same images.

  | Split | Images | Used for |
  |---|---|---|
  | Train | 1,259 | learning the weights |
  | Validation | 270 (45 per class) | choosing the best epoch and the model |
  | Test | 270 (45 per class) | final scores, used once at the end |

- **Licence:** the authors provide the database free for research use with citation; it has no formal open licence. **The images are not in this repository** (the MIT licence below covers the code only).
- Citation: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, 285, 858–864, 2013.

## Method
1. **Transfer learning** from ImageNet: **ResNet18** (11.18 M parameters) and **MobileNetV2** (2.23 M, designed for embedded devices); only the final layer is replaced (6 outputs).
2. **Input:** grayscale copied to three channels, resized to 224 px, ImageNet normalisation. **Augmentation:** horizontal and vertical flips.
3. **Training:** AdamW (lr 3e-4, weight decay 1e-4), cosine learning-rate schedule, cross-entropy, batch 32, 12 epochs, mixed precision (AMP) on an NVIDIA RTX 5050 Laptop GPU.
4. **Selection on validation only:** the checkpoint with the best validation accuracy is kept; the model used for the extra evaluation is the one with the best validation accuracy. The test set is never used for a decision.
5. **Robustness:** test accuracy re-measured with Gaussian blur and Gaussian pixel noise, because a real camera is never as clean as a benchmark.
6. **Grad-CAM** heatmaps to check that the model looks at the defect, not the background texture.
7. **ONNX export** of the selected model, checked against PyTorch outputs, then CPU latency (batch 1, 200 timed runs after 20 warm-up runs) and file size.

## Results
All numbers below are copied from [`results/metrics.json`](results/metrics.json) and the per-model files in [`results/`](results/) (one run, seed 42).

### Test set (270 images)
| Model | Params | Test accuracy | Test macro-F1 | Best val accuracy | Train time (RTX 5050) |
|---|---|---|---|---|---|
| ResNet18 | 11.18 M | 0.9963 | 0.9963 | 1.0000 | 387.1 s |
| **MobileNetV2 (selected)** | 2.23 M | 0.9926 | 0.9926 | 1.0000 | 414.9 s |

**Errors:** the only mistakes are **scratches predicted as inclusion**, 1 image for ResNet18 and 2 for MobileNetV2; every other class is 45/45 for both models. Both defects appear as thin, elongated marks. Per-class precision and recall: [`resnet18_report.txt`](results/resnet18_report.txt), [`mobilenet_v2_report.txt`](results/mobilenet_v2_report.txt).

Both models reach 1.0000 validation accuracy, so they **tie** on the selection criterion; the evaluation script then selected MobileNetV2, and the robustness, Grad-CAM and ONNX results below are for it. The 0.37-point test gap between the two models is a single image.

![MobileNetV2 confusion matrix](results/mobilenet_v2_confusion_matrix.png)

<details><summary>ResNet18 confusion matrix</summary>

![ResNet18 confusion matrix](results/resnet18_confusion_matrix.png)
</details>

### Robustness (MobileNetV2, same 270 test images)
| Test condition | Accuracy |
|---|---|
| Clean | 0.9926 |
| Gaussian blur, radius 1 | 0.3963 |
| Gaussian blur, radius 2 | 0.3074 |
| Gaussian noise, σ = 10 | 0.7778 |
| Gaussian noise, σ = 25 | 0.5481 |

Mild blur alone cuts accuracy from 99% to 40%: the models rely on fine texture from one camera setup. There is no robustness plot in `results/` (the pipeline writes these numbers to `metrics.json` only); the table above is the complete result.

### Grad-CAM (MobileNetV2, 2 test images per class)
![MobileNetV2 Grad-CAM](results/mobilenet_v2_gradcam.png)

The heatmaps mostly sit on the defects (scratch lines, inclusion streaks). For crazing and pitted surface, which cover most of the image, the heat is broad rather than tied to individual marks.

### Deployment benchmark (MobileNetV2, ONNX Runtime, CPU, batch 1)
| File size | Mean latency | p95 latency | Max abs. difference vs PyTorch |
|---|---|---|---|
| 8.90 MB | 3.61 ms | 4.81 ms | 3.34e-06 |

CPU: AMD64 Family 25 Model 117 (laptop, as reported by Python's `platform` module). 200 timed runs.

## Sanity checks & limitations
- **Validation = 1.0000 from epoch 2 is expected, not a red flag.** NEU is a small, clean, well-lit benchmark on which published CNNs routinely reach 99–100%. Test accuracy (0.9926 / 0.9963) is slightly *below* validation, the usual pattern when nothing has leaked.
- **No leakage across splits:** checked on `results/split.json`, there is no file path and no identical image content (SHA-256) shared between train, validation and test (1,799 unique images). This rules out exact copies only; near-duplicate crops from the same steel strip were not checked.
- **Validation saturates:** at 1.0000 it can no longer separate epochs or models, so the "best" checkpoint is simply the first epoch to reach it, and the final model choice is a tie.
- **Single split, single seed:** no cross-validation and no confidence intervals.
- **Small test set:** 270 images, so **each error is 0.37 percentage points**; ResNet18 vs MobileNetV2 differ by one image.
- **No "no defect" class:** the model always outputs one of six defects, even for a clean surface or an unrelated photo, sometimes with high confidence.
- **Narrow conditions:** one camera, one lighting setup. Latency is for one laptop CPU at batch 1, not an edge board.

## Next steps (if shipped to production)
- **Blur- and noise-aware augmentation** (random Gaussian blur, noise, contrast and brightness changes), then re-run the robustness table to measure the gain.
- **A `no_defect` class and an out-of-distribution guard:** collect defect-free images from the target line, and reject low-confidence predictions with a threshold tuned on validation data (or flag them for a human).
- **Multi-seed or stratified k-fold validation** to report mean ± spread instead of a single number, and a harder validation signal (loss or calibration) once accuracy saturates.
- Images from the target camera and lighting; localisation with bounding boxes (the NEU-DET annotations) as a follow-up.

## How to run
Tested on Windows 11, Python 3.12, NVIDIA RTX 5050 Laptop GPU (8 GB). Batch 32 at 224 px used under 1 GB of VRAM.

### 1. Setup
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8+ for RTX 50-series
pip install -r requirements.txt
python check_gpu.py                 # must print: cuda available: True
```

### 2. Data
Download the Kaggle copy (needs a Kaggle account and API token, `pip install kaggle`), then flatten it into `data/NEU-CLS/<class>/` and drop the duplicate:
```powershell
kaggle datasets download -d kaustubhdikshit/neu-surface-defect-database -p data/_kaggle --unzip
Get-ChildItem data\_kaggle -Recurse -Filter *.jpg | ForEach-Object {
    $c = $_.Directory.Name; New-Item -ItemType Directory -Force "data\NEU-CLS\$c" | Out-Null
    Copy-Item $_.FullName "data\NEU-CLS\$c\" }
Remove-Item data\NEU-CLS\patches\patches_105.jpg
Remove-Item -Recurse data\_kaggle
```
Expected: 300 images per class, 299 for patches, 1,799 in total. Because `results/split.json` is committed, training reuses the exact split reported above (delete it only if you want a new split).

### 3. Train (writes `results/<arch>_best.pt`, `_metrics.json`, `_report.txt`, `_confusion_matrix.png`)
```powershell
python -m src.train --data data/NEU-CLS --arch resnet18 --epochs 12
python -m src.train --data data/NEU-CLS --arch mobilenet_v2 --epochs 12
```

### 4. Evaluate: robustness, Grad-CAM and ONNX export + CPU latency
```powershell
python -m src.evaluate_extra        # selected model -> results/metrics.json, <arch>_gradcam.png, <arch>.onnx
```
`python -m src.evaluate_extra --arch resnet18` produces `resnet18_gradcam.png` and `resnet18.onnx`, but it also **overwrites `results/metrics.json`** with ResNet18 as `best_model`; re-run without `--arch` afterwards to restore the reported summary.

`./run_all.ps1` runs steps 3 and 4 in one go.

### 5. Predict on your own images
```powershell
python -m src.predict path\to\image.jpg                     # one image (MobileNetV2)
python -m src.predict img1.jpg img2.png --arch resnet18     # several images, other model
python -m src.predict path\to\folder                        # every .jpg/.png/.bmp in a folder
```
Prints the top class with its probability and the next two classes. Images unlike NEU (other cameras, phone photos, clean steel) are outside what the model was trained for; see the limitations.

### 6. Smoke test
```powershell
python scripts/smoke_test.py        # exit code 0 = pass
```
Loads `results/split.json`, takes the first 5 test images, runs `src.predict` on them and checks that every prediction is a valid class with probabilities summing to 1. Needs the trained checkpoint and the images (steps 2–3).

Offline pipeline check without the real dataset: `python tests/make_synthetic.py data/_synthetic`, then `python -m src.train --data data/_synthetic --arch mobilenet_v2 --epochs 1 --no-pretrained`. Those numbers are meaningless by design, and you must delete `results/` and `data/_synthetic` afterwards, or the fake `split.json` will be reused.

## Repository layout
```
src/data.py              dataset discovery, labels, stratified split
src/models.py            ResNet18 / MobileNetV2 heads
src/train.py             training + test metrics + confusion matrix
src/evaluate_extra.py    robustness, Grad-CAM, ONNX export, CPU latency -> results/metrics.json
src/predict.py           classify your own images
scripts/smoke_test.py    5-image end-to-end check
check_gpu.py             CUDA sanity check
run_all.ps1              train both models + extra evaluation
tests/make_synthetic.py  fake data for pipeline testing only
results/                 metrics, reports, plots and split.json (checkpoints and ONNX are git-ignored)
```

## Licence
Code: [MIT](LICENSE). The NEU images are not covered by this licence and are not redistributed here.
