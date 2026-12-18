# Steel Surface Defect Inspection

**Six-class steel defect classifier: 99.26% test accuracy (MobileNetV2), 3.61 ms per image on a laptop CPU through ONNX Runtime (8.90 MB model).**

On a hot-rolled steel line, a camera sees thousands of strip images per shift. This project asks a small, practical question: can a compact CNN sort six common defect types reliably enough to be a first filter, run on a CPU next to the line, and show *where* it is looking?

## Data
- **NEU surface defect database, classification version (NEU-CLS)**, by K. Song and Y. Yan, Northeastern University, China. 1,800 grayscale images (200 × 200 px), 300 per class: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches.
- Source: http://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm (mirrors exist on Kaggle and figshare).
- **Licence:** the authors provide it free for research use and ask for citation; it has no formal open-source licence. The images are therefore **not** in this repo. Download them yourself and put them in `data/NEU-CLS/` (any sub-folder layout works; labels come from file names like `Cr_12.bmp` or from class-named folders).
- **Copy used for the results below:** the Kaggle mirror `kaustubhdikshit/neu-surface-defect-database` (the NEU-DET release: the same six classes, 300 JPEG images each, plus box annotations that are not used here). Its train and validation folders were merged and re-split by this project. One image, `patches_105.jpg`, is a byte-identical copy of `patches_101.jpg` and was removed so it cannot sit in both train and test: **1,799 images** (patches has 299).
- Citation: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, 285, 858–864, 2013.

## Method
1. Stratified 70 / 15 / 15 split with a fixed seed (`results/split.json`), so both models are tested on exactly the same 270 images.
2. Fine-tuned two ImageNet models: **ResNet18** (11.2 M parameters) and **MobileNetV2** (2.2 M, designed for embedded devices). Grayscale is copied to three channels and resized to 224 px. Augmentation: horizontal and vertical flips. AdamW, cosine learning-rate schedule, mixed precision on the GPU.
3. The best epoch is chosen on **validation**. The test set is used once, at the end.
4. **Robustness:** test accuracy re-measured with Gaussian blur and sensor-like noise, because a real camera is never as clean as a benchmark.
5. **Grad-CAM** heatmaps to check that the model looks at the defect, not at the background texture.
6. **ONNX export** of the selected model, checked against PyTorch outputs. Then CPU latency (batch 1, 200 runs after warm-up) and file size.

## Results (from `results/metrics.json`)
| Model | Params | Test accuracy | Macro-F1 | Train time (RTX 5050) |
|---|---|---|---|---|
| ResNet18 | 11.18 M | 0.9963 | 0.9963 | 387.1 s |
| MobileNetV2 | 2.23 M | 0.9926 | 0.9926 | 414.9 s |

Both models reached 1.0000 validation accuracy (from epoch 2), so they tie on the selection criterion; the evaluation script selected **MobileNetV2**, and the robustness, Grad-CAM and ONNX results below are for it. Test set: 270 images, 45 per class.

| Test condition (selected model: MobileNetV2) | Accuracy |
|---|---|
| Clean | 0.9926 |
| Blur r=1 / r=2 | 0.3963 / 0.3074 |
| Noise σ=10 / σ=25 | 0.7778 / 0.5481 |

ONNX on CPU (AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD): 8.90 MB, mean 3.61 ms, p95 4.81 ms per image (batch 1, 200 runs). Max difference vs PyTorch: 3.34e-06.

![Confusion matrix](results/mobilenet_v2_confusion_matrix.png)
![Grad-CAM](results/mobilenet_v2_gradcam.png)

**What I learned:** [TO FILL after the run, in two or three of your own sentences. For example, which classes get confused, and how much accuracy drops under noise.]

## How to run
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8+ for RTX 50-series
pip install -r requirements.txt
python check_gpu.py            # must print: cuda available: True
./run_all.ps1                  # trains both models, then robustness, Grad-CAM, ONNX
```
Fits easily in 8 GB VRAM (batch 32 at 224 px uses roughly 2–3 GB). Offline pipeline check without the dataset: `python tests/make_synthetic.py data/_synthetic`, then train with `--data data/_synthetic --no-pretrained`. Those numbers are meaningless by design.

## Limitations
- NEU-CLS is small, balanced and well-lit. High accuracy here does **not** mean the model is ready for a factory line. It would need images from the target camera, lighting changes and an "OK / no defect" class.
- One dataset split, one seed. No cross-validation or confidence intervals.
- Latency is measured on one laptop CPU at batch size 1, not on a microcontroller or edge board.
- Classification only. Locating defects with boxes (NEU-DET) is a natural next step.

## Repository layout
```
src/data.py            dataset discovery, labels, stratified split
src/models.py          ResNet18 / MobileNetV2 heads
src/train.py           training + test metrics + confusion matrix
src/evaluate_extra.py  robustness, Grad-CAM, ONNX export, CPU latency -> results/metrics.json
check_gpu.py           CUDA sanity check
tests/make_synthetic.py  fake data for pipeline testing only
```
