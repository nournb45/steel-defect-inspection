# Steel Surface Defect Inspection

**Six-class steel defect classifier: [TO FILL]% test accuracy, [TO FILL] ms per image on a laptop CPU through ONNX Runtime ([TO FILL] MB model).**

On a hot-rolled steel line, a camera sees thousands of strip images per shift. This project asks a small, practical question: can a compact CNN sort six common defect types reliably enough to be a first filter, run on a CPU next to the line, and show *where* it is looking?

## Data
- **NEU surface defect database, classification version (NEU-CLS)**, by K. Song and Y. Yan, Northeastern University, China. 1,800 grayscale images (200 × 200 px), 300 per class: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches.
- Source: http://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm (mirrors exist on Kaggle and figshare).
- **Licence:** the authors provide it free for research use and ask for citation; it has no formal open-source licence. The images are therefore **not** in this repo. Download them yourself and put them in `data/NEU-CLS/` (any sub-folder layout works; labels come from file names like `Cr_12.bmp` or from class-named folders).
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
| ResNet18 | [TO FILL] M | [TO FILL] | [TO FILL] | [TO FILL] s |
| MobileNetV2 | [TO FILL] M | [TO FILL] | [TO FILL] | [TO FILL] s |

| Test condition (selected model) | Accuracy |
|---|---|
| Clean | [TO FILL] |
| Blur r=1 / r=2 | [TO FILL] / [TO FILL] |
| Noise σ=10 / σ=25 | [TO FILL] / [TO FILL] |

ONNX on CPU ([TO FILL: CPU model]): [TO FILL] MB, mean [TO FILL] ms, p95 [TO FILL] ms per image. Max difference vs PyTorch: [TO FILL].

![Confusion matrix](results/resnet18_confusion_matrix.png)
![Grad-CAM](results/resnet18_gradcam.png)
*(Replace with the file names of the selected model if it is MobileNetV2.)*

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
