"""Run this before any training. Expected on your laptop: True / NVIDIA GeForce RTX 5050 Laptop GPU / sm_120."""
import torch

print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("compute capability: sm_%d%d" % torch.cuda.get_device_capability(0))
    print("arch list in this build:", torch.cuda.get_arch_list())
    x = torch.randn(2048, 2048, device="cuda")
    print("matmul OK, VRAM used (MB):", round(torch.cuda.memory_allocated() / 1e6, 1), "| total (GB):",
          round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), (x @ x).shape)
else:
    print("No GPU. Check: nvidia-smi works? torch installed from the cu128+ index (not the CPU wheel)?")
