# Windows PowerShell: full pipeline (~10-20 min on an RTX 5050)
python check_gpu.py
python -m src.train --data data/NEU-CLS --arch resnet18 --epochs 12
python -m src.train --data data/NEU-CLS --arch mobilenet_v2 --epochs 12
python -m src.evaluate_extra
