import torch.nn as nn
from torchvision import models


def build(arch: str, num_classes=6, pretrained=True):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        target_layer = m.layer4[-1]
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        target_layer = m.features[-1]
    else:
        raise ValueError(arch)
    return m, target_layer
