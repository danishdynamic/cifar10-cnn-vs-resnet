"""Model definitions. The FastAPI app will import these too."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from . import config as C


class Classifier(nn.Module):
    """Preprocessing + network. Input: (N, 3, 32, 32) floats in [0, 1]. Output: logits."""

    def __init__(self, net, mean, std, size):
        super().__init__()
        self.net, self.size = net, size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        if self.size != 32:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
        return self.net((x - self.mean) / self.std)


def conv_block(c_in, c_out, batchnorm=True):
    """Two 3x3 convolutions (stride 1, padding 1 keeps the size), then 2x2 pooling."""
    layers = []
    for a, b in ((c_in, c_out), (c_out, c_out)):
        layers.append(nn.Conv2d(a, b, kernel_size=3, stride=1, padding=1,
                                bias=not batchnorm))
        if batchnorm:
            layers.append(nn.BatchNorm2d(b))
        layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class SimpleCNN(nn.Module):
    def __init__(self, channels=(64, 128, 256), batchnorm=True, dropout=0.3):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out, batchnorm))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(c_in, 10))

    def forward(self, x):
        return self.head(self.features(x))


def init_weights(model, method):
    """Re-initialise conv and linear layers: kaiming, xavier, zeros or large."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if method == "kaiming":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif method == "xavier":
                nn.init.xavier_uniform_(m.weight)
            elif method == "zeros":
                nn.init.zeros_(m.weight)
            elif method == "large":
                nn.init.normal_(m.weight, std=1.0)
            else:
                raise ValueError(method)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


def build_custom(channels=(64, 128, 256), batchnorm=True, dropout=0.3, init="kaiming"):
    net = init_weights(SimpleCNN(channels, batchnorm, dropout), init)
    return Classifier(net, C.CIFAR_MEAN, C.CIFAR_STD, size=32)


def build_resnet18(pretrained=True, size=128):
    weights = ResNet18_Weights.DEFAULT if pretrained and not C.SMOKE else None
    net = resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, 10)  # new 10-class head
    return Classifier(net, C.IMAGENET_MEAN, C.IMAGENET_STD, size=64 if C.SMOKE else size)
