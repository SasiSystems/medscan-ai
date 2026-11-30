"""SEDS EfficientNet-B0 seven-class model. Research use only."""
import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = [
    "barretts",
    "barretts_short_segment",
    "barretts_ungraded",
    "esophagitis_a",
    "esophagitis_b_d",
    "esophagitis_ungraded",
    "normal_esophagus",
]
NUM_CLASSES = len(CLASS_NAMES)


class SEDSEfficientNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, NUM_CLASSES),
        )

    def forward(self, x):
        return self.backbone(x)


def create_model(pretrained=True):
    return SEDSEfficientNet(pretrained=pretrained)


if __name__ == "__main__":
    model = create_model(pretrained=False)
    sample = torch.randn(1, 3, 224, 224)
    print("Input:", tuple(sample.shape))
    print("Output:", tuple(model(sample).shape))
    print("Classes:", CLASS_NAMES)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
