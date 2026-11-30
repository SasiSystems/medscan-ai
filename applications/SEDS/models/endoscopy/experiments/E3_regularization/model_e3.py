"""SEDS E3 - EfficientNet-B0 Model."""

import torch.nn as nn
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)


def create_model(
    num_classes=7,
    pretrained=True,
    dropout=0.5
):

    weights = (
        EfficientNet_B0_Weights.DEFAULT
        if pretrained
        else None
    )

    model = efficientnet_b0(
        weights=weights
    )

    input_features = (
        model.classifier[1].in_features
    )

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(
            input_features,
            num_classes
        )
    )

    return model


if __name__ == "__main__":

    model = create_model(
        num_classes=7,
        pretrained=False,
        dropout=0.5
    )

    print("=" * 60)
    print("SEDS E3 MODEL VERIFICATION")
    print("=" * 60)

    print("Architecture: EfficientNet-B0")
    print("Dropout:", model.classifier[0].p)
    print("Output classes:", model.classifier[1].out_features)

    print("=" * 60)