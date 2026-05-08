import torch
import torch.nn as nn
from torchvision.models import vgg16

from galaxy.config import settings

torch.manual_seed(settings.SEED)


def load_model(in_channels: int, n_out_classes: int = 1, model_size: str = None):
    model = vgg16()

    if in_channels != 3:
        model.features[0] = nn.Conv2d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        nn.init.kaiming_normal_(model.features[0].weight, mode='fan_out', nonlinearity='relu')
        if model.features[0].bias is not None:
            nn.init.zeros_(model.features[0].bias)

    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, n_out_classes)

    return model