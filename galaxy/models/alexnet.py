import torch
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights

from galaxy.config import settings

torch.manual_seed(settings.SEED)


def load_model(in_channels: int, n_out_classes: int = 1, model_size: str = None):
    model = alexnet(weights=AlexNet_Weights.DEFAULT)
    # TODO: requires modification for in_channels != 3

    num_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(num_features, n_out_classes)

    return model