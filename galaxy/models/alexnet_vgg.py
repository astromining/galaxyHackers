import torch
import torch.nn as nn
from torchvision import models
from galaxy.config import settings

torch.manual_seed(settings.SEED)

class AlexNet_VGG(nn.Module):
    def __init__(self, num_ftrs, n_out_classes):
        super(AlexNet_VGG, self).__init__()
        self.num_ftrs = num_ftrs

        VGG_fc = nn.Sequential(
            nn.Linear(num_ftrs, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, n_out_classes),
        )

        self.classifier = VGG_fc

    def forward(self, x):
        x = self.classifier(x)
        return x


def load_model(in_channels:int, n_out_classes:int, model_size:str=None):

    model_ft = models.alexnet()

    new_features = nn.Sequential(*list(model_ft.features.children()))
    new_features[0] = nn.Conv2d(in_channels, 64, kernel_size=11, stride=4, padding=2)

    model_ft.features = new_features

    num_ftrs = model_ft.classifier[1].in_features

    model_ft.classifier = AlexNet_VGG(num_ftrs, n_out_classes=n_out_classes)

    return model_ft
