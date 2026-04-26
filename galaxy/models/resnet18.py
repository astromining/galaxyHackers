import torch
import torch.nn as nn
from torchvision import models

from galaxy.config import settings

torch.manual_seed(settings.SEED)

class ResNet18(nn.Module):
    def __init__(self, in_channels: int, n_out_classes:int):
        super(ResNet18, self).__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        self.resnet.conv1 = nn.Conv2d(
            in_channels,
            self.resnet.conv1.out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )


        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, n_out_classes)
        )

    def forward(self, x):
        x = self.resnet(x)
        return x


def load_model(in_channels:int, n_out_classes:int, model_size:str=None):
    model = ResNet18(in_channels=in_channels, n_out_classes=n_out_classes)
    return model