import torch
import torch.nn as nn
from galaxy.utils.util import PICS_SIZE

from galaxy.config import settings

torch.manual_seed(settings.SEED)


class CNN_MLP(nn.Module):
    def __init__(self, in_channels: int, n_out_classes: int = 1):
        super(CNN_MLP, self).__init__()

        self.cnn_layers = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            cnn_layer_output = torch.zeros(1, in_channels, PICS_SIZE, PICS_SIZE)
            mlp_layer_input = self.cnn_layers(cnn_layer_output).view(1, -1).shape[1]

        self.mlp_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(mlp_layer_input, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(32, n_out_classes),
            # nn.Sigmoid() #not needed when using criterion = nn.BCEWithLogitsLoss()
        )


    def forward(self, x):
        x = self.cnn_layers(x)
        x = self.mlp_layers(x)
        return x


def load_model(in_channels: int, n_out_classes: int = 1, model_size:str=None):
    model_ft = CNN_MLP(in_channels, n_out_classes)
    return model_ft
