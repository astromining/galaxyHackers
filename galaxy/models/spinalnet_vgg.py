import torch
import torch.nn as nn
import torchvision.models as models

from galaxy.config import settings

torch.manual_seed(settings.SEED)

class SpinalNet_VGG(nn.Module):
    def __init__(self, num_ftrs, half_in_size, layer_width, n_out_classes=1):
        super(SpinalNet_VGG, self).__init__()
        self.half_in_size = half_in_size

        self.fc_spinal_layer1 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(half_in_size, layer_width),
            nn.BatchNorm1d(layer_width),
            nn.ReLU(inplace=True),
        )
        self.fc_spinal_layer2 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(half_in_size + layer_width, layer_width),
            nn.BatchNorm1d(layer_width),
            nn.ReLU(inplace=True),
        )
        self.fc_spinal_layer3 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(half_in_size + layer_width, layer_width),
            nn.BatchNorm1d(layer_width),
            nn.ReLU(inplace=True),
        )
        self.fc_spinal_layer4 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(half_in_size + layer_width, layer_width),
            nn.BatchNorm1d(layer_width),
            nn.ReLU(inplace=True),
        )
        self.fc_out = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(layer_width * 4, n_out_classes)
        )


    def forward(self, x):
        x1 = self.fc_spinal_layer1(x[:, 0 : self.half_in_size])
        x2 = self.fc_spinal_layer2(
            torch.cat([x[:, self.half_in_size : 2 * self.half_in_size], x1], dim=1)
        )
        x3 = self.fc_spinal_layer3(torch.cat([x[:, 0 : self.half_in_size], x2], dim=1))
        x4 = self.fc_spinal_layer4(
            torch.cat([x[:, self.half_in_size : 2 * self.half_in_size], x3], dim=1)
        )

        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.fc_out(x)
        return x


def load_model(in_channels: int, n_out_classes: int, model_size:str=None):
    model_ft = models.vgg19_bn(weights=models.VGG19_BN_Weights.DEFAULT)

    pretrained_weights = model_ft.features[0].weight.clone()

    model_ft.features[0] = nn.Conv2d(
        in_channels, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)
    )

    with torch.no_grad():
        if in_channels == 3:
            model_ft.features[0].weight.data = pretrained_weights
        elif in_channels < 3:
            model_ft.features[0].weight.data[:, :in_channels] = pretrained_weights[:, :in_channels]
        else:
            model_ft.features[0].weight.data[:, :3] = pretrained_weights

    num_ftrs = model_ft.classifier[0].in_features
    half_in_size = round(num_ftrs / 2)
    layer_width = 512

    model_ft.classifier = SpinalNet_VGG(num_ftrs, half_in_size, layer_width, n_out_classes)
    return model_ft
