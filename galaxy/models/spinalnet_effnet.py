import timm
import torch
import torch.nn as nn

from galaxy.config import settings

torch.manual_seed(settings.SEED)

class SpinalNet_EfficientNet(nn.Module):
    def __init__(self, half_in_size, layer_width, n_out_classes=1):
        super(SpinalNet_EfficientNet, self).__init__()
        self.half_in_size = half_in_size
        self.fc_spinal_layer1 = nn.Sequential(
            nn.Linear(half_in_size, layer_width), nn.ReLU(inplace=True)
        )
        self.fc_spinal_layer2 = nn.Sequential(
            nn.Linear(half_in_size + layer_width, layer_width), nn.ReLU(inplace=True)
        )
        self.fc_spinal_layer3 = nn.Sequential(
            nn.Linear(half_in_size + layer_width, layer_width), nn.ReLU(inplace=True)
        )
        self.fc_spinal_layer4 = nn.Sequential(
            nn.Linear(half_in_size + layer_width, layer_width), nn.ReLU(inplace=True)
        )
        self.fc_out = nn.Linear(layer_width * 4, n_out_classes)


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


def load_model(in_channels:int, n_out_classes:int, model_size:str="b1"):
    model = timm.create_model(f"efficientnet_{model_size}", pretrained=True)

    old_conv = model.conv_stem
    model.conv_stem = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False
    )


    num_ftrs = model.classifier.in_features
    half_in_size = round(num_ftrs / 2)
    layer_width = 200
    
    model.classifier = SpinalNet_EfficientNet(half_in_size, layer_width, n_out_classes
    )
    return model
