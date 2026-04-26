import torch
import torch.nn as nn
import timm
from galaxy.config import settings

torch.manual_seed(settings.SEED)


class DaViTModel(nn.Module):
    def __init__(
        self,
        model_name: str = "davit_small.msft_in1k",
        img_size: int = 224,
        in_channels: int = 3,
        n_out_classes: int = 1,
        pretrained: bool = True,
    ):
        super(DaViTModel, self).__init__()

        self.img_size = img_size

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=n_out_classes,
        )


    def forward(self, x):
        return self.model(x)


def load_model(
    in_channels: int = 3,
    n_out_classes: int = 1,
    model_size: str = "tiny",
    img_size: int = 224,
    pretrained: bool = True
):
    size_map = {
        "tiny":  "davit_tiny.msft_in1k",
        "small": "davit_small.msft_in1k",
    }

    model_name = size_map.get(model_size, model_size)

    return DaViTModel(
        model_name=model_name,
        img_size=img_size,
        in_channels=in_channels,
        n_out_classes=n_out_classes,
        pretrained=pretrained,
    )