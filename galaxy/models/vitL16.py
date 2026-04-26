import timm
import torch
import torch.nn as nn

from galaxy.config import settings

torch.manual_seed(settings.SEED)

class Sigm(nn.Module):
    def __init__(self, n_out_classes=1):
        super(Sigm, self).__init__()
        self.fc_out = nn.Sequential(
            nn.Dropout(p=0.5), 
            nn.Linear(768, n_out_classes)
        )

    def forward(self, x):
        x = self.fc_out(x)
        return x


def load_model(in_channels: int, n_out_classes: int, model_size:str=None):
    model_ft = timm.create_model("vit_base_patch16_224", pretrained=True)

    model_ft.head = Sigm(n_out_classes=n_out_classes)

    model_ft.patch_embed.proj = nn.Conv2d(in_channels, 768, kernel_size=(16, 16), stride=(16, 16))
    return model_ft
