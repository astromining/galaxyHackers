import torch
import torch.nn as nn
import timm
from galaxy.config import settings

torch.manual_seed(settings.SEED)


class SwinModel(nn.Module):
    """
    Highly flexible Swin Transformer using timm.
    Supports custom image size, window size, in_chans, num_classes.
    """
    def __init__(
        self,
        model_name: str = "swin_tiny_patch4_window7_224",
        img_size: int = 224,
        window_size: int = 7,
        in_channels: int = 3,
        n_out_classes: int = 1,
        pretrained: bool = True,
    ):
        super(SwinModel, self).__init__()

        self.img_size = img_size
        self.window_size = window_size

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=n_out_classes,
            img_size=img_size,
        )


        if window_size != 7:
            try:
                self.model.set_input_size(
                    img_size=img_size,
                    window_size=window_size
                )
                print(f"[model] Applied custom img_size={img_size}, window_size={window_size}")
            except (AttributeError, TypeError):
                print(f"[model] Could not dynamically set window_size={window_size}. "
                      f"Using model's default. Consider using a model with matching window in name.")

    def forward(self, x):
        return self.model(x)


def load_model(
    in_channels: int = 3,
    n_out_classes: int = 1,
    model_size: str = "tiny",
    img_size: int = 224,
    window_size: int = 7,
    pretrained: bool = True,
):
    """
    Easy loader similar to your YOLO and AlexNet loaders.
    """
    size_map = {
        "tiny":  "swin_tiny_patch4_window7_224",
        "small": "swin_small_patch4_window7_224",
        "base":  "swin_base_patch4_window7_224",
        "large": "swin_large_patch4_window7_224",
        "v2_tiny":  "swinv2_cr_tiny_ns_224",
    }

    model_name = size_map.get(model_size, model_size) # use either name from the dictionary or the full one

    return SwinModel(
        model_name=model_name,
        img_size=img_size,
        window_size=window_size,
        in_channels=in_channels,
        n_out_classes=n_out_classes,
        pretrained=pretrained,
    )