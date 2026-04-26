import torch
from galaxy.config import settings
from copy import deepcopy
from pathlib import Path

from galaxy.utils.yolo_util import yaml_model_load, download_yolo_weights
from galaxy.utils.yolo_base_classes import BaseModel, parse_model

from galaxy.config import settings

torch.manual_seed(settings.SEED)

class YOLOv12(BaseModel):
    def __init__(self, cfg="yolo12-cls.yaml", in_channels=3, n_out_classes=1):
        """
        Initialize ClassificationModel with YAML, channels, number of classes, verbose flag.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        self._from_yaml(cfg, in_channels, n_out_classes) 

    def _from_yaml(self, cfg, in_channels, n_out_classes):
        """
        Set Ultralytics YOLO model configurations and define the model architecture.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(Path("..", "models", cfg))  # cfg dict

        # Define model
        ch = self.yaml["channels"] = self.yaml.get("channels", in_channels)  # input channels
        if n_out_classes and n_out_classes != self.yaml["nc"]:
            self.yaml["nc"] = n_out_classes  # override YAML value
        elif not n_out_classes and not self.yaml.get("nc", None):
            raise ValueError("nc not specified. Must specify nc in model.yaml or function arguments.")
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=in_channels)  # model, savelist
        self.stride = torch.Tensor([1])  # no stride constraints
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict



    def forward(self, x):
        return self.model(x)


def load_model(in_channels: int, n_out_classes: int = 1, model_size: str = "n"): 
    download_yolo_weights(model_size)

    model_ft = YOLOv12(cfg="yolo12-cls.yaml", in_channels=in_channels, n_out_classes=n_out_classes)
    pretrained_weigths = torch.load(
        Path(settings.YOLO12_WEIGHTS_PATH, f"yolo12{model_size}.pt"),
        map_location='cuda' if torch.cuda.is_available() else 'cpu',
        weights_only=False
    )
    model_ft.load(pretrained_weigths)
    return model_ft
