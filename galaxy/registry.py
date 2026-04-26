"""Shared model, optimizer, and dataset registries for CLIs."""

import torch.optim as optim
import torch_optimizer

from galaxy.models import (
    alexnet_vgg,
    baseline,
    cnn_mlp,
    densenet,
    effnet,
    resnet18,
    spinalnet_resnet,
    spinalnet_vgg,
    vitL16,
    yolo_class,
    swin,
    davit
)


ALL_MODELS = [
    ("Baseline", baseline, None), #the last one - model size and version
    ("ResNet18", resnet18, None),
    ("EfficientNet", effnet, None),
    ("DenseNet", densenet, None),
    ("SpinalNet_ResNet", spinalnet_resnet, None),
    ("SpinalNet_VGG", spinalnet_vgg, None),
    ("ViTL16", vitL16, None),
    ("AlexNet_VGG", alexnet_vgg, None),
    ("CNN_MLP", cnn_mlp, None),
    ("YOLO12n", yolo_class, "n"),
    ("YOLO12s", yolo_class, "s"),
    ("YOLO12m", yolo_class, "m"),
    ("YOLO12l", yolo_class, "l"),
    ("YOLO12x", yolo_class, "x"),
    ("Swin_Tiny", swin, "tiny"),
    ("Swin_Small", swin, "small"),
    ("Swin_Base", swin, "base"),
    ("Swin_Large", swin, "large"),
    ("SwinV2_Tiny", swin, "v2_tiny"),
    ("DavitTiny", davit, "tiny"),
    ("DavitSmall", davit, "small"),
]

models_dict = [(model_name, model_loader) for model_name, model_loader, _ in ALL_MODELS]
MODEL_REGISTRY = dict(models_dict)

DEFAULT_TRAIN_MODELS = [
    "Baseline",
    "ResNet18",
    "EfficientNet",
    "DenseNet",
    "SpinalNet_ResNet",
    "SpinalNet_VGG",
    "ViTL16",
    "AlexNet_VGG",
    "CNN_MLP",
    "YOLO12n",
    "YOLO12m",
    "YOLO12x",
    "Swin_Tiny",
    "Swin_Base",
    "SwinV2_Tiny",
    "DavitTiny",
]

ALL_OPTIMIZERS = [
    ("SGD", optim.SGD),
    ("Rprop", optim.Rprop),
    ("Adam", optim.Adam),
    ("NAdam", optim.NAdam),
    ("RAdam", optim.RAdam),
    ("AdamW", optim.AdamW),
    ("RMSprop", optim.RMSprop),
    ("DiffGrad", torch_optimizer.DiffGrad),
]

OPTIMIZER_NAMES = [name for name, _ in ALL_OPTIMIZERS]

AVAILABLE_DATASETS = [
    "WISE",
    "ACT",
]
