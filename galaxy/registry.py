"""Shared model, optimizer, and dataset registries for CLIs."""

import torch.optim as optim
import torch_optimizer

from galaxy.models import (
    alexnet,
    alexnet_vgg,
    baseline,
    cnn_mlp,
    densenet,
    resnet18,
    spinalnet_effnet,
    effnet,
    spinalnet_resnet,
    spinalnet_vgg,
    vgg16,
    vitL16,
    yolo_class,
    swin,
    davit
)


ALL_MODELS = [
    ("Baseline", baseline, None), #the last one - model size and version
    ("ResNet18", resnet18, None),
    ("SpinalNet_EfficientNet_b0", spinalnet_effnet, "b0"),
    ("SpinalNet_EfficientNet_b1", spinalnet_effnet, "b1"),
    ("EfficientNet_b0", effnet, "b0"),
    ("EfficientNet_b1", effnet, "b1"),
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
    ("VGG16", vgg16, None),
    ("AlexNet", alexnet, None),
]

# models_dict = [(model_name, model_loader) for model_name, model_loader, _ in ALL_MODELS]
# MODEL_REGISTRY = dict(models_dict)
MODEL_REGISTRY = {
    model_name: (model_loader, model_size) 
    for model_name, model_loader, model_size in ALL_MODELS
}

DEFAULT_TRAIN_MODELS = [
    "ResNet18",
    "SpinalNet_EfficientNet_b0",
    "SpinalNet_EfficientNet_b1",
    "EfficientNet_b0",
    "EfficientNet_b1",
    "DenseNet",
    "SpinalNet_ResNet",
    "SpinalNet_VGG",
    "ViTL16",
    "VGG16",
    "AlexNet",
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
