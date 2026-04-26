import torch.optim as optim
import torch
import torch_optimizer 

from galaxy.config import settings

torch.manual_seed(settings.SEED)


def build_optimizer(
        model: torch.nn.Module,
        optimizer_class: optim.Optimizer,
        lr: float,
        momentum: float = 0.9,
        weight_decay: float = 1e-5,
        betas: tuple = (0.9, 0.999) #in yolo default values it's (momentum, 0.999)
        ):
    """
    Build optimizer, set weight decay of normalization to 0 by default.
    """
    skip = {}
    skip_keywords = {}
    if hasattr(model, 'no_weight_decay'):
        skip = model.no_weight_decay()
    if hasattr(model, 'no_weight_decay_keywords'):
        skip_keywords = model.no_weight_decay_keywords()
    parameters = set_weight_decay(model, skip, skip_keywords)
    if optimizer_class in [optim.SGD]: 
        optimizer = optimizer_class(parameters, momentum=momentum, nesterov=True, 
                              lr=lr, weight_decay=weight_decay)

    elif optimizer_class in [optim.NAdam, optim.RAdam, optim.AdamW, torch_optimizer.DiffGrad]:  
        optimizer = optimizer_class(parameters, betas=betas,
                                lr=lr, weight_decay=weight_decay)
    
    elif optimizer_class in [optim.RMSprop]:
            optimizer = optimizer_class(parameters, momentum=momentum, 
                                lr=lr, weight_decay=weight_decay)


    
    elif optimizer_class in [optim.Rprop]:
        optimizer = optimizer_class(parameters, lr=lr)

    return optimizer


def set_weight_decay(model, skip_list=(), skip_keywords=()):
    has_decay = []
    no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if 'identity.weight' in name:
            has_decay.append(param)
        elif len(param.shape) == 1 or name.endswith(".bias") or (name in skip_list) or \
            check_keywords_in_name(name, skip_keywords):
            no_decay.append(param)
        else:
            has_decay.append(param)

    return [{'params': has_decay},
            {'params': no_decay, 'weight_decay': 0.}]


def check_keywords_in_name(name, keywords=()):
    isin = False
    for keyword in keywords:
        if keyword in name:
            isin = True
    return isin