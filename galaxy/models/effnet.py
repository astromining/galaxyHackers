import timm
import torch.nn as nn

def load_model(in_channels:int, n_out_classes:int, model_size:str="b1"):
    model = timm.create_model(f"efficientnet_{model_size}", pretrained=True)
    
    num_features = model.classifier.in_features
    
    model.classifier = nn.Linear(num_features, n_out_classes)
    return model