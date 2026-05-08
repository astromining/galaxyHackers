"""Script to train and evaluate models with optional segmentation."""

import argparse
import gc
import os
import sys

from galaxy.utils import util
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ExponentialLR

from galaxy.utils import repoptimizer
from galaxy.config import settings
from galaxy.registry import (
    ALL_MODELS,
    ALL_OPTIMIZERS,
    AVAILABLE_DATASETS,
    DEFAULT_TRAIN_MODELS,
)

#ML-flow import
import mlflow
from datetime import datetime

torch.manual_seed(settings.SEED)


parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from galaxy import data, metrics, segmentation, train

parser = argparse.ArgumentParser(description="Model training")
parser.add_argument(
    "--models",
    nargs="+",
    default=DEFAULT_TRAIN_MODELS,
    help="List of models to train (default: all except YOLO12s and YOLO12l)",
)
parser.add_argument(
    "--epochs", type=int, default=5, help="Number of epochs to train (default: 5)"
)
# parser.add_argument(
#     "--lr",
#     type=float,
#     default=0.0001,
#     help="Learning rate for optimizer (default: 0.0001)",
# )
parser.add_argument(
    "--mm", type=float, default=0.9, help="Momentum for optimizer (default: 0.9)"
)
parser.add_argument(
    "--optimizer",
    choices=[name for name, _ in ALL_OPTIMIZERS],
    default="AdamW",
    help="Optimizer to use (default: Adam)",
)
parser.add_argument(
    "--segment", action="store_true", help="Run segmentation after training"
)
parser.add_argument(
    "--data",
    choices=[dataset for dataset in AVAILABLE_DATASETS],
    default="WISE",
    help="Datasets to use for training (default: WISE)"
)

parser.add_argument(
    "--repoptimizer",
    action="store_true",
    help="Use repoptimizer for building optimizer (default: False)"
)

parser.add_argument(
    "--seed",
    type=int,
    default=settings.SEED,
    help=f"Random seed to use (default: {settings.SEED})"
)

parser.add_argument("--mlflow", action="store_true", help="Enable MLflow tracking")

parser.add_argument("--comet", action="store_true", help="Enable Comet.ml experiment tracking")

args = parser.parse_args()

settings.SEED = args.seed

selected_models = [
    (model_name, model, model_size) for model_name, model, model_size in ALL_MODELS if model_name in args.models
]


num_epochs = args.epochs
lr = 0.0001 #set to 1e-3 to initialize optimizer, later optimal lr is found automatically
momentum = args.mm
optimizer_default_name = args.optimizer
dataset = args.data

if args.repoptimizer:
    optimizer_name = f"RepOptim_{optimizer_default_name}"
else:
    optimizer_name = optimizer_default_name



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
datasets, dataloaders, n_in_channels, dataset = data.create_dataloaders(dataset)

train_loader = dataloaders[util.DataPart.TRAIN]
train_eval_loader = dataloaders[util.DataPart.TRAIN_EVAL]
val_loader = dataloaders[util.DataPart.VALIDATE]
test_loader = dataloaders[util.DataPart.TEST]
#test_sample_loader = dataloaders[util.DataPart.TEST_SAMPLE]

if args.comet:
    from comet_ml import Experiment
    experiment = Experiment(
        api_key=settings.COMET_API_KEY,
       project_name="cluster-search",
        workspace=settings.COMET_WORKSPACE,
        auto_param_logging=False,
    )

    experiment.log_parameters(
        {
            "models": [name for name, _, _ in selected_models],
            "num_epochs": num_epochs,
            "momentum": momentum,
            "optimizer": optimizer_name,
        }
    )

if args.mlflow:
    MLFLOW_TRACKING_DIR = os.path.join(settings.WORKDIR, settings.MLFLOW_TRACKING_DIR)  # все логи будут сохраняться здесь
    mlflow.set_tracking_uri(MLFLOW_TRACKING_DIR)
    
    mlflow.set_experiment("cluster-search")

    run_name = f"{'_'.join([name for name, _, _ in selected_models])}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    mlflow.start_run(run_name=run_name)

    # Логируем параметры
    mlflow.log_params({
        "models": [name for name, _, _ in selected_models],
        "num_epochs": num_epochs,
        "momentum": momentum,
        "optimizer": optimizer_name,
    })

# criterion = nn.CrossEntropyLoss()
# criterion = nn.BCELoss()
criterion = nn.BCEWithLogitsLoss()

results = {}
val_results = {}

# classes = ("Not cluster", "Cluster")

for model_name, model, model_size in selected_models:

    print(f"\n\n\nTraining model {model_name}\n")

    model = model.load_model(in_channels=n_in_channels, n_out_classes=1, model_size=model_size)

    # for param in model.parameters(): #required for yolo
    #     if not param.requires_grad:
    #         param.requires_grad = True


    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")

    optimizer_class = dict(ALL_OPTIMIZERS)[optimizer_default_name]


    if args.repoptimizer:
        optimizer = repoptimizer.build_optimizer(model, optimizer_class, lr, momentum)
        scheduler = None
    else:
        if optimizer_name in ["SGD", "RMSprop"]:
            optimizer = optimizer_class(model.parameters(), lr=lr, momentum=momentum)
        else:
            optimizer = optimizer_class(model.parameters(), lr=lr)
        scheduler = ExponentialLR(optimizer, gamma=0.8)
    
    trainer_kwargs = dict(
        model_name=model_name,
        model=model,
        criterion=criterion,
        optimizer_name=optimizer_name,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        train_dataloader=train_loader,
        train_eval_dataloader=train_eval_loader,
        val_dataloader=val_loader,
    )

    if args.comet:
        trainer_kwargs["comet_experiment"] = experiment
    elif args.mlflow:
        trainer_kwargs["mlflow_experiment"] = mlflow

    trainer = train.Trainer(**trainer_kwargs)

    trainer.find_lr(1e-6, 0.01, 70)

    util.save_optimizer_hyperparameters(optimizer, model_name, optimizer_name, settings.SEED)

    try:
        train_table_data, val_table_data = trainer.train(num_epochs)

    finally:

        predictions, *_ = trainer.test(test_loader)
        metrics.modelPerformance(
            model_name,
            optimizer_name,
            predictions,
            # classes,
            train_table_data,
            val_table_data,
            total_params
        )

        # if test_sample_loader:
        #     test_sample_predictions, *_ = trainer.test(test_sample_loader)
        #     metrics.modelPerformance(
        #         model_name=model_name,
        #         optimizer_name=optimizer_name,
        #         predictions=test_sample_predictions,
        #         classes=classes,
        #     )
        #     test_sample_predictions.to_csv(
        #         os.path.join(
        #             settings.PREDICTIONS_PATH,
        #             f"test_sample_predictions_{model_name}.csv",
        #         ),
        #         index=False,
        #     )


metrics.combine_metrics(selected_models, optimizer_name)
if args.comet:
    experiment.end()

if args.mlflow:
    mlflow.end_run()


del model
torch.cuda.empty_cache()
gc.collect()

if args.segment:
    for model_name, model, _ in selected_models:
        segmentation.create_segmentation_plots(
            model, 
            model_name,
            model_size,
            dataset,
            n_in_channels=n_in_channels, 
            num_epochs=num_epochs,
            optimizer_name=optimizer_name
        )
