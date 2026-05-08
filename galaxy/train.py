import gc
import os
import sys
from collections import defaultdict
from copy import deepcopy
from typing import Any, Optional, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from scipy.signal import savgol_filter
import torch.optim as optim
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from galaxy.checkpoints import best_model_checkpoint_path
from galaxy.config import settings

from comet_ml import Experiment
import mlflow
from datetime import datetime

torch.manual_seed(settings.SEED)

IS_CLUSTER_THRESHOLD = 0.5
PATIENCE = 50
DELTA = 0.01 # percentage change in loss

class EarlyStopping:
    def __init__(self, patience=PATIENCE, delta=DELTA):
        self.patience = patience
        self.delta = delta
        self.no_improvement_count = 0
        self.stop_training = False


class Trainer:
    """Trainer class for managing model training, validation, and testing."""

    def __init__(
        self,
        model_name: str,
        model: nn.Module,
        optimizer_name: str,
        optimizer: Optimizer,
        train_dataloader: DataLoader,
        train_eval_dataloader: DataLoader,
        val_dataloader: DataLoader,
        comet_experiment: Optional[Experiment] = None,
        mlflow_experiment: Optional[Any] = None,
        criterion: Optional[nn.Module] = None,
        lr_scheduler: Optional[LRScheduler] = None,
        lr_scheduler_type: str = "per_epoch",
        batch_size: int = 128,
    ):
        self.model_name = model_name
        self.model = model
        self.optimizer_name = optimizer_name
        self.optimizer = optimizer
        self.criterion = criterion
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_type = lr_scheduler_type

        self.train_dataloader = train_dataloader
        self.train_eval_dataloader = train_eval_dataloader
        self.val_dataloader = val_dataloader

        self.comet_experiment = comet_experiment
        self.mlflow_experiment = mlflow_experiment
        self.use_comet = comet_experiment is not None
        self.use_mlflow = mlflow_experiment is not None

        self.batch_size = batch_size

        self.train_table_data: list = []
        self.val_table_data: list = []
        self.history = defaultdict(list)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.global_step = 0
        self.no_improvement_count = 0

        self.cache = self.cache_states()

    def check_early_stop(self, val_loss_current, best_loss):
        if val_loss_current < best_loss * (1 - DELTA):
            self.no_improvement_count = 0
            return False

        self.no_improvement_count += 1
        if self.no_improvement_count >= PATIENCE:
            print(f"Stopping early, no improvement has been observed for {PATIENCE} epochs.")
            return True
        return False

    def post_train_batch(self) -> None:
        """Post-processing after each training batch."""
        if self.lr_scheduler and self.lr_scheduler_type == "per_batch":
            self.lr_scheduler.step()

    def post_val_batch(self):
        pass

    def post_train_stage(self):
        pass

    def post_val_stage(self):
        # called after every end of val stage (equals to epoch end)
        if self.lr_scheduler is not None and self.lr_scheduler_type == "per_epoch":
            self.lr_scheduler.step()

    def save_checkpoint(self):
        path = best_model_checkpoint_path(self.model_name, self.optimizer_name)
        torch.save(self.model.state_dict(), path)

    def log_metrics(
        self,
        loss: float,
        acc: float,
        mode: str,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
    ) -> None:
        """Logs metrics to Comet.ml.

        Args:
            loss (float): Loss value.
            acc (float): Accuracy value.
            mode (str): Mode ('train' or 'val').
            step (Optional[int]): Step number. Defaults to None.
            epoch (Optional[int]): Epoch number. Defaults to None.
        """

        loss_name = f"{self.model_name}_{self.optimizer_name}_seed_{settings.SEED}_{mode}_loss"
        acc_name = f"{self.model_name}_{self.optimizer_name}_seed_{settings.SEED}_{mode}_acc"

        metrics = {
            loss_name: loss,
            acc_name: acc,
        }

        if self.use_comet:
            if epoch is not None:
                self.comet_experiment.log_metrics(metrics, epoch=epoch)
            elif step is not None:
                self.comet_experiment.log_metrics(metrics, step=step)
            else:
                raise ValueError("No step or epoch given for Comet logging")

        if self.use_mlflow:
            if epoch is not None:
                self.mlflow_experiment.log_metrics(metrics, step=epoch)
            elif step is not None:
                self.mlflow_experiment.log_metrics(metrics, step=step)
            else:
                raise ValueError("No step or epoch given for MLflow logging")
            

    def evaluate_dataloader(self, dataloader: DataLoader, mode: str = "val") -> tuple[float, float]:
        """Evaluate model on a given dataloader"""
        self.model.eval()
        losses, accs = [], []

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader, start=1):
                *_, loss, acc = self.compute_all(batch)
                losses.append(loss.item())
                accs.append(acc)

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(dataloader)} | "
                    f"Loss: {np.mean(losses):.4f} | "
                    f"Accuracy: {np.mean(accs):.4f}"
                )
                sys.stdout.flush()

        mean_loss = np.mean(losses)
        mean_acc = np.mean(accs)

        print(f"\n[{mode.upper()}] Loss: {mean_loss:.4f} | Accuracy: {mean_acc:.4f}")
        return mean_loss, mean_acc


    def train(self, num_epochs: int) -> Tuple[List[Tuple[int, float, float]], List[Tuple[int, float, float]]]:
        """Trains the model for a specified number of epochs.

        Args:
            num_epochs (int): Number of epochs to train.
        """
        model = self.model
        optimizer = self.optimizer

        best_loss = float("inf")

        #  element 0 in tuple - # of the epoch, 1 - loss, 2 - accuracy
        train_data_list = []
        val_data_list = []

        for epoch in range(num_epochs):
            print(f"\nTraining: Epoch {epoch + 1}/{num_epochs}")

            torch.cuda.empty_cache()
            gc.collect()
            model.train()
            epoch_train_losses, epoch_train_accs = [], []

            for batch_idx, batch in enumerate(self.train_dataloader, start=1):
                *_, loss, acc = self.compute_all(batch)

                optimizer.zero_grad()
                loss.backward()
                if self.model.__class__.__name__ == "AlexNet" and isinstance(self.optimizer, (optim.SGD, optim.RAdam)):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0) #to prevent gradient explosion
                optimizer.step()

                self.post_train_batch()

                self.log_metrics(
                    loss=loss.item(), acc=acc, mode="train", step=self.global_step
                )

                self.train_table_data.append([self.global_step, loss.item(), acc])

                epoch_train_losses.append(loss.item())
                epoch_train_accs.append(acc)

                self.global_step += 1

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(self.train_dataloader)} | "
                    f"Loss: {np.mean(epoch_train_losses):.4f} | "
                    f"Accuracy: {np.mean(epoch_train_accs):.4f}"
                )
                sys.stdout.flush()

            print()

            train_loss = np.mean(epoch_train_losses)
            # train_acc = np.mean(epoch_train_accs)
            print("Evaluating accuracy on training set...")
            _, train_eval_acc = self.evaluate_dataloader(self.train_eval_dataloader, mode="train")

            self.log_metrics(loss=train_loss, acc=train_eval_acc, mode="train", epoch=epoch + 1)

            train_data_list.append((epoch, train_loss, train_eval_acc))

            print(f"Validation: Epoch {epoch + 1}/{num_epochs}")
            val_loss, val_acc = self.evaluate_dataloader(self.val_dataloader, mode="val")

            self.post_val_stage()

            self.log_metrics(loss=val_loss, acc=val_acc, mode="val", epoch=epoch)

            val_data_list.append((epoch, val_loss, val_acc))

            if epoch >= 1 and self.check_early_stop(val_loss_current=val_loss, best_loss=best_loss):
                break

            if val_loss < best_loss:
                self.save_checkpoint()
                best_loss = val_loss
                print(f"New best model saved with val_loss={val_loss:.4f}")

                if self.use_mlflow:
                    try:
                        import mlflow.pytorch
                        mlflow.pytorch.log_model(self.model, f"{self.model_name}_model")
                    except Exception:
                        fallback_path = f"{self.model_name}_fallback_model.pth"
                        torch.save(self.model.state_dict(), fallback_path)
                        self.mlflow_experiment.log_artifact(fallback_path)

        return train_data_list, val_data_list

    def test(
        self, test_dataloader: DataLoader
    ) -> Tuple[pd.DataFrame, List[float], List[float]]:
        """Evaluates the model on a test dataset.

        Args:
            test_dataloader (DataLoader): DataLoader containing the test dataset.

        Returns:
            Tuple[pd.DataFrame, List[float], List[float]]:
                - Predictions DataFrame with columns for true labels, predicted labels, probabilities, and metadata.
                - List of loss values for each batch.
                - List of accuracy values for each batch.
        """
        torch.cuda.empty_cache()
        gc.collect()

        test_losses = []
        test_accs = []

        y_pred, y_probs, y_true, descriptions = (
            [],
            [],
            [],
            [],
        )  # y_true - the real class of object in the dataset

        print("\nTesting...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_dataloader, start=1):
                logits, outputs, labels, loss, acc = self.compute_all(batch)

                test_losses.append(loss.item())
                test_accs.append(acc)

                y_probs.extend(torch.sigmoid(logits).data.cpu().numpy().ravel())
                y_pred.extend(outputs.data.cpu().numpy().ravel())
                y_true.extend(labels.data.cpu().numpy().ravel())

                descriptions.append(pd.DataFrame(batch["description"]))

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(test_dataloader)} | "
                    f"Loss: {np.mean(test_losses):.4f} | "
                    f"Accuracy: {np.mean(test_accs):.4f}"
                )

                sys.stdout.flush()

        predictions = pd.concat(descriptions).reset_index(drop=True)
        predictions["y_pred"] = y_pred
        predictions["y_probs"] = y_probs
        predictions["y_true"] = y_true

        return (
            predictions,
            test_losses,
            test_accs,
        )

    def compute_all(self, batch: dict) -> tuple:
        """Computes logits, loss, and accuracy for a batch.

        Args:
            batch (dict): Input batch containing images and labels.

        Returns:
            tuple: Logits, outputs, labels, loss, and accuracy.
        """
        # удобно сделать функцию, в которой вычисляется лосс по пришедшему батчу
        x = batch["image"].to(self.device)
        y = batch["label"].float().to(self.device).view(-1, 1)
        logits = self.model(x)

        if logits.dim() > 2:
            logits = logits.view(-1, 1)
            
        assert self.criterion is not None

        loss = self.criterion(logits, y)

        assert logits.shape[1] == 1, logits.shape

        probs = torch.sigmoid(logits)
        outputs = (probs > IS_CLUSTER_THRESHOLD).float()

        acc = (outputs == y).float().mean().cpu().numpy()

        return logits, outputs, y, loss, acc

    def cache_states(self) -> dict:
        """Caches the current states of the model and optimizer.

        Returns:
            dict: Dictionary containing model and optimizer states.
        """
        cache_dict = {
            "model_state": deepcopy(self.model.state_dict()),
            "optimizer_state": deepcopy(self.optimizer.state_dict()),
        }

        return cache_dict

    def rollback_states(self) -> None:
        """Rolls back the model and optimizer to the cached states."""
        self.model.load_state_dict(self.cache["model_state"])
        self.optimizer.load_state_dict(self.cache["optimizer_state"])

    def find_lr(
        self,
        min_lr: float = 1e-6,
        max_lr: float = 1e-1,
        num_lrs: int = 20,
        smoothing_window: int = 30,
        smooth_beta: float = 0.8,
    ) -> float:
        """Finds the optimal learning rate using a range test.

        Args:
            min_lr (float, optional): Minimum learning rate. Defaults to 1e-6.
            max_lr (float, optional): Maximum learning rate. Defaults to 1e-1.
            num_lrs (int, optional): Number of learning rates to test. Defaults to 20.
            smoothing_window (int, optional): Window size for smoothing. Defaults to 30.
            smooth_beta (float, optional): Beta value for loss smoothing. Defaults to 0.8.

        Returns:
            float: Optimal learning rate.
        """
        lrs = np.geomspace(start=min_lr, stop=max_lr, num=num_lrs)
        logs = {"lr": [], "loss": [], "avg_loss": []}
        avg_loss = None
        model, optimizer = self.model, self.optimizer

        model.train()
        print("\n\nFinding optimal learning rate...")
        for idx, (lr, batch) in enumerate(zip(lrs, self.train_dataloader)):
            if idx >= num_lrs:
                break  # Stop after num_lrs steps

            # Apply new lr
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

            # Train step
            *_, loss, _ = self.compute_all(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss = loss.cpu().detach().numpy()

            # Calculate smoothed loss
            if avg_loss is None:
                avg_loss = loss
            else:
                avg_loss = smooth_beta * avg_loss + (1 - smooth_beta) * loss

            # Store values into logs
            logs["lr"].append(lr)
            logs["avg_loss"].append(avg_loss)
            logs["loss"].append(loss)

            # Print progress in one line
            sys.stdout.write(
                f"\rStep {idx + 1}/{num_lrs} | LR: {lr:.2E} | Loss: {loss:.4f} | Avg Loss: {avg_loss:.4f}"
            )
            sys.stdout.flush()

        print("\nFinished finding learning rate.")

        # Compute the logarithm of learning rates
        log_lrs = np.log10(logs["lr"])

        smoothed_losses = savgol_filter(
            logs["loss"], window_length=smoothing_window, polyorder=2
        )

        # Compute the derivative of the smoothed loss with respect to log_lr
        loss_derivatives = np.gradient(smoothed_losses, log_lrs)

        # Find the index where the derivative is minimum (most negative)
        optimal_idx = np.argmin(loss_derivatives)
        optimal_lr = logs["lr"][optimal_idx]

        print(f"\nOptimal learning rate: {optimal_lr:.6e}")

        logs.update({key: np.array(val) for key, val in logs.items()})

        plt.figure(figsize=(10, 6))

        plt.plot(logs["lr"], logs["loss"], label="Loss")
        plt.plot(logs["lr"], smoothed_losses, label="Smoothed loss")
        plt.axvline(
            x=optimal_lr,
            color="r",
            linestyle="--",
            label=f"Optimal LR: {optimal_lr:.2E}",
        )
        plt.xscale("log")
        plt.xlabel("Learning Rate")
        plt.ylabel("Loss")
        plt.title("Learning Rate Finder")
        plt.grid(True)

        # Mark the optimal learning rate
        # plt.axvline(x=optimal_lr, color='r', linestyle='--', label=f'Optimal LR: {optimal_lr:.2E}')
        plt.legend()
        plt.show()
        self.rollback_states()

        for param_group in optimizer.param_groups:
            param_group['lr'] = optimal_lr

        return optimal_lr


class Predictor:
    """Predictor class for evaluating models on test data."""

    def __init__(self, model: nn.Module, device):
        """
        Args:
            model (nn.Module): Trained PyTorch model.
            device (str): Device to run predictions on.
        """
        self.model = model
        self.model.eval()

        self.device = device

    def predict(self, dataloader: DataLoader) -> pd.DataFrame:
        """Generates predictions for the given DataLoader.

        Args:
            dataloader (DataLoader): DataLoader containing test data.

        Returns:
            pd.DataFrame: Predictions with true labels and additional metadata.
        """
        y_pred, y_prob, descriptions = [], [], []

        print("\nPredicting...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader, start=1):
                probs, outputs = self.compute_all(batch)

                y_pred.extend(outputs.data.cpu().numpy().ravel())
                y_prob.extend(probs.data.cpu().numpy().ravel())
                descriptions.append(pd.DataFrame(batch["description"]))

                sys.stdout.write(
                    f"\rBatch {batch_idx}/{len(dataloader)} | Predictions collected: {len(y_pred)}"
                )
                sys.stdout.flush()
                torch.cuda.empty_cache()
                gc.collect()

        print("\nPrediction complete.")

        predictions = pd.DataFrame(
            np.array([np.array(y_pred), np.array(y_prob)]).T,
            columns=["y_pred", "y_prob"],
        ).reset_index(drop=True)

        description_frame = pd.concat(descriptions).reset_index(drop=True)

        predictions = pd.concat([predictions, description_frame], axis=1)
        predictions = predictions.set_index("idx")
        predictions.index = predictions.index.astype(int)

        return predictions

    def compute_all(self, batch: dict) -> tuple:
        """Computes logits and outputs for a batch.

        Args:
            batch (dict): Input batch.

        Returns:
            tuple: Logits and outputs.
        """

        x = batch["image"].to(self.device)

        logits = self.model(x)

        probs = torch.sigmoid(logits)
        outputs = (probs > 0.5).float()

        return probs, outputs
