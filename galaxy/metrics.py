"""Script for model performance evaluation and metrics visualization."""

import json
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple
import smplotlib # sets plots appearance this way, do not delete

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from galaxy.config import settings
from galaxy.utils.util import objects_naming
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def probabilities_hist(
    predictions: pd.DataFrame, pdf: PdfPages
) -> None:
    """Plots histogram of prediction probabilities.

    Args:
        predictions_clusters (np.ndarray): Probabilities for the cluster class.
        predictions_non_clusters (np.ndarray): Probabilities for the non-cluster class.
        pdf (PdfPages): PDF file to save the plots.
    """
    bins = np.arange(0, 1.01, 0.05)
    plt.figure()

    cluster_probs = predictions[predictions["y_true"] == 1]["y_probs"]
    plt.hist(cluster_probs, bins=bins, color="green", histtype='step', linewidth=2, alpha=0.7, label="clusters")

    negative_preds = predictions[predictions["y_true"] == 0]
    color_cycle = plt.cm.tab10.colors 
    for i, obj_type in enumerate(negative_preds["object_type"].unique()):
        subclass_probs = negative_preds[negative_preds["object_type"] == obj_type]["y_probs"]
        label = objects_naming.get(int(obj_type), str(obj_type))
        plt.hist(
            subclass_probs,
            bins=bins,
            color=color_cycle[i % len(color_cycle)],
            alpha=0.2,
            label=label,
        )

    plt.yscale("log")
    plt.xlabel("Predicted probability of a cluster")
    plt.ylabel("Frequency")
    # plt.title("Prediction probabilities")
    plt.legend(loc="upper right", fontsize="small")
    pdf.savefig()
    plt.close()


def plot_roc_curve(pdf: PdfPages, predictions: pd.DataFrame) -> None:
    """Plots the ROC curve.

    Args:
        pdf (PdfPages): PDF file to save the plots.
        predictions (pd.DataFrame): DataFrame containing true labels and predicted probabilities.
    """
    fpr, tpr, _ = roc_curve(predictions.y_true, predictions.y_probs)
    plt.figure()
    plt.plot(fpr, tpr, linewidth=2, label="")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate, FPR")
    plt.ylabel("True Positive Rate, TPR")
    # plt.title("ROC curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    pdf.savefig()
    plt.close()


def plot_pr_curve(pdf: PdfPages, predictions: pd.DataFrame) -> float:
    """Plots the precision-recall curve.

    Args:
        pdf (PdfPages): PDF file to save the plots.
        predictions (pd.DataFrame): DataFrame containing true labels and predicted probabilities.

    Returns:
        float: Area under the precision-recall curve (PR AUC).
    """
    precisions, recalls, _ = precision_recall_curve(
        predictions.y_true, predictions.y_probs
    )

    pr_auc = auc(recalls, precisions)
    plt.figure()
    plt.plot(recalls, precisions, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    # plt.title("Precision-Recall curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    pdf.savefig()
    plt.close()
    return pr_auc


def plot_confusion_matrices(
    pdf: PdfPages, predictions: pd.DataFrame, classes: List[str]
) -> Tuple[int, int, int, int]:
    """Plots confusion matrices.

    Args:
        pdf (PdfPages): PDF file to save the plots
        predictions (pd.DataFrame): DataFrame containing true and predicted labels
        classes (List[str]): Class labels

    Returns:
        Tuple[int, int, int, int]: TN, FP, FN, TP counts
    """
    cm = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=[0, 1])
    if cm.shape != (2, 2):
        cm_full = np.zeros((2, 2), dtype=int)
        for true_value in [0, 1]:
            for predicted in [0, 1]:
                cm_full[true_value, predicted] = ((predictions["y_true"] == true_value) & (predictions["y_pred"] == predicted)).sum()
        cm = cm_full
    tn, fp, fn, tp = cm.ravel()

    object_types = sorted(predictions["object_type"].unique())
    object_names = [objects_naming.get(int(object_type), str(object_type)) for object_type in object_types]

    simplified_matrix = pd.DataFrame(index=object_names, columns=["Positive", "Negative"])

    for object_type in object_types:
        name = objects_naming.get(int(object_type), str(object_type))
        group = predictions[predictions["object_type"] == object_type]
        positive_count = (group["y_pred"] == 1).sum()
        negative_count = (group["y_pred"] == 0).sum()

        simplified_matrix.at[name, "Positive"] = positive_count
        simplified_matrix.at[name, "Negative"] = negative_count

    simplified_matrix = simplified_matrix.astype(int)

    plt.figure(figsize=(12, 6))
    sns.heatmap(simplified_matrix, annot=True, fmt="d", cmap="inferno")
    # plt.title("Predicted class per object type")
    plt.ylabel("Predicted class")
    plt.xlabel("Object type")
    pdf.savefig()
    plt.close()

    normalized_matrix = simplified_matrix.div(simplified_matrix.sum(axis=1), axis=0).fillna(0)

    plt.figure(figsize=(12, 6))
    sns.heatmap(normalized_matrix, annot=True, fmt=".2f", cmap="inferno")
    # plt.title("Predicted class per object type (normalized)")
    plt.ylabel("Predicted class")
    plt.xlabel("Object type")
    pdf.savefig()
    plt.close()

    return tn, fp, fn, tp


def plot_red_shift(pdf, predictions: pd.DataFrame):

    red_shift_predictions = predictions.loc[predictions.red_shift.notna()]
    red_shift_predictions = red_shift_predictions.sort_values(by="red_shift")

    n_bins = 10
    # Create 10 equal-sized buckets based on red_shift
    red_shift_predictions["bucket"] = pd.qcut(
        red_shift_predictions["red_shift"], n_bins, duplicates="drop"
    )

    # Calculate recall for each bin
    recall_per_bin = red_shift_predictions.groupby("bucket", observed=False).apply(
        lambda x: recall_score(x["y_true"], x["y_pred"])
    )

    # Calculate proportions of red_shift_type within each bin
    proportions = (
        red_shift_predictions.groupby("bucket", observed=False)["red_shift_type"]
        .value_counts(normalize=True)
        .unstack()
        .fillna(0)
    )

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax2 = ax.twinx()

    width = 0.3

    bars = []
    for i in range(proportions.shape[1]):
        bars.append(proportions.iloc[:, i] * recall_per_bin)

    bars[0].plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        ax=ax,
        color="skyblue",
        position=0,
        width=width,
        edgecolor="black",
    )
    for i in range(1, len(bars)):
        bars[i].plot(
            kind="bar",
            stacked=True,
            bottom=bars[i - 1],
            ax=ax,
            color=plt.cm.Paired(i),
            position=0,
            width=width,
            edgecolor="black",
        )

    bars = []
    for i in range(proportions.shape[1]):
        bars.append(proportions.iloc[:, i])

    bars[0].plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        ax=ax2,
        color="skyblue",
        position=1,
        width=width,
        edgecolor="black",
    )
    for i in range(1, len(bars)):
        bars[i].plot(
            kind="bar",
            stacked=True,
            bottom=bars[i - 1],
            ax=ax2,
            color=plt.cm.Paired(i),
            position=1,
            width=width,
            edgecolor="black",
        )

    # plt.title("Recall by Red Shift Bins with Proportional Coloring by Red Shift Type")
    plt.xlabel("Red Shift Bin")
    plt.ylabel("Recall")
    plt.legend(
        proportions.columns,
        title="Red Shift Type",
        bbox_to_anchor=(1.05, 1),
        loc="upper left",
    )
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close()


def plot_loss_by_model(
    train_loss_data: List[Tuple[int, float]], val_loss_data: List[Tuple[int, float]], pdf: PdfPages
) -> None:
    """Plots loss curves for training and validation.

    Args:
        train_table_data (List[Tuple[int, float]]): training loss data by epochs
        val_table_data (List[Tuple[int, float]]): validation loss data by epochs
        pdf (PdfPages): pdf file to save the plots
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    # fig.suptitle("Loss on train and validation")

    train_epochs = [row[0] for row in train_loss_data]
    train_losses = [row[1] for row in train_loss_data]

    val_epochs = [row[0] for row in val_loss_data]
    val_losses = [row[1] for row in val_loss_data]

    ax.plot(train_epochs, train_losses, label="Train loss", marker=".", color="blue")
    ax.plot(val_epochs, val_losses, label="Validation loss", marker=".", color="green")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    pdf.savefig()
    plt.close()


def plot_accuracies_by_model(
    train_acc_data: List[Tuple[int, float]], val_acc_data: List[Tuple[int, float]], pdf: PdfPages
):
    """Plots accuracy curves for training and validation.

    Args:
        train_table_data (List[Tuple[int, float]]): training accuracy data by epochs
        val_table_data (List[Tuple[int, float]]): validation accuracy data by epochs
        pdf (PdfPages): pdf file to save the plots
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    # fig.suptitle("Accuracy on train and validation")

    train_epochs = [row[0] for row in train_acc_data]
    train_accuracies = [row[1] for row in train_acc_data]

    val_epochs = [row[0] for row in val_acc_data]
    val_accuracies = [row[1] for row in val_acc_data]

    ax.plot(train_epochs, train_accuracies, label="Train accuracy", marker=".", color="blue")
    ax.plot(val_epochs, val_accuracies, label="Validation accuracy", marker=".", color="green")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    pdf.savefig()
    plt.close()


def modelPerformance(
    model_name: str,
    optimizer_name: str,
    predictions: pd.DataFrame,
    # classes: List[str],
    train_table_data: Optional[List[Tuple[int, float, float]]] = None,
    val_table_data: Optional[List[Tuple[int, float, float]]] = None,
    total_params: Optional[int] = None,
    f_beta: float = 2.0,
) -> None:
    """
    Plots distributions of probabilities of classes, ROC and Precision-Recall curves, change of loss and accuracy throughout training,
    confusion matrix and its weighted version and saves them in .png files,
    counts accuracy, precision, recall, false positive rate and f1-score and saves them in .txt file

    Args:
        model_name (str): name of the model
        optimizer_name (str): name of the optimizer
        predictions (pd.DataFrame): dataframe with true labels, predicted labels, and probabilities
        classes (List[str]): class labels
        train_table_data (Optional[List[Tuple[int, float, float]]], optional): training data for plotting
                                                                               element 0 in tuple - # of the epoch, 1 - loss, 2 - accuracy
        val_table_data (Optional[List[Tuple[int, float, float]]], optional): validation data for plotting
                                                                             element 0 in tuple - # of the epoch, 1 - loss, 2 - accuracy
        f_beta (float, optional): beta value for F-beta score calculation
    """

    acc = accuracy_score(predictions.y_true, predictions.y_pred)
    precision = precision_score(predictions.y_true, predictions.y_pred, zero_division=0)
    recall = recall_score(predictions.y_true, predictions.y_pred)
    f1_measure = f1_score(predictions.y_true, predictions.y_pred)
    fbeta_measure = fbeta_score(predictions.y_true, predictions.y_pred, beta=f_beta)

    roc_auc = roc_auc_score(predictions.y_true, predictions.y_pred)

    model_path = Path(settings.METRICS_PATH, f"{model_name}_{optimizer_name}_seed_{settings.SEED}")
    os.makedirs(model_path, exist_ok=True)
    pdf = PdfPages(Path(model_path, f"{model_name}_metrics_plots.pdf"))

    #plot loss and accuracy change by model
    train_loss_data = [(row[0], row[1]) for row in train_table_data]
    val_loss_data = [(row[0], row[1]) for row in val_table_data]
    plot_loss_by_model(train_loss_data, val_loss_data, pdf)


    train_acc_data = [(row[0], row[2]) for row in train_table_data]
    val_acc_data = [(row[0], row[2]) for row in val_table_data]
    plot_accuracies_by_model(train_acc_data, val_acc_data, pdf)

    # plot probablities distribution
    probabilities_hist(predictions, pdf)

    # plot roc curve
    plot_roc_curve(pdf, predictions)

    # plot precision recall
    pr_auc = plot_pr_curve(pdf, predictions)

    # confusion matrices
    unique_object_types = predictions["object_type"].unique()
    unique_object_types_int = [int(obj_type) for obj_type in unique_object_types]
    classes = [objects_naming.get(obj_type, "Unknown") for obj_type in unique_object_types_int]

    tn, fp, fn, tp = plot_confusion_matrices(pdf, predictions, classes)
    fpr_measure = fp / (fp + tn)

    # recall by red shift
    plot_red_shift(pdf, predictions)

    pdf.close()

    metrics = {
        "Accuracy": acc,
        "Precision": precision,
        "Recall (TPR)": recall,
        "Fall-out (FPR)": fpr_measure,
        "PR AUC": pr_auc,
        "ROC AUC": roc_auc,
        "F-1 score": f1_measure,
        "Beta": f_beta,
        "F-beta score": fbeta_measure,
        "Total parameters": total_params
    }

    with open(Path(model_path, "metrics.json"), "w") as file:
        json.dump(metrics, file)


def combine_metrics(selected_models: List[Tuple[str, Any]], optimizer_name: str) -> pd.DataFrame:
    """Combines metrics for all selected models into a single CSV file.

    Args:
        selected_models (List[Tuple[str, Any]]): List of selected models.
        optimizer_name (str): Name of the optimizer.

    Returns:
        pd.DataFrame: Combined metrics DataFrame.
    """
    for model_name, _, _ in selected_models:

        all_metrics = {}
        for model_name, _, _ in selected_models:
            combination = f"{model_name}_{optimizer_name}_seed_{settings.SEED}"
            metrics_path = Path(settings.METRICS_PATH, combination, "metrics.json")

            with open(metrics_path) as file:
                all_metrics[combination] = json.load(file)

        metrics_frame = pd.DataFrame(all_metrics).T
        metrics_frame.index.name = "Combination"

        metrics_frame.to_csv(Path(settings.METRICS_PATH, "metrics.csv"))

    return metrics_frame
