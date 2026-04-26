import torch
from torchvision import transforms
from astropy.io import fits
import numpy as np
import pandas as pd
import h5py
from enum import Enum
from galaxy.config import settings
from galaxy.utils.util import DataSurvey, DataPart
from typing import Tuple

import os
import json


class DataChannel(str, Enum):
    WISE_W1 = "W1"
    WISE_W2 = "W2"


# FUTURE TODO: adapt for multiple surveys
def get_channel_file(file_path, output_folder, channel_idx, fits_idx):
    with fits.open(file_path) as hdul:
        data = hdul[0].data.astype(np.float64)
        channel = torch.tensor(data[channel_idx, :, :], dtype=torch.float32)
        output_folder.create_dataset(
            f"{fits_idx}", data=channel.numpy(), compression="gzip"
        )


# FUTURE TODO: adapt for multiple surveys
def separate_channels(dataset):
    """
    Separates data by frequencies for later calculation of mean and std for normalization of each channel of frequency
    """
    # TODO: add frequencies for ACT data
    if dataset == "WISE":
        dataset_part = DataPart.WISE_TO_NORMALIZE
    elif dataset == "ACT":
        dataset_part = DataPart.ACT_TO_NORMALIZE

    description_path = os.path.join(settings.DATA_PATH, "description", dataset)
    survey_description_path = os.path.join(
        description_path, f"{dataset_part.value}.csv"
    )
    frame = pd.read_csv(survey_description_path)

    list_of_surveys = frame["survey"].unique().tolist()

    channels_path = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value)
    os.makedirs(channels_path, exist_ok=True)

    survey_to_normalize_path = os.path.join(
        channels_path, dataset_part.value
    )

    channels_file = os.path.join(survey_to_normalize_path, "channels.h5")

    with h5py.File(channels_file, "w") as f:
        for survey in list_of_surveys:
            if survey == DataSurvey.WISE:
                frequencies_list = [
                    DataChannel.WISE_W1.value,
                    DataChannel.WISE_W2.value,
                ]
                for i in range(len(frequencies_list)):
                    channel_folder = f.create_group(f"{frequencies_list[i]}")

                    for j in range(len(frame)):
                        file_path = os.path.join(survey_to_normalize_path, f"{j}.fits")
                        get_channel_file(
                            file_path,
                            output_folder=channel_folder,
                            channel_idx=i,
                            fits_idx=j,
                        )


def normalize_asym(
    i_data: np.ndarray,
    p: Tuple[float] = (10**-3, 0.95),
    n_bins: int = 500,
    outlier_thr: float = 10**4,
) -> np.ndarray:
    """Normalize data with asymmetrical distribution.

    (By fitting Gauss curve to left wing of the distribution).

    :param i_data: Data with asymmetrical distribution.
    :type i_data: np.ndarray
    :param p: Probability range for quantile.
    :type p: Tuple[float]
    :param n_bins: Number of bins for histogram.
    :type n_bins: int
    :param outlier_thr: Threshold for finding the outliers.
    :type outlier_thr: float
    :rtype: np.ndarray
    """
    # Narrow down histogram
    q = np.quantile(i_data, p)
    bins = np.arange(*q, (q[1] - q[0]) / n_bins)
    i_cut = i_data[np.where((i_data < q[1]) & (i_data > q[0]))]
    h, _ = np.histogram(i_data, bins)

    # Find the hill
    mean = bins[np.argmax(h)]

    # Left and right wings are asymmetrical, so we mirror the left wing of distribution
    left_wing = i_cut[i_cut < mean]
    left_mirrored = np.concatenate([left_wing, -left_wing + 2 * mean])

    std = np.std(left_mirrored)
    result = (i_data - mean) / std

    # Find deviation from median and scale it
    med = np.median(result)
    dev = np.abs(result - med)
    dev /= np.median(dev)

    # Replace outliers with the closest appropriate value
    idx = (dev > outlier_thr) & (result < med)
    if idx.any():
        mask_val = result[~idx].min()
        result[idx] = mask_val
    idx = (dev > outlier_thr) & (result > med)
    if idx.any():
        mask_val = result[~idx].max()
        result[idx] = mask_val
    return result


def load_existing_normalization_values(dataset):
    file_path = os.path.join(settings.DATA_PATH, "description", dataset, "mean_std_by_channel.json")
    
    if os.path.exists(file_path):
        with open(file_path, "r") as file:
            try:
                return json.load(file)
            except json.JSONDecodeError:
                return {"means": {}, "stds": {}} 
    else:
        return {"means": {}, "stds": {}}  


def store_normalization_values(existing_data, dataset):
    file_path = os.path.join(settings.DATA_PATH, "description", dataset, "mean_std_by_channel.json") 
    
    with open(file_path, "w") as file:
        json.dump(existing_data, file, indent=4)


def normalize(dataset):  # channels that should be used are going to be passed as flags into command line, simply calculate their number
    # 1) to be updated to radom sample from random_sample_based DONE
    # 2) убрать хвосты: normalize_asym DONE
    # 3) STORE VALUES IN A JSON FILE FOR EACH CHANNEL DONE
    """
    TODO: look at data.py
    def ddos() grabs cutouts in the following way: i-th element of table description (which is either table of train, val or test elements)
                                                    is put into folder like train as train/i.fits
    IDEA:
    create RANDOM_BASED = "rand_based" in DataSource, all random based elems belong to this enum (consider def generate_random_sample)
    after function ddos everything is ready in create_dataloaders

    go to descriptions/part folder, search elements with source random_based and send these pictures to normalization
    calculate mean, std and return to create_dataloaders

    """
    existing_data = load_existing_normalization_values(dataset)
    
    means = existing_data.get("means", {})
    stds = existing_data.get("stds", {})

    new_keys_added = False

    separate_channels(dataset)
    if dataset == "WISE":
        channels_file = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value, DataPart.WISE_TO_NORMALIZE, "channels.h5")
    elif dataset == "ACT":
        channels_file = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value, DataPart.ACT_TO_NORMALIZE, "channels.h5")

    with h5py.File(channels_file, "r") as f:
        for channel_name in f.keys():
            if channel_name in means and channel_name in stds:
                continue  

            new_keys_added = True
            mean_value, std_value = 0.0, 0.0
            
            for file_name in f[channel_name].keys():
                file_data = f[channel_name][file_name][:]  
                normalized_data = normalize_asym(file_data)
                mean_value += np.mean(normalized_data)
                std_value += np.std(normalized_data)

            mean_value /= settings.N_FILES_NORMALIZE
            std_value /= settings.N_FILES_NORMALIZE

            means[channel_name] = float(mean_value)
            stds[channel_name] = float(std_value)

    if new_keys_added:
        existing_data["means"] = means
        existing_data["stds"] = stds
        store_normalization_values(existing_data, dataset)

    return list(means.values()), list(stds.values())