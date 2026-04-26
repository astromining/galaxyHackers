"""Utility functions and enumerations for handling datasets and legacy survey data."""

import sys
import os
from enum import Enum
from typing import Any, Generator, List

from torch.optim import Optimizer

import numpy as np
import pandas as pd
import torch
from astroquery.vizier import Vizier


PICS_SIZE = 224

class DataPart(str, Enum):

    TRAIN = "train"
    VALIDATE = "validate"
    TEST = "test"
    TRAIN_EVAL = "train_eval"
    MC = "mc"
    # BRIGHT_STARS = "bright_stars"
    TEST_SAMPLE = "test_sample"
    OTHERS = "other" #combination of negative class from test (sga + tyc2) and gaia for segmentation

    TO_NORMALIZE = "normalization_sample"
    WISE_TO_NORMALIZE = "normalize_wise"
    ACT_TO_NORMALIZE = "normalize_act"


class DataSource(str, Enum):
    """Enumeration of data sources."""

    MAP_ACT = "map_act"
    DR5 = "dr5"
    MC = "mc"
    SGA = "sga"
    TYC2 = "tyc2"
    GAIA = "gaia"
    UPC_SZ = "upc_sz"  # UPCluster-SZ catalog, обобщённый планк
    SPT_SZ = "spt_sz"
    PSZSPT = "pszspt"
    CCOMPRASS = "comprass"
    SPT2500D = "spt2500d"
    SPTECS = "sptecs"
    SPT100 = "spt100"
    ACT_MCMF = "act_mcmf"

    TEST_SAMPLE = "test_sample"
    RANDOM = "rand"
    RANDOM_BASED = "rand_based"


class DataSurvey(str, Enum):
    WISE = "wise"
    ACT = "act"
    # PLANCK = "planck"

    ARTIFICIAL = "artificial" #for generated objects


class IsCluster(int, Enum):
    """Enumeration for cluster classification."""

    IS_CLUSTER = 1
    NOT_CLUSTER = 0
    ANY_OBJECT = 2 #random_based objects for normalization are not specified - they can be any

class IsObject(int, Enum):
    """Enumeration for cluster classification."""

    UNKNOWN = -2
    IS_POINT = -1 #AGN+DSFG
    IS_CLUSTER = 0
    IS_GALAXY = 1
    IS_STAR = 2
    IS_RANDOM = 3
    ANY_OBJECT = 4 #random_based objects for normalization are not specified - they can be any

objects_naming: dict = {
    IsObject.IS_POINT.value: "AGN+DSFG",
    IsObject.IS_CLUSTER.value: "Cluster",
    IsObject.IS_GALAXY.value: "Galaxy", 
    IsObject.IS_STAR.value: "Star", 
    IsObject.IS_RANDOM.value: "Random field", 
    IsObject.ANY_OBJECT.value: "Any field", 
    IsObject.UNKNOWN.value: "Unknown"
}

class RedShiftType(str, Enum):

    PHOT = "phot"
    SPEC = "spec"


class SampleName(str, Enum):
    """Enumeration for sample names."""

    CLUSTER_SMALL = "cluster_small"
    NEGATIVE_SMALL = "random_small"
    TYC2_SMALL = "tyc2_small"
    OTHER = "other_small"

    # CLUSTER_BIG = "cluster_big"
    # MC_BIG = "mc_big"


class SampleName2(str, Enum):
    """Enumeration for sample names."""

    CLUSTER_SMALL = "0_small"
    NEGATIVE_SMALL = "1_small"
    OTHER_SMALL = "2_small"

    # CLUSTER_BIG = "cluster_big"
    # MC_BIG = "mc_big"

# TODO: можно использовать для определения сколько объектов дудосится, 
# сейчас когда отрисовываются карты сегментации смотрится по факту сколько объектов в csv
sample_sizes: dict = {
    SampleName2.CLUSTER_SMALL: 5,
    SampleName2.NEGATIVE_SMALL: 5,
    SampleName2.OTHER_SMALL: 5,
    # SampleName2.CLUSTER_BIG: 1,
    # SampleName2.MC_BIG: 1,
}


class MapType(str, Enum):
    """Enumeration for map types."""

    SMALL = 0
    BIG = 1


plot_radius = {
    MapType.SMALL: 10,
    MapType.BIG: 15,
}

# Map type, Data part, name of Datapart in text, and target class for each sample
sample_sources = {
    SampleName2.CLUSTER_SMALL: (MapType.SMALL, DataPart.TEST, SampleName.CLUSTER_SMALL, 1),
    SampleName2.NEGATIVE_SMALL: (MapType.SMALL, DataPart.TEST, SampleName.NEGATIVE_SMALL, 0),
    SampleName2.OTHER_SMALL: (MapType.SMALL, DataPart.OTHERS, SampleName.OTHER, 0),  # stars + galaxies
    # SampleName2.CLUSTER_BIG: (MapType.BIG, data.DataPart.TEST, 1),
    # SampleName2.MC_BIG: (MapType.BIG, data.DataPart.MC, 1),
}


required_columns = set(["idx", "ra_deg", "dec_deg", "source", "target", "object_type", "survey"])
optional_columns = set(["M", "red_shift", "red_shift_type"])

def get_stats(df: pd.DataFrame):
    return {
        "is_cluster_1": df[df["target"] == 1].shape[0],
        "random_fields and unspecified objects": df[df["object_type"].isin([IsObject.IS_RANDOM.value, IsObject.ANY_OBJECT.value, IsObject.UNKNOWN.value])].shape[0],
        "point_sources": df[df["object_type"] == IsObject.IS_POINT.value].shape[0],
        "galaxies": df[df["object_type"] == IsObject.IS_GALAXY.value].shape[0],
        "stars": df[df["object_type"] == IsObject.IS_STAR.value].shape[0],
    }

def inherit_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Ensures the DataFrame has required and optional columns.

    Args:
        frame (pd.DataFrame): Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with required and optional columns ensured.
    """
    frame["idx"] = np.arange(len(frame))

    frame_columns = set(frame.columns)

    assert required_columns.issubset(frame_columns), "Some required columns are missed"

    missed_optional = optional_columns.difference(frame_columns)

    if "survey" not in frame.columns:
        frame["survey"] = DataSurvey.ARTIFICIAL.value

    if missed_optional:
        for col in missed_optional:
            frame[col] = pd.NA

    frame = frame.reset_index(drop=True)

    return frame


def read_vizier(catalogue: str) -> pd.DataFrame:
    """Fetches a catalogue from Vizier and converts it to a pandas DataFrame.

    Args:
        catalogue (str): Name or identifier of the catalogue.

    Returns:
        pd.DataFrame: DataFrame containing the catalogue data.
    """
    catalog_list = Vizier.find_catalogs(catalogue)
    Vizier.ROW_LIMIT = -1

    catalogs = Vizier.get_catalogs(catalog_list.keys())
    frame = catalogs[0].to_pandas().reset_index(drop=True)
    return frame


def read_vizier_updated(
    catalogue: str,
    source: DataSource,
    target: IsCluster,
    survey: DataSurvey,
    object_type: IsObject,
    red_shift_type: RedShiftType | None = None,
    rename_dict: dict | None = None,
    row_limit=1000,
) -> pd.DataFrame:
    """Fetches a catalogue from Vizier and converts it to a pandas DataFrame.

    Args:
        catalogue (str): Name or identifier of the catalogue.

    Returns:
        pd.DataFrame: DataFrame containing the catalogue data.
    """

    if rename_dict is None:
        rename_dict = {
            "RAJ2000": "ra_deg",
            "DEJ2000": "dec_deg",
            "z": "red_shift",
            "f_z": "red_shift_type",
        }

    catalog_list = Vizier.find_catalogs(catalogue)
    Vizier.ROW_LIMIT = row_limit

    catalogs = Vizier.get_catalogs(catalog_list.keys())
    frame: pd.DataFrame = catalogs[0].to_pandas().reset_index(drop=True)

    frame = frame.rename(columns=rename_dict)

    if "redshift_unc" in frame.columns:
        frame = frame[frame["redshift_unc"] == 0]

    if "n_z" in frame.columns:
        frame = frame[frame["n_z"].str.contains(r"\+", na=False)]

    if "red_shift" in frame.columns:
        frame = frame.loc[frame["red_shift"].notna()]

        if red_shift_type is not None:
            frame["red_shift_type"] = red_shift_type

        else:

            if "red_shift_type" in frame.columns:

                if frame["red_shift_type"].isna().all():
                    frame = frame.drop(columns=["red_shift_type"])

                frame = frame[
                    frame["red_shift_type"].notna()
                    & (frame["red_shift_type"] != "unct")
                    & (frame["red_shift_type"] != "")
                ]

            else:
                raise ValueError(
                    "Not allowed case: red_shift_type is not defined and not appearing in columns"
                )

    #if "MSZ" in frame.columns:
#TODO

    common_columns = set(frame.columns) & (required_columns | optional_columns)
    frame = frame.loc[:, list(common_columns)]

    frame["source"] = source.value
    frame["target"] = target.value
    frame["survey"] = survey.value
    frame["object_type"] = object_type.value

    frame = inherit_columns(frame)

    return frame


def bar_progress(current: int, total: int, width: int = 80) -> None:
    """Displays a progress bar for downloads.

    Args:
        current (int): Current number of bytes downloaded.
        total (int): Total number of bytes to download.
        width (int, optional): Width of the progress bar. Defaults to 80.
    """
    progress_message = "Downloading: %d%% [%d / %d] bytes" % (
        current / total * 100,
        current,
        total,
    )
    # Don't use print() as it will print in new line every time.
    sys.stdout.write("\r" + progress_message)
    sys.stdout.flush()


def to_hms_format(time_str: str) -> str:
    """Converts a time string to HMS format.

    Args:
        time_str (str): Time string in space-separated format (e.g., "12 34 56").

    Returns:
        str: Time string in HMS format (e.g., "12h34m56s").
    """
    parts = time_str.split()
    return f"{parts[0]}h{parts[1]}m{parts[2]}s"


def to_dms_format(time_str: str) -> str:
    """Converts a time string to DMS format.

    Args:
        time_str (str): Time string in space-separated format (e.g., "12 34 56").

    Returns:
        str: Time string in DMS format (e.g., "12d34m56s").
    """
    parts = time_str.split()
    return f"{parts[0]}d{parts[1]}m{parts[2]}s"


def divide_chunks(
    data_list: List[Any], chunk_size: int
) -> Generator[List[Any], None, None]:
    """Divides a list into chunks of a specified size.

    Args:
        data_list (List[Any]): Input list to divide.
        chunk_size (int): Size of each chunk.

    Yields:
        Generator[List[Any], None, None]: Generator yielding list chunks.
    """
    for i in range(0, len(data_list), chunk_size):
        yield data_list[i : i + chunk_size]


def fits_to_rgb_image(tensor: torch.Tensor) -> torch.Tensor:
    """Converts a 2-channel tensor to an RGB image tensor.

    Args:
        tensor (torch.Tensor): Input tensor of shape (2, H, W).

    Returns:
        torch.Tensor: RGB image tensor of shape (3, H, W).

    Raises:
        ValueError: If the input tensor does not have 2 channels.
    """
    if tensor.shape[0] != 2:
        raise ValueError("Input tensor must have 2 channels.")

    channel1 = tensor[0]
    channel2 = tensor[1]

    channel1_norm = (channel1 - channel1.min()) / (channel1.max() - channel1.min())
    channel2_norm = (channel2 - channel2.min()) / (channel2.max() - channel2.min())

    #map channels directly to RGB
    red = channel1_norm
    green = channel2_norm
    blue = (channel1_norm + channel2_norm) / 2 #average

    rgb_image = torch.stack([red, green, blue], dim=0)

    #ensure values are between 0 and 1
    rgb_image = torch.clamp(rgb_image, 0, 1)

    return rgb_image

# TODO: consifer that when repoptimizer is used, weight_decay may vary for each parameter group, so non-zero value only should be saved
def save_optimizer_hyperparameters(optimizer, model_name, optimizer_name, seed:int):
    param_dict = {}
    for param_group in optimizer.param_groups:
        for k, v in param_group.items():
            if k != "params": 
                param_dict[k] = v
        break  # consider only the first parameter groups

    combination = f"{model_name}_{optimizer_name}_seed_{seed}"
    row_data = {"Combination": combination, **param_dict}

    file_path = os.path.join("./", "storage/", "hyperparameters.csv")

    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df = pd.concat([df, pd.DataFrame([row_data])], ignore_index=True)
    else:
        df = pd.DataFrame([row_data])

    df.to_csv(file_path, index=False)