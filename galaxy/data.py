"""Script to get dataloaders"""

"""To create dataloaders you need to address only function create_dataloaders()"""

import os
import shutil
from collections import defaultdict
from enum import Enum
from pathlib import Path

import astropy.coordinates as coord
import astropy.units as u
from galaxy.utils import util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import wget
from astropy.io import fits
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import requests
import zipfile
import urllib3

from galaxy import collect_clusters, collect_not_clusters, grabber
from galaxy.config import settings
from galaxy.utils.util import DataSource, DataSurvey, DataPart, IsCluster, IsObject, inherit_columns, get_stats, PICS_SIZE
from galaxy.normalize import normalize

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning) # disable ssl warning because of using verify=False

np.random.seed(settings.SEED)


def shift_and_mirror_pad(
    image: torch.Tensor, shift_x: int, shift_y: int
) -> torch.Tensor:
    """
    Shifts the image by (shift_x, shift_y) and applies mirror-padding.

    Parameters:
    - image (Tensor): Input tensor of shape (C, H, W)
    - shift_x (int): Horizontal shift (positive: right, negative: left)
    - shift_y (int): Vertical shift (positive: down, negative: up)

    Returns:
    - Tensor: Augmented image tensor of shape (C, H, W)
    """
    C, H, W = image.shape

    # Initialize padding
    pad_left = max(shift_x, 0)
    pad_right = max(-shift_x, 0)
    pad_top = max(shift_y, 0)
    pad_bottom = max(-shift_y, 0)

    # Apply mirror padding
    padded_image = F.pad(
        image, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect"
    )

    # Calculate cropping indices
    crop_left = pad_right
    crop_right = crop_left + W
    crop_top = pad_bottom
    crop_bottom = crop_top + H

    # Crop the image to original size
    shifted_image = padded_image[:, crop_top:crop_bottom, crop_left:crop_right]

    return shifted_image


# TODO(попозже): actually should apply shift_and_mirror_pad() to images to save time on ddos
# currently simply shifts coordinates
class ShiftAndMirrorPadTransform:
    """Applies random shifts to coordinates for data augmentation."""

    def __init__(self, max_shift_x: int = 20, max_shift_y: int = 20):
        self.max_shift_x = max_shift_x
        self.max_shift_y = max_shift_y

        self.shift_x = 0
        self.shift_y = 0

    # def __call__(self):
    #     """Generates random shift values within the specified range."""
    #     # Random shift values within the specified range
    #     self.shift_x = torch.randint(
    #         -self.max_shift_x, self.max_shift_x + 1, (1,)
    #     ).item()
    #     self.shift_y = torch.randint(
    #         -self.max_shift_y, self.max_shift_y + 1, (1,)
    #     ).item()

    def apply_shift(self, ra_deg: float, dec_deg: float) -> tuple[float, float]:
        """Applies the generated shift to given coordinates.

        Args:
            ra_deg (float): Right ascension in degrees.
            dec_deg (float): Declination in degrees.

        Returns:
            tuple[float, float]: Shifted coordinates (RA, Dec).
        """
        ra_deg += self.shift_x
        dec_deg += self.shift_y
        return ra_deg, dec_deg

    def __call__(self, image):
        shift_x = torch.randint(-self.max_shift_x, self.max_shift_x + 1, (1,)).item()
        shift_y = torch.randint(-self.max_shift_y, self.max_shift_y + 1, (1,)).item()
        return shift_and_mirror_pad(image, shift_x, shift_y)


class ClusterDataset(Dataset):
    """Custom PyTorch Dataset for cluster data."""

    def __init__(self, images_dir_path: str, description_csv_path: str, transform=None):
        """
        Args:
            images_dir_path (str): Path to the directory containing FITS images.
            description_csv_path (str): Path to the CSV file with metadata.
            transform (callable, optional): Optional transform to apply to the images.
        """
        super().__init__()

        self.images_dir_path = images_dir_path
        self.description_df = pd.read_csv(
            description_csv_path, index_col=0, dtype={"target": int}
        )
        if not os.path.exists(description_csv_path):
            raise FileNotFoundError(
                f"Description file not found: {description_csv_path}"
            )

        self.description_df.index = self.description_df.index.astype(str)

        if "red_shift" in self.description_df.columns:
            self.description_df.loc[:, "red_shift"] = self.description_df[
                "red_shift"
            ].astype(float)

        self.description_df.index.name = "idx"
        self.transform = transform

    def __len__(self) -> int:
        """Returns the total number of samples."""
        return len(self.description_df)

    def __getitem__(self, idx: int) -> dict:
        """Gets a single sample by index.

        Args:
            idx (int): Index of the sample.

        Returns:
            dict: Dictionary containing image, label, and metadata.
        """
        row = self.description_df.iloc[idx]
        img_name = row.name  

        img_path = Path(self.images_dir_path, f"{img_name}.fits")
        img = self._read_img(img_path)

        if self.transform:
            img = self.transform(img)

        description = {
            "idx": str(img_name),
            "red_shift": float(row.get("red_shift", np.nan)),
            "red_shift_type": str(row.get("red_shift_type", "unknown")),
            "object_type": str(row.get("object_type", IsObject.UNKNOWN.value)),
        }

        sample = {
            "image": img,
            "label": int(row["target"]),
            "description": description,
        }

        return sample


    @staticmethod
    def _read_img(fits_path: Path) -> torch.Tensor:
        """Reads a FITS image from the given path.

        Args:
            fits_path (Path): Path to the FITS file.

        Returns:
            torch.Tensor: Tensor representation of the image.
        """
        with fits.open(fits_path) as hdul:
            img = torch.Tensor(hdul[0].data.astype(np.float64))

        return img

    def show_img(self, idx: int):

        img = self.__getitem__(idx)["image"]

        rgb_image = util.fits_to_rgb_image(img)

        rgb_image = rgb_image.squeeze().permute(1, 2, 0)

        plt.imshow(rgb_image)


"""Collecting clusters of galaxies for positive class"""


def download_data() -> None:
    """Downloads required data files."""

    for config in [
        settings.MAP_ACT_CONFIG,
        settings.DR5_CONFIG,
        settings.SGA_CONFIG,
        settings.SPT100_CONFIG,
    ]:
        if not os.path.exists(config.OUTPUT_PATH):
            wget.download(
                url=config.URL, out=str(settings.DATA_PATH), bar=util.bar_progress
            )

            rename_dict = config.RENAME_DICT
            os.rename(rename_dict.SOURCE, rename_dict.TARGET)

            # except Exception:
            #     # Getting 403, what credentials needed?
            #     wget.download(
            #         url=config.FALLBACK_URL,
            #         out=config.OUTPUT_PATH,
            #         bar=bar_progress,
            #     )


#


"""Combining datasets"""


def get_positive_class() -> pd.DataFrame:
    """Combines multiple datasets to create the positive class.

    Returns:
        pd.DataFrame: Combined positive class dataset.
    """
    dr5 = collect_clusters.read_dr5()
    dr6 = collect_clusters.read_dr6()

    upc_sz = util.read_vizier_updated(
        catalogue="J/ApJS/272/7/table2",
        source=DataSource.UPC_SZ,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
    )

    spt_sz = util.read_vizier_updated(
        catalogue="J/ApJS/216/27/table4",
        source=DataSource.SPT_SZ,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
        red_shift_type="spec",
    )

    pszspt = util.read_vizier_updated(
        catalogue="J/A+A/647/A106",
        source=DataSource.PSZSPT,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
        red_shift_type="phot",
    )
    comprass = util.read_vizier_updated(
        catalogue="J/A+A/626/A7/comprass",
        source=DataSource.CCOMPRASS,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
        red_shift_type="phot",
    )
    spt2500d = util.read_vizier_updated(
        catalogue="J/ApJ/878/55/table5",
        source=DataSource.SPT2500D,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
        red_shift_type="spec",
    )
    sptecs_certified = util.read_vizier_updated(
        catalogue="J/ApJS/247/25/table10",
        source=DataSource.SPTECS,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
        red_shift_type="phot",
    )
    sptecs_candidates = util.read_vizier_updated(
        catalogue="J/ApJS/247/25/cand",
        source=DataSource.SPTECS,
        target=IsCluster.IS_CLUSTER,
        survey=DataSurvey.WISE,
        object_type=IsObject.IS_CLUSTER,
        row_limit=-1,
        red_shift_type="phot",
    )
    spt100 = collect_clusters.read_spt100()
    act_mcmf = collect_clusters.read_act_mcmf()

    clusters = pd.concat(
        [
            dr5,
            dr6,
            upc_sz,
            spt_sz,
            pszspt,
            comprass,
            spt2500d,
            sptecs_certified,
            sptecs_candidates,
            spt100,
            act_mcmf,
        ],
        ignore_index=True,
    )

    clusters = clusters[clusters.red_shift > 0].reset_index(drop=True)

    return clusters


def get_cluster_catalog() -> coord.SkyCoord:
    """Creates a SkyCoord catalog of known clusters.

    Returns:
        coord.SkyCoord: Catalog of clusters as a SkyCoord object.
    """
    clusters = datasets_collection.load_clusters()
    # test_sample = collect_clusters.read_test_sample()

    # clusters = pd.concat([clusters, test_sample], ignore_index=True)

    # The catalog of known found galaxies
    catalog = coord.SkyCoord(
        ra=clusters["ra_deg"] * u.degree, dec=clusters["dec_deg"] * u.degree, unit="deg"
    )

    return catalog


def get_negative_class() -> pd.DataFrame:
    """Combines datasets to create the negative class.

    Returns:
        pd.DataFrame: Combined dataset of negative class.
    """
    sga = collect_not_clusters.read_sga()
    gaia = collect_not_clusters.read_tyc2()

    # drop columns "red_shift" and "red_shift_type", as tables with NaN columns cannot be concatenated properly(?)
    columns_to_drop = ["red_shift", "red_shift_type"]
    sga = sga.drop(
        columns=[col for col in columns_to_drop if col in sga.columns], errors="ignore"
    )
    gaia = gaia.drop(
        columns=[col for col in columns_to_drop if col in gaia.columns], errors="ignore"
    )

    negative_class = pd.concat([sga, gaia], axis=0, ignore_index=True)
    negative_class = inherit_columns(negative_class)
    return negative_class


def get_non_cluster_catalog() -> coord.SkyCoord:
    """Creates a SkyCoord catalog of non-cluster objects.

    Returns:
        coord.SkyCoord: Catalog of non-cluster objects as a SkyCoord object.
    """
    non_clusters = datasets_collection.load_non_clusters()

    # The catalog of known found galaxies
    catalog = coord.SkyCoord(
        ra=non_clusters["ra_deg"] * u.degree,
        dec=non_clusters["dec_deg"] * u.degree,
        unit="deg",
    )

    return catalog


def get_stars() -> coord.SkyCoord:
    """Creates a SkyCoord catalog of Gaia catalog objects.

    Returns:
        coord.SkyCoord: Catalog of stars as a SkyCoord object.
    """
    stars = datasets_collection.load_stars()

    catalog = coord.SkyCoord(
        ra=stars["ra_deg"] * u.degree,
        dec=stars["dec_deg"] * u.degree,
        unit="deg",
    )

    return catalog



def drop_sky_duplicates(df: pd.DataFrame, threshold_arcmin: float = 5.0) -> pd.DataFrame:
    """Remove duplicate sky objects from a DataFrame.

    Keeps the first occurrence and drops later rows within `threshold_arcmin`.
    Expects columns `ra_deg` and `dec_deg` to exist.
    """
    coords = coord.SkyCoord(ra=df["ra_deg"].to_numpy() * u.degree, dec=df["dec_deg"].to_numpy() * u.degree)

    idx1, idx2, _, _ = coords.search_around_sky(coords, seplimit=threshold_arcmin * u.arcmin)

    mask = idx1 < idx2
    idx1 = idx1[mask]
    idx2 = idx2[mask]

    to_drop = set(int(i) for i in idx2)
    if not to_drop:
        return df

    keep_mask = [i not in to_drop for i in range(len(df))]
    cleaned = df.iloc[keep_mask].reset_index(drop=True)
    return cleaned


class DatasetsInfo:
    """Class to manage and cache datasets for training and evaluation."""

    def __init__(self):
        self._clusters = None
        self._expanded_clusters = None
        self._stars = None
        self._non_clusters = None
        self._test_sample = None

    def load_clusters(self) -> pd.DataFrame:
        """Loads the positive class dataset.

        Returns:
            pd.DataFrame: Positive class dataset.
        """
        if self._clusters is None:
            self._clusters = get_positive_class()

        self._clusters = drop_sky_duplicates(self._clusters, threshold_arcmin=5.0)
        return self._clusters

    # def load_expanded_clusters(self) -> pd.DataFrame:
    #     """Loads the expanded positive class dataset.

    #     Returns:
    #         pd.DataFrame: Expanded positive class dataset.
    #     """
    #     if self._expanded_clusters is None:
    #         self._expanded_clusters = expanded_positive_class()
    #     return self._expanded_clusters

    def load_test_sample(self) -> pd.DataFrame:
        """Loads the test sample dataset.

        Returns:
            pd.DataFrame: Test sample dataset.
        """
        if self._test_sample is None:
            self._test_sample = collect_clusters.read_test_sample()

        self._test_sample = drop_sky_duplicates(self._test_sample, threshold_arcmin=5.0)
        return self._test_sample


    # done separately for segmentation ?? TODO: check if should be not in class anymore
    def load_stars(self) -> pd.DataFrame:
        """Loads the stars dataset for use in segmentation.

        Returns:
            pd.DataFrame: Bright stars dataset.
        """
        if self._stars is None:
            self._stars = collect_not_clusters.read_gaia()
        
        columns_to_drop = ["red_shift", "red_shift_type"]

        self._stars = self._stars.drop(
            columns=[
                col for col in columns_to_drop if col in self._stars.columns
            ],
            errors="ignore",
        )
    
        self._stars = drop_sky_duplicates(self._stars, threshold_arcmin=5.0)

        self._stars = inherit_columns(self._stars)

        return self._stars


    def load_non_clusters(self) -> pd.DataFrame:
        """Loads the negative class dataset. 
        Currently uses SGA and TYC2 catalogues.

        Returns:
            pd.DataFrame: Negative class dataset.
        """
        if self._non_clusters is None:
            self._non_clusters = get_negative_class()

        # drop columns "red_shift" and "red_shift_type", as tables with NaN columns cannot be concatenated properly(?)
        columns_to_drop = ["red_shift", "red_shift_type"]

        self._non_clusters = self._non_clusters.drop(
            columns=[
                col for col in columns_to_drop if col in self._non_clusters.columns
            ],
            errors="ignore",
        )


        self._non_clusters = drop_sky_duplicates(self._non_clusters, threshold_arcmin=5.0)

        self._non_clusters = inherit_columns(self._non_clusters)

        return self._non_clusters


datasets_collection = DatasetsInfo()

"""Generate object that are not present in any of currently included datasets"""


def filter_candidates(candidates: coord.SkyCoord, max_len: int) -> coord.SkyCoord: #TODO: сюда переписываем check_coord из тетрадки по генерации для акта
    """Filters candidate objects based on angular distance and galactic latitude.

    Args:
        candidates (coord.SkyCoord): SkyCoord object containing candidate objects.
        max_len (int): Maximum number of filtered candidates to return.

    Returns:
        coord.SkyCoord: Filtered SkyCoord object.
    """
    clusters_catalog = get_cluster_catalog()
    non_clusters_catalog = get_non_cluster_catalog()
    stars_catalog = get_stars()

    catalog = coord.SkyCoord(
        ra=np.concatenate([clusters_catalog.ra.deg, non_clusters_catalog.ra.deg, stars_catalog.ra.deg])
        * u.degree,
        dec=np.concatenate([clusters_catalog.dec.deg, non_clusters_catalog.dec.deg, stars_catalog.dec.deg])
        * u.degree,
        unit="deg",
    )

    idx, d2d, _ = candidates.match_to_catalog_sky(catalog)

    MIN_ANGLE, MAX_ANGLE = 10, 20

    candidates_filter = (d2d.arcmin > MIN_ANGLE) & (
        candidates.galactic.b.degree > MAX_ANGLE
    )

    filtered_candidates = candidates[candidates_filter][:max_len]

    return filtered_candidates


# TODO: ДОРАБОТАТЬ generate_random_sample
def generate_random(n_sim: int = 10000, max_len=2000) -> pd.DataFrame:
    """Generates random sky coordinates for candidates.

    Args:
        len (int, optional): Number of candidates to generate. Defaults to 7500.

    Returns:
        coord.SkyCoord: SkyCoord object containing generated candidates.
    """
    np.random.seed(settings.SEED)

    min_ra_dec = (0, -90)
    max_ra_dec = (360, 90)
    sample = np.random.uniform(min_ra_dec, max_ra_dec, size=(n_sim, 2))

    frame = pd.DataFrame(sample, columns=("ra_deg", "dec_deg"))

    # Just points from our sky map
    candidates = coord.SkyCoord(
        ra=frame["ra_deg"] * u.degree, dec=frame["dec_deg"] * u.degree, unit="deg"
    )
    filtered_candidates = filter_candidates(candidates, max_len=max_len)

    frame = pd.DataFrame(
        {
            "ra_deg": filtered_candidates.ra.deg,
            "dec_deg": filtered_candidates.dec.deg,
            "source": DataSource.RANDOM.value,
            "target": IsCluster.NOT_CLUSTER.value,
            "survey": DataSurvey.WISE.value,
            "object_type": IsObject.IS_RANDOM.value
        }
    )
    return inherit_columns(frame)


def generate_random_based(dataset, required_num: int = 100) -> dict[DataPart, pd.DataFrame]:
    """Generates random candidates based on existing datasets. 
    Basically required for normalizing data based on random fields.

    Args:
        required_num (int, optional): Number of candidates to generate. Defaults to 100.

    Returns:
        coord.SkyCoord: SkyCoord object containing generated candidates.

    #     ТЕХНИЧЕСКИЕ ШОКОЛАДКИ???
    # /usr/local/lib/python3.10/dist-packages/astropy/coordinates/angles/core.py in _validate_angles(self, angles)
    #     647                     f"<= 90 deg, got {angles.to(u.degree)}"
    #     648                 )
    # --> 649             raise ValueError(
    #     650                 "Latitude angle(s) must be within -90 deg <= angle "
    #     651                 f"<= 90 deg, got {angles.min().to(u.degree)} <= "

    ValueError: Latitude angle(s) must be within -90 deg <= angle <= 90 deg, got -100.8107 deg <= angle <= 106.2399 deg
    """
    clusters = datasets_collection.load_clusters()
    non_clusters = datasets_collection.load_non_clusters()
    stars_catalog = datasets_collection.load_stars()
    frame = pd.concat(
        [
            clusters,
            non_clusters,
            stars_catalog
        ],
        ignore_index=True,
    )

    ras = frame["ra_deg"].tolist()
    decs = frame["dec_deg"].tolist()

    # Shuffling candidates, imitating samples 
    np.random.seed(settings.SEED)
    np.random.shuffle(ras)
    np.random.shuffle(decs)

    frame = pd.DataFrame({"ra_deg": ras, "dec_deg": decs})

    valid_idx = (
        (0 <= frame["ra_deg"])
        & (frame["ra_deg"] <= 360)
        & (-90 <= frame["dec_deg"])
        & (frame["dec_deg"] <= 90)
    )

    frame = frame[valid_idx].reset_index(drop=True)

    # Just points from our sky map
    candidates = coord.SkyCoord(
        ra=frame["ra_deg"] * u.degree, dec=frame["dec_deg"] * u.degree, unit="deg"
    )
    filtered_candidates = filter_candidates(candidates, max_len=required_num)

    frame = pd.DataFrame(
        {
            "ra_deg": filtered_candidates.ra.deg,
            "dec_deg": filtered_candidates.dec.deg,
            "source": DataSource.RANDOM_BASED.value,
            "target": IsCluster.ANY_OBJECT.value,
            "survey": DataSurvey.WISE.value,
            "object_type": IsObject.ANY_OBJECT.value
        }
    )

    if dataset == "WISE":
        dataset_part = DataPart.WISE_TO_NORMALIZE
    elif dataset == "ACT":
        dataset_part = DataPart.ACT_TO_NORMALIZE
    
    path_to_csv = Path(settings.DESCRIPTION_PATH, dataset, f"{dataset_part.value}.csv")

    frame = inherit_columns(frame)
    frame.to_csv(path_to_csv)

    pairs = [(dataset_part, frame)]

    return dict(pairs)


# def generate_random_sample() -> pd.DataFrame:
#     """Combines random candidates from `generate_random_candidates` and `generate_random_based`.

#     Ensures the required number of candidates is generated by combining both methods.

#     Returns:
#         pd.DataFrame: DataFrame containing generated random candidates.
#     """
#     filtered_candidates = generate_random()
#     filtered_candidates_based = generate_random_based(settings.N_FILES_NORMALIZE)

#     #TODO:pay attention when updating to 4 classes
#     frame = pd.concat([
#         filtered_candidates,
#         filtered_candidates_based
#     ])

#     # names = [
#     #     f"Rand {l:.3f}{b:+.3f}"
#     #     for l, b in zip(
#     #         all_filtered_candidates.galactic.l.degree, all_filtered_candidates.galactic.b.degree
#     #     )
#     # ]

#     # frame = pd.DataFrame(
#     #     {
#     #         # "name": names,
#     #         "ra_deg": all_filtered_candidates.ra.deg,
#     #         "dec_deg": all_filtered_candidates.dec.deg,
#     #         "source": DataSource.RANDOM.value,
#     #         "target": IsCluster.NOT_CLUSTER.value,
#     #     }
#     # )

#     return inherit_columns(frame)


"""Split samples into train, validation and tests and get pictures from legacy survey"""


# MadCows пока что при обучении моделей не использовать, не забыть вывести вероятности для test_sample при тесте
def train_val_test_split() -> dict[DataPart, pd.DataFrame]:
    """Splits the dataset into training, validation, and test sets.

    Returns:
        dict[DataPart, pd.DataFrame]: Dictionary mapping data parts to DataFrames.
    """
    clusters = datasets_collection.load_clusters()
    non_clusters = datasets_collection.load_non_clusters()
    random = generate_random()
    # random = generate_random_sample()

    frame = pd.concat([clusters, non_clusters, random], ignore_index=True)

    frame = frame.sample(frac=1).reset_index(drop=True)

    for part in list(DataPart):
        if part not in [DataPart.WISE_TO_NORMALIZE, DataPart.ACT_TO_NORMALIZE]:
            path = os.path.join(settings.DATA_PATH, part.value)
        else:
            path = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value, part.value)
        os.makedirs(path, exist_ok=True)

    train, validate, test = np.split(
        frame, [int(0.6 * len(frame)), int(0.8 * len(frame))]
    )

    validate = validate.reset_index(drop=True)
    validate.index.name = "idx"

    test = test.reset_index(drop=True)
    test.index.name = "idx"

    # train_counts = {
    #     "is_cluster_1": train[train["target"] == 1].shape[0],
    #     "source_rand": train[train["source"].isin(["rand", "rand_based"])].shape[0],
    #     "source_sga": train[train["source"] == "sga"].shape[0],
    #     "is_cluster_0_stars": train[
    #         (train["target"] == 0) & 
    #         ~train["source"].isin(["sga", 
    #                                "rand", 
    #                                "rand_based"])
    #     ].shape[0],
    # }

    # test_counts = {
    #     "is_cluster_1": test[test["target"] == 1].shape[0],
    #     "source_rand": test[test["source"].isin(["rand", "rand_based"])].shape[0],
    #     "source_sga": test[test["source"] == "sga"].shape[0],
    #     "is_cluster_0_stars": test[
    #         (test["target"] == 0) & 
    #         ~test["source"].isin(["sga", 
    #                                "rand", 
    #                                "rand_based"])
    #     ].shape[0],
    # }

    # print("Train Counts:", train_counts)
    # print("Test Counts:", test_counts)

    # test_sample = datasets_collection.load_test_sample()
    stars = datasets_collection.load_stars()
    other_objects = pd.concat([
        test[test["target"] == 0],
        stars
        ], 
        ignore_index=True)

    pairs = [
        (DataPart.TRAIN, train),
        (DataPart.VALIDATE, validate),
        (DataPart.TEST, test),
        # # (DataPart.TEST_SAMPLE, test_sample),
        (DataPart.OTHERS, other_objects),
    ]

    return dict(pairs)


def ddos(dataset, already_ddosed=False, parts=None) -> None:
    """Generates cutouts for all data splits and saves them."""

    description_path = os.path.join(settings.DATA_PATH, "description")
    os.makedirs(description_path, exist_ok=True)

    g = grabber.Grabber()

    if not already_ddosed:
        download_data()
        
        pairs = train_val_test_split()
        pairs_to_normalize = generate_random_based(dataset)

        pairs.update(pairs_to_normalize)

        for part, description in pairs.items():

            print(f"Grabbing part {part.value}")

            description_file_path = os.path.join(description_path, dataset, f"{part.value}.csv")

            description.to_csv(description_file_path, index=True)

            if part not in [DataPart.WISE_TO_NORMALIZE, DataPart.ACT_TO_NORMALIZE]:
                path = os.path.join(settings.DATA_PATH, part.value)
            else:
                normalization_sample_path = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value)
                path = os.path.join(normalization_sample_path, part.value)

            print("Started grabbing")
            g.grab_cutouts(targets=description, output_dir=path)

        return list(pairs.keys())
    
    for part in parts:
        print(f"Grabbing part {part.value}")
        description_file_path = os.path.join(description_path, dataset, f"{part.value}.csv")
        description = pd.read_csv(description_file_path)

        if part not in [DataPart.WISE_TO_NORMALIZE, DataPart.ACT_TO_NORMALIZE]:
            path = os.path.join(settings.DATA_PATH, part.value)
        else:
            normalization_sample_path = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value)
            path = os.path.join(normalization_sample_path, part.value)

        print("Started grabbing")
        g.grab_cutouts(targets=description, output_dir=path)

    return parts


def download_sample(dataset):
    """
    Downloads dataset requested by the user. 
    If the script fails to download it by link, WISE data will be ddosed (requires VPN)
    """
    try:
        if dataset == "WISE":
            config_parts = settings.WISE_DATA
        elif dataset == "ACT":
            config_parts = settings.ACT_DATA

        for config in config_parts:
            data_missing = False
            for part in config.DATAPARTS:
                if part not in [DataPart.WISE_TO_NORMALIZE, DataPart.ACT_TO_NORMALIZE]:
                    path = os.path.join(settings.DATA_PATH, dataset, part.value)
                else:
                    path = os.path.join(settings.DATA_PATH, DataPart.TO_NORMALIZE.value, part.value)

                if not os.path.exists(path):
                    data_missing = True
            
            if data_missing:
                print(f"Downloading ready {config.NAME} data...")
                response = requests.get(config.URL, stream=True, verify=False)
                response.raise_for_status()  # Raises an HTTPError if the response was an error

                total_length = int(response.headers.get('content-length', 0))
                downloaded = 0
                chunk_size = 8192

                with open(config.ZIP_PATH, "wb") as f:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            util.bar_progress(downloaded, total_length)

                print("\nDownload complete.")

                print(f"\nExtracting ready {config.NAME} data...")
                with zipfile.ZipFile(config.ZIP_PATH, 'r') as zip_ref:
                    zip_ref.extractall(path=config.OUTPUT_PATH)
                print("\nExtraction complete.")

                os.remove(config.ZIP_PATH)
                print(f"\nZip file with {config.NAME} data removed.")

                if dataset == "ACT":
                    data_dir_path = Path(config.OUTPUT_PATH, config.RENAME)

                    if os.path.exists(data_dir_path):
                        shutil.rmtree(data_dir_path)

                    os.rename(
                        Path(config.OUTPUT_PATH, config.STORED_NAME), 
                        data_dir_path
                        )

            # parts = ddos(dataset, already_ddosed=True,
            #              parts=config.DATAPARTS) #even if data is downloaded, it checks that all fits exist and are good

    except requests.exceptions.RequestException as e:
        print(f"Error during download: {e}")
        dataset = "WISE"
        config_parts = settings.WISE_DATA
        parts = ddos(dataset) 
    except zipfile.BadZipFile:
        print("Error: The downloaded file is not a valid ZIP file.")
        dataset = "WISE"
        config_parts = settings.WISE_DATA
        parts = ddos(dataset) 
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        dataset = "WISE"
        config_parts = settings.WISE_DATA
        parts = ddos(dataset) 

    parts = [part for config_part in config_parts for part in config_part.DATAPARTS]

    return parts, dataset


def create_dataloaders(dataset) -> tuple[dict[DataPart, Dataset], dict[DataPart, DataLoader]]:
    """Creates datasets and dataloaders for each data part.

    Returns:
        tuple[dict[DataPart, Dataset], dict[DataPart, DataLoader]]:
            Dictionary of datasets and corresponding dataloaders.
    """

    # download_data()
    parts, dataset_name = download_sample(dataset)

    torchvision_mean, torchvision_std = normalize(dataset_name)
    n_in_channels = len(torchvision_mean)

    print("Means list:", torchvision_mean)
    print("Stds list:", torchvision_std)


    eval_transforms = [
        transforms.Resize((PICS_SIZE, PICS_SIZE)),
        transforms.Normalize(mean=torchvision_mean, std=torchvision_std),
    ]

    train_transforms = [
        *eval_transforms,
        # ShiftAndMirrorPadTransform(),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
    ]

    data_transforms = defaultdict(lambda: transforms.Compose(eval_transforms))

    data_transforms[DataPart.TRAIN] = transforms.Compose(train_transforms)

    custom_datasets: dict[DataPart, Dataset] = {}
    dataloaders: dict[DataPart, DataLoader] = {}

    for part in parts:
        if part in {
            DataPart.MC,
            DataPart.TEST_SAMPLE,
            DataPart.WISE_TO_NORMALIZE,
            DataPart.ACT_TO_NORMALIZE,
        }:
            continue

        img_path = os.path.join(settings.DATA_PATH, dataset_name, part.value)
        csv_path = os.path.join(settings.DESCRIPTION_PATH, dataset_name, f"{part.value}.csv")

        if part in {DataPart.TRAIN, DataPart.VALIDATE, DataPart.TEST}:
            try:
                temp_df = pd.read_csv(csv_path)
                counts = get_stats(temp_df)
                print(f"{part.value.capitalize()} Counts:", counts)
            except Exception as e:
                print(f"Could not calculate stats for {part.value}: {e}")

        cluster_dataset = ClusterDataset(
            img_path,
            csv_path,
            transform=data_transforms[part],
        )

        custom_datasets[part] = cluster_dataset
        dataloaders[part] = DataLoader(
            cluster_dataset,
            batch_size=settings.BATCH_SIZE,
            shuffle=(part == DataPart.TRAIN),
        )

    if DataPart.TRAIN in custom_datasets:
        train_eval_dataset = ClusterDataset(
            os.path.join(settings.DATA_PATH, dataset_name, DataPart.TRAIN.value),
            os.path.join(settings.DESCRIPTION_PATH, dataset_name, f"{DataPart.TRAIN.value}.csv"),
            transform=transforms.Compose(eval_transforms),
        )

        custom_datasets[DataPart.TRAIN_EVAL] = train_eval_dataset
        dataloaders[DataPart.TRAIN_EVAL] = DataLoader(
            train_eval_dataset,
            batch_size=settings.BATCH_SIZE,
            shuffle=False,
        )

    return custom_datasets, dataloaders, n_in_channels, dataset_name
