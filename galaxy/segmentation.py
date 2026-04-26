"""Segmentation utilities for local samples and ACT full-sky inference."""

from __future__ import annotations

import gc
import logging
import math
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Generator

import astropy.coordinates as coord
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
import urllib3
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from galaxy.checkpoints import best_model_checkpoint_path
from galaxy import grabber
from galaxy.config import settings
from galaxy.normalize import load_existing_normalization_values, normalize
from galaxy.train import Predictor
from galaxy.utils import util


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


ACT_FULL_SKY_MAP_FILENAMES = {
    "f090": "act-planck_dr4dr6_coadd_AA_daynight_f090_map.fits",
    "f150": "act-planck_dr4dr6_coadd_AA_daynight_f150_map.fits",
    "f220": "act-planck_dr6.02_coadd_AA_daynight_f220_map.fits",
}
ACT_FULL_SKY_BAND_ORDER = ("f090", "f150", "f220")

FULL_SKY_TILE_SIZE = 512
FULL_SKY_STRIPE_HEIGHT = 32
FULL_SKY_CUTOUT_SIZE = 32
FULL_SKY_HALF_CUTOUT = FULL_SKY_CUTOUT_SIZE // 2
FULL_SKY_X_SHIFT = 1
FULL_SKY_PREVIEW_MAX_WIDTH = 2048
FULL_SKY_PREVIEW_MAX_HEIGHT = 1024
FULL_SKY_DEFAULT_YOLO_BATCH = 4096


def cleanup_memory(*variables) -> None:
    """Cleans up tensors and triggers Python/CUDA garbage collection."""
    for variable in variables:
        del variable
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _normalization_lists(dataset: str) -> tuple[list[float], list[float]]:
    """Loads normalization values from cache, falling back to computation if needed."""
    stats = load_existing_normalization_values(dataset)
    means_dict = stats.get("means", {})
    stds_dict = stats.get("stds", {})

    if dataset == "ACT" and all(
        band in means_dict and band in stds_dict for band in ACT_FULL_SKY_BAND_ORDER
    ):
        means = [float(means_dict[band]) for band in ACT_FULL_SKY_BAND_ORDER]
        stds = [float(stds_dict[band]) for band in ACT_FULL_SKY_BAND_ORDER]
        return means, stds

    means, stds = normalize(dataset)
    return [float(v) for v in means], [float(v) for v in stds]


class InferenceTransform:
    """Resize and normalize a tensor batch for inference."""

    def __init__(self, dataset: str):
        means, stds = _normalization_lists(dataset)
        self.mean = torch.tensor(means, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(stds, dtype=torch.float32).view(1, -1, 1, 1)

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        batch = TF.resize(batch, [util.PICS_SIZE, util.PICS_SIZE], antialias=True)
        mean = self.mean.to(device=batch.device, dtype=batch.dtype)
        std = self.std.to(device=batch.device, dtype=batch.dtype)
        return (batch - mean) / std


def create_inference_transform(dataset: str) -> InferenceTransform:
    """Builds the shared inference transform used by segmentation code."""
    return InferenceTransform(dataset)


def build_model(model_module, model_name: str, n_in_channels: int) -> torch.nn.Module:
    """Instantiates a model architecture for a named training configuration."""
    if "YOLO12" in model_name:
        return model_module.load_model(
            in_channels=n_in_channels,
            n_out_classes=1,
            model_size=model_name[-1],
        )
    return model_module.load_model(in_channels=n_in_channels, n_out_classes=1)


def load_model(
    model_module,
    model_name: str,
    n_in_channels: int,
    optimizer_name: str,
    checkpoint_path: Path | None = None,
):
    """Loads a trained model together with its checkpoint path."""
    model = build_model(model_module, model_name, n_in_channels)

    if checkpoint_path is None:
        checkpoint_path = best_model_checkpoint_path(model_name, optimizer_name)
    else:
        checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Trained weights were not found: {checkpoint_path}")

    state_dict = torch.load(
        checkpoint_path,
        map_location="cuda" if torch.cuda.is_available() else "cpu",
        weights_only=False,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint_path


class SegmentationFolderDataset(Dataset):
    """Simple FITS folder dataset used by local segmentation plots."""

    def __init__(self, folder_path: Path, transform=None):
        self.folder_path = Path(folder_path)
        self.transform = transform
        self.files = sorted(
            self.folder_path.glob("*.fits"),
            key=lambda path: int(path.stem),
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        file_path = self.files[index]
        with fits.open(file_path, memmap=False) as hdul:
            image = torch.tensor(hdul[0].data.astype(np.float32))

        if self.transform is not None:
            image = self.transform(image.unsqueeze(0)).squeeze(0)

        return {
            "image": image,
            "label": 0,
            "description": {"idx": file_path.stem},
        }


def _segmentation_config(dataset: str):
    """Returns the ready-data config for local segmentation samples."""
    if dataset == "WISE":
        return settings.READY_SEGMENTATION_DATA_CONFIG_WISE
    if dataset == "ACT":
        return settings.READY_SEGMENTATION_DATA_CONFIG_ACT
    raise ValueError(f"Unsupported dataset for segmentation samples: {dataset}")


def _unique_paths(paths: list[Path]) -> list[Path]:
    """Deduplicates paths while preserving order."""
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _sample_base_candidates(dataset: str, config) -> list[Path]:
    """Returns possible roots that may contain segmentation sample folders."""
    output_path = Path(config["OUTPUT_PATH"])
    candidates = [
        Path(settings.SEGMENTATION_SAMPLES_PATH, dataset),
        Path(settings.SEGMENTATION_SAMPLES_PATH),
    ]

    for key in ("RENAME", "STORED_NAME"):
        value = config.get(key)
        if not value:
            continue
        root = Path(output_path, value)
        candidates.extend([Path(root, dataset), root])

    return _unique_paths(candidates)


def _sample_root_candidates(
    dataset: str,
    sample_name: util.SampleName2,
    config,
) -> list[Path]:
    """Returns possible roots for one concrete sample type."""
    candidates: list[Path] = []
    for base in _sample_base_candidates(dataset, config):
        candidates.extend(
            [
                Path(base, sample_name.value),
                Path(base, dataset, sample_name.value),
            ]
        )
    return _unique_paths(candidates)


def _description_path_candidates(
    dataset: str,
    sample_name: util.SampleName2,
    config,
) -> list[Path]:
    """Returns possible CSV locations for one sample description."""
    filename = f"{sample_name.value}.csv"
    candidates = [
        Path(settings.SEGMENTATION_SAMPLES_DESCRIPTION_PATH, dataset, filename),
        Path(settings.SEGMENTATION_SAMPLES_DESCRIPTION_PATH, filename),
    ]

    for base in _sample_base_candidates(dataset, config):
        candidates.extend(
            [
                Path(base, "description", filename),
                Path(base, "description", dataset, filename),
                Path(base, dataset, "description", filename),
            ]
        )

    return _unique_paths(candidates)


def _sample_root_has_fits(sample_root: Path, sample_count: int) -> bool:
    """Checks that every expected sample map folder contains FITS cutouts."""
    if not sample_root.exists():
        return False

    for sample_idx in range(sample_count):
        map_dir = Path(sample_root, str(sample_idx))
        if not map_dir.exists():
            return False
        if not any(map_dir.glob("*.fits")):
            return False

    return True


def _description_matches_dataset(description_path: Path, dataset: str) -> bool:
    """Checks that a description CSV belongs to the requested dataset when possible."""
    try:
        frame = pd.read_csv(description_path, nrows=5)
    except Exception:
        return True

    if "survey" not in frame.columns or frame.empty:
        return True

    surveys = {str(value).strip().lower() for value in frame["survey"].dropna().tolist()}
    if not surveys:
        return True
    return dataset.lower() in surveys


def _find_existing_sample_assets(
    dataset: str,
    sample_name: util.SampleName2,
    config,
) -> tuple[Path, Path] | None:
    """Locates an already prepared sample folder together with its description CSV."""
    sample_count = util.sample_sizes[sample_name]
    root_candidates = _sample_root_candidates(dataset, sample_name, config)
    description_candidates = _description_path_candidates(dataset, sample_name, config)

    for sample_root in root_candidates:
        if not _sample_root_has_fits(sample_root, sample_count):
            continue
        for description_path in description_candidates:
            if description_path.exists() and _description_matches_dataset(description_path, dataset):
                return sample_root, description_path

    return None


def _download_ready_segmentation_data(config) -> None:
    """Downloads and extracts the ready local segmentation samples archive."""
    print(f"\nDownloading ready {config['NAME']} data...")
    response = requests.get(config["URL"], stream=True, verify=False)
    response.raise_for_status()

    total_length = int(response.headers.get("content-length", 0))
    downloaded = 0
    chunk_size = 8192

    with open(config["ZIP_PATH"], "wb") as handle:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            handle.write(chunk)
            downloaded += len(chunk)
            util.bar_progress(downloaded, total_length)

    print("\nDownload complete.")
    print(f"\nExtracting ready {config['NAME']} data...")
    with zipfile.ZipFile(config["ZIP_PATH"], "r") as archive:
        archive.extractall(path=config["OUTPUT_PATH"])
    print("\nExtraction complete.")

    os.remove(config["ZIP_PATH"])
    print(f"\nZip file with {config['NAME']} data removed.")


def _source_description_path(dataset: str, source) -> Path:
    """Resolves the source catalogue CSV used to generate fallback samples."""
    candidates = [
        Path(settings.DESCRIPTION_PATH, dataset, f"{source.value}.csv"),
        Path(settings.DESCRIPTION_PATH, f"{source.value}.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Source description CSV was not found for dataset={dataset}, part={source.value}"
    )


def _generate_sample_via_legacy_cutouts(
    dataset: str,
    sample_name: util.SampleName2,
    sample_root: Path,
    description_path: Path,
) -> None:
    """Generates WISE-style local segmentation samples via legacy-survey cutouts."""
    if dataset == "ACT":
        raise RuntimeError(
            "ACT segmentation samples are missing and automatic fallback generation "
            "is not supported for ACT. Please provide the ready ACT segmentation archive."
        )

    sample_size = util.sample_sizes[sample_name]
    map_type, source, _, target_class = util.sample_sources[sample_name]
    source_description = pd.read_csv(_source_description_path(dataset, source), index_col=0)
    source_description = source_description.loc[source_description["target"] == target_class].copy()

    min_ra = min_dec = -float("inf")
    max_ra = max_dec = float("inf")
    while (
        (max_ra + 30 / 120 > 360)
        or (max_dec + 30 / 120 > 90)
        or (min_dec - 30 / 120 < -90)
        or (min_ra - 30 / 120 < 0)
    ):
        sample = source_description.sample(sample_size, random_state=settings.SEED)
        max_ra = sample["ra_deg"].max()
        max_dec = sample["dec_deg"].max()
        min_ra = sample["ra_deg"].min()
        min_dec = sample["dec_deg"].min()

    if "survey" not in sample.columns:
        sample["survey"] = util.DataSurvey.WISE.value
    sample = util.inherit_columns(sample)

    description_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(description_path, index=False)

    sample_root.mkdir(parents=True, exist_ok=True)
    for idx, row in sample.iterrows():
        map_dir = Path(sample_root, str(idx))
        map_dir.mkdir(parents=True, exist_ok=True)
        ddos_segmentation_map(
            map_type=map_type,
            ra_start=float(row["ra_deg"]),
            dec_start=float(row["dec_deg"]),
            map_dir=map_dir,
            description_path=Path(map_dir, "description.csv"),
            already_ddosed=False,
        )


def create_sample(dataset: str, sample_name: util.SampleName2) -> tuple[Path, Path]:
    """Ensures that one local segmentation sample exists and returns its paths."""
    config = _segmentation_config(dataset)
    assets = _find_existing_sample_assets(dataset, sample_name, config)
    if assets is not None:
        return assets

    download_error: Exception | None = None
    try:
        _download_ready_segmentation_data(config)
    except Exception as exc:
        download_error = exc
        print(f"\nReady segmentation data download failed: {exc}")

    assets = _find_existing_sample_assets(dataset, sample_name, config)
    if assets is not None:
        return assets

    preferred_sample_root = Path(
        settings.SEGMENTATION_SAMPLES_PATH,
        dataset,
        sample_name.value,
    )
    preferred_description_path = Path(
        settings.SEGMENTATION_SAMPLES_DESCRIPTION_PATH,
        dataset,
        f"{sample_name.value}.csv",
    )

    try:
        _generate_sample_via_legacy_cutouts(
            dataset=dataset,
            sample_name=sample_name,
            sample_root=preferred_sample_root,
            description_path=preferred_description_path,
        )
    except Exception as generation_error:
        if download_error is not None:
            raise RuntimeError(
                "Segmentation samples are missing, downloading the ready archive failed, "
                "and fallback generation did not succeed."
            ) from generation_error
        raise

    assets = _find_existing_sample_assets(dataset, sample_name, config)
    if assets is not None:
        return assets

    raise FileNotFoundError(
        f"Failed to prepare segmentation sample {sample_name.value} for dataset {dataset}."
    )


def grab_surrounding(points_on_radius: int) -> Generator[tuple[int, int], None, None]:
    """Generates grid offsets around the map center."""
    for x in range(-points_on_radius, points_on_radius + 1):
        for y in range(-points_on_radius, points_on_radius + 1):
            yield (x, y)


def ddos_segmentation_map(
    map_type: util.MapType,
    ra_start: float,
    dec_start: float,
    map_dir: Path,
    description_path: Path,
    already_ddosed: bool = False,
) -> None:
    """Builds one local segmentation map around a center sky position."""
    g = grabber.Grabber()
    if not already_ddosed:
        names: list[str] = []
        idxs: list[int] = []
        ras: list[float] = []
        decs: list[float] = []

        if map_type == util.MapType.SMALL:
            cycle_step = 0.5
        else:
            cycle_step = 1.0
        step = cycle_step / 60.0

        for idx, (x, y) in enumerate(grab_surrounding(util.plot_radius[map_type])):
            ra_current = ra_start + step * x
            dec_current = dec_start + step * y
            coords = coord.SkyCoord(
                ra=ra_current * u.degree,
                dec=dec_current * u.degree,
                frame="icrs",
            )

            ras.append(coords.ra.degree)
            decs.append(coords.dec.degree)
            idxs.append(idx)

            b = coords.galactic.b.degree
            l = coords.galactic.l.degree
            names.append(f"Map {l:.3f}{b:+.3f}")

        map_data = pd.DataFrame(
            {"name": names, "ra_deg": ras, "dec_deg": decs},
            index=pd.Index(idxs, name="idx"),
        )
        map_data["red_shift"] = np.nan
        map_data["red_shift_type"] = "nan"
        map_data["target"] = 0

        description_path.parent.mkdir(parents=True, exist_ok=True)
        map_data.to_csv(description_path)
        g.grab_cutouts(targets=map_data, output_dir=map_dir)
        return

    if description_path.exists():
        map_data = pd.read_csv(description_path)
        g.grab_cutouts(targets=map_data, output_dir=map_dir)


def create_map_dataloader(
    dataset: str,
    sample_name: util.SampleName2,
    sample_idx: int,
    batch_size: int | None = None,
):
    """Builds a dataloader for one local segmentation sample map."""
    sample_root, _ = create_sample(dataset, sample_name)
    map_dir = Path(sample_root, str(sample_idx))
    dataset_obj = SegmentationFolderDataset(
        map_dir,
        transform=create_inference_transform(dataset),
    )
    if len(dataset_obj) == 0:
        raise FileNotFoundError(
            f"No FITS cutouts were found for segmentation sample "
            f"{sample_name.value}/{sample_idx} in {map_dir}."
        )
    return DataLoader(dataset_obj, batch_size=batch_size or settings.BATCH_SIZE)


def prepare_sample_dataloaders(dataset: str):
    """Creates dataloaders for every sample type and sample index."""
    dataloaders = {}
    for sample_name, sample_count in util.sample_sizes.items():
        dataloaders[sample_name] = {
            sample_idx: create_map_dataloader(dataset, sample_name, sample_idx)
            for sample_idx in range(sample_count)
        }
    return dataloaders


def _predict_local_map(model: torch.nn.Module, dataloader: DataLoader) -> np.ndarray:
    """Predicts probabilities for one local segmentation map."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    predictor = Predictor(model, device)
    predictions = predictor.predict(dataloader)
    predictions = predictions.sort_index()
    probs = predictions["y_prob"].to_numpy(dtype=np.float32)
    side = int(round(math.sqrt(len(probs))))
    if side * side != len(probs):
        raise ValueError(f"Expected a square number of cutouts, got {len(probs)}")
    return probs.reshape(side, side)


def create_segmentation_plot(
    model: torch.nn.Module,
    model_name: str,
    dataset: str,
    sample_name: util.SampleName2,
    sample_idx: int,
    optimizer_name: str,
) -> Path:
    """Creates one local segmentation plot PNG."""
    _, description_path = create_sample(dataset, sample_name)
    dataloader = create_map_dataloader(dataset, sample_name, sample_idx)
    plot_data = _predict_local_map(model, dataloader)

    description = pd.read_csv(description_path)
    description_row = description.iloc[sample_idx]

    output_path = Path(
        settings.SEGMENTATION_MAPS_PATH,
        f"{util.sample_sources[sample_name][0]}_{model_name}_{optimizer_name}_seed_{settings.SEED}_{sample_name.value}_{sample_idx}.png",
    )

    plt.figure(figsize=(7, 6))
    image = plt.imshow(plot_data, origin="lower", cmap="viridis")
    plt.colorbar(image, label="Cluster probability")
    plt.title(
        f"{model_name} | {sample_name.value} #{sample_idx}\n"
        f"RA={description_row['ra_deg']:.3f}, Dec={description_row['dec_deg']:.3f}"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    return output_path


def create_segmentation_plots(
    model_module,
    model_name: str,
    dataset: str,
    n_in_channels: int,
    num_epochs: int,
    optimizer_name: str,
) -> list[Path]:
    """Creates local segmentation plots for all predefined sample regions."""
    del num_epochs
    model, _ = load_model(model_module, model_name, n_in_channels, optimizer_name)

    outputs: list[Path] = []
    try:
        for sample_name, sample_count in util.sample_sizes.items():
            for sample_idx in range(sample_count):
                outputs.append(
                    create_segmentation_plot(
                        model,
                        model_name,
                        dataset,
                        sample_name,
                        sample_idx,
                        optimizer_name,
                    )
                )
    finally:
        cleanup_memory(model)

    return outputs


@dataclass(frozen=True)
class FullSkyTile:
    """A tile in the output full-sky probability map."""

    tile_id: int
    y0: int
    y1: int
    x0: int
    x1: int
    valid_count: int


@dataclass
class FullSkyActMaps:
    """Opened ACT full-sky FITS maps and their shared WCS."""

    file_paths: dict[str, Path]
    hduls: dict[str, fits.HDUList]
    planes: dict[str, np.ndarray]
    celestial_wcs: WCS
    width: int
    height: int

    @classmethod
    def open(cls, logger: logging.Logger) -> "FullSkyActMaps":
        file_paths = {
            band: Path(settings.DATA_PATH, filename)
            for band, filename in ACT_FULL_SKY_MAP_FILENAMES.items()
        }

        for band, path in file_paths.items():
            if not path.exists():
                raise FileNotFoundError(
                    f"ACT full-sky map is missing for {band}: {path}"
                )

        logger.info(
            "Discovered ACT source maps: %s",
            ", ".join(str(path) for path in file_paths.values()),
        )

        hduls = {
            band: fits.open(path, memmap=True) for band, path in file_paths.items()
        }
        try:
            reference_band = ACT_FULL_SKY_BAND_ORDER[0]
            reference_hdu = hduls[reference_band][0]
            celestial_wcs = WCS(reference_hdu.header).celestial
            reference_shape = reference_hdu.data.shape
            if len(reference_shape) != 3:
                raise ValueError(
                    f"Expected 3D ACT full-sky maps, got shape {reference_shape}"
                )

            planes = {}
            for band in ACT_FULL_SKY_BAND_ORDER:
                hdu = hduls[band][0]
                if hdu.data.shape != reference_shape:
                    raise ValueError(
                        f"ACT full-sky maps do not match in shape: "
                        f"{reference_band}={reference_shape}, {band}={hdu.data.shape}"
                    )

                other_wcs = WCS(hdu.header).celestial
                if not celestial_wcs.to_header_string() == other_wcs.to_header_string():
                    raise ValueError(f"ACT full-sky map WCS mismatch for band {band}")

                planes[band] = hdu.data[0]

            height, width = reference_shape[-2:]
            logger.info(
                "Validated ACT source maps with shape=%s and width=%s height=%s",
                reference_shape,
                width,
                height,
            )
            return cls(
                file_paths=file_paths,
                hduls=hduls,
                planes=planes,
                celestial_wcs=celestial_wcs,
                width=width,
                height=height,
            )
        except Exception:
            for hdul in hduls.values():
                hdul.close()
            raise

    def close(self) -> None:
        """Closes all open FITS handles."""
        for hdul in self.hduls.values():
            hdul.close()


def _configure_full_sky_logger(log_path: Path, logger_name: str) -> logging.Logger:
    """Creates a stdout + file logger for full-sky runs."""
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    """Closes and detaches logger handlers."""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def _full_sky_center_bounds(maps: FullSkyActMaps) -> tuple[int, int, int, int]:
    """Returns inclusive-exclusive center bounds that keep 32x32 cutouts inside the map."""
    y_min = FULL_SKY_HALF_CUTOUT
    y_max = maps.height - FULL_SKY_HALF_CUTOUT + 1
    x_min = FULL_SKY_HALF_CUTOUT - FULL_SKY_X_SHIFT
    x_max = maps.width - FULL_SKY_HALF_CUTOUT
    return y_min, y_max, x_min, x_max


def _valid_center_mask(
    maps: FullSkyActMaps, y0: int, y1: int, x0: int, x1: int
) -> np.ndarray:
    """Returns a mask of centers where all three ACT maps have non-zero central pixels."""
    masks = [maps.planes[band][y0:y1, x0:x1] != 0 for band in ACT_FULL_SKY_BAND_ORDER]
    return np.logical_and.reduce(masks)


def _sampled_center_mask(
    maps: FullSkyActMaps,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    center_step: int = 1,
) -> np.ndarray:
    """Returns a valid-center mask sampled on a global center grid."""
    if center_step <= 0:
        raise ValueError(f"center_step must be positive, got {center_step}")

    mask = _valid_center_mask(maps, y0, y1, x0, x1)
    if center_step == 1:
        return mask

    y_origin, _, x_origin, _ = _full_sky_center_bounds(maps)
    y_coords = np.arange(y0, y1)
    x_coords = np.arange(x0, x1)
    y_selector = ((y_coords - y_origin) % center_step) == 0
    x_selector = ((x_coords - x_origin) % center_step) == 0
    return mask & y_selector[:, None] & x_selector[None, :]


def _build_full_sky_tiles(
    maps: FullSkyActMaps,
    tile_size: int,
    logger: logging.Logger,
    tile_ids: set[int] | None = None,
    center_step: int = 1,
) -> list[FullSkyTile]:
    """Creates output tiles and counts valid prediction centers for each tile."""
    y_min, y_max, x_min, x_max = _full_sky_center_bounds(maps)
    tiles: list[FullSkyTile] = []
    tile_id = 0

    for y0 in range(y_min, y_max, tile_size):
        y1 = min(y0 + tile_size, y_max)
        for x0 in range(x_min, x_max, tile_size):
            x1 = min(x0 + tile_size, x_max)
            if tile_ids is not None and tile_id not in tile_ids:
                tile_id += 1
                continue
            valid_count = int(
                _sampled_center_mask(
                    maps,
                    y0,
                    y1,
                    x0,
                    x1,
                    center_step=center_step,
                ).sum()
            )
            tiles.append(
                FullSkyTile(
                    tile_id=tile_id, y0=y0, y1=y1, x0=x0, x1=x1, valid_count=valid_count
                )
            )
            tile_id += 1

    logger.info(
        "Prepared %s full-sky tiles (tile_size=%s, center_step=%s)",
        len(tiles),
        tile_size,
        center_step,
    )
    return tiles


def _is_oom_error(error: RuntimeError) -> bool:
    """Checks whether an exception is a CUDA OOM."""
    message = str(error).lower()
    return "out of memory" in message or "cuda error: out of memory" in message


def _tune_inference_batch_size(
    model: torch.nn.Module,
    model_name: str,
    device: torch.device,
    logger: logging.Logger,
) -> tuple[int, str]:
    """Returns the fixed full-sky inference settings."""
    del model, model_name
    if device.type != "cuda":
        logger.info(
            "CUDA is unavailable; using settings.BATCH_SIZE=%s and fp32.",
            settings.BATCH_SIZE,
        )
        return settings.BATCH_SIZE, "float32"

    logger.info(
        "Using fixed full-sky batch size %s with fp32 inference on %s",
        FULL_SKY_DEFAULT_YOLO_BATCH,
        torch.cuda.get_device_name(device),
    )
    return FULL_SKY_DEFAULT_YOLO_BATCH, "float32"


def reconstruct_act_cutout_from_full_sky(
    maps: FullSkyActMaps,
    ra_deg: float,
    dec_deg: float,
) -> np.ndarray:
    """Reconstructs an ACT dataset cutout from the three full-sky maps exactly."""
    x_float, y_float = maps.celestial_wcs.world_to_pixel_values(ra_deg, dec_deg)
    x = int(np.rint(x_float))
    y = int(np.rint(y_float))

    cutouts = []
    for band in ACT_FULL_SKY_BAND_ORDER:
        plane = maps.planes[band]
        cutout = plane[
            y - FULL_SKY_HALF_CUTOUT : y + FULL_SKY_HALF_CUTOUT,
            x - (FULL_SKY_HALF_CUTOUT - FULL_SKY_X_SHIFT) : x
            + FULL_SKY_HALF_CUTOUT
            + FULL_SKY_X_SHIFT,
        ]
        cutouts.append(np.fliplr(cutout))

    return np.stack(cutouts, axis=0).astype(np.float32, copy=False)


def _build_valid_cutouts_for_stripe(
    maps: FullSkyActMaps,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    stripe_mask: np.ndarray,
) -> np.ndarray:
    """Builds cutouts for valid centers inside one stripe."""
    if not np.any(stripe_mask):
        return np.empty(
            (
                0,
                len(ACT_FULL_SKY_BAND_ORDER),
                FULL_SKY_CUTOUT_SIZE,
                FULL_SKY_CUTOUT_SIZE,
            ),
            dtype=np.float32,
        )

    y_start = y0 - FULL_SKY_HALF_CUTOUT
    y_stop = y1 + FULL_SKY_HALF_CUTOUT - 1
    x_start = x0 - (FULL_SKY_HALF_CUTOUT - FULL_SKY_X_SHIFT)
    x_stop = x1 + FULL_SKY_HALF_CUTOUT

    channels = []
    for band in ACT_FULL_SKY_BAND_ORDER:
        region = maps.planes[band][y_start:y_stop, x_start:x_stop]
        windows = sliding_window_view(
            region, (FULL_SKY_CUTOUT_SIZE, FULL_SKY_CUTOUT_SIZE)
        )
        selected = windows[stripe_mask]
        selected = np.flip(selected, axis=-1)
        channels.append(selected)

    stacked = np.stack(channels, axis=1)
    return np.ascontiguousarray(stacked, dtype=np.float32)


def _predict_probabilities(
    model: torch.nn.Module,
    inputs: np.ndarray,
    transform: InferenceTransform,
    device: torch.device,
) -> np.ndarray:
    """Runs batched model inference and returns probabilities."""
    tensor = torch.from_numpy(inputs).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    tensor = transform(tensor)
    with torch.inference_mode():
        logits = model(tensor)
        if logits.dim() > 2:
            logits = logits.view(-1, 1)
        probs = torch.sigmoid(logits).reshape(-1)
    return probs.detach().cpu().numpy().astype(np.float32, copy=False)


def _infer_probabilities_with_dynamic_batch(
    model: torch.nn.Module,
    inputs: np.ndarray,
    transform: InferenceTransform,
    device: torch.device,
    batch_size: int,
    logger: logging.Logger,
) -> tuple[np.ndarray, int]:
    """Predicts probabilities with OOM-aware batch size fallback."""
    if len(inputs) == 0:
        return np.empty((0,), dtype=np.float32), batch_size

    current_batch = batch_size
    while True:
        try:
            outputs = []
            for start in range(0, len(inputs), current_batch):
                stop = min(start + current_batch, len(inputs))
                outputs.append(
                    _predict_probabilities(
                        model,
                        inputs[start:stop],
                        transform,
                        device,
                    )
                )
            return np.concatenate(outputs), current_batch
        except RuntimeError as exc:
            if not _is_oom_error(exc):
                raise
            if current_batch <= 1:
                raise RuntimeError("Inference ran OOM even at batch size 1") from exc
            if device.type == "cuda":
                torch.cuda.empty_cache()
            new_batch = max(1, current_batch // 2)
            logger.warning(
                "OOM at batch_size=%s during tile inference; retrying with batch_size=%s",
                current_batch,
                new_batch,
            )
            current_batch = new_batch


def _process_tile(
    tile: FullSkyTile,
    maps: FullSkyActMaps,
    output_map: np.memmap,
    model: torch.nn.Module,
    transform: InferenceTransform,
    device: torch.device,
    batch_size: int,
    logger: logging.Logger,
    stripe_height: int,
    y_offset: int = 0,
    x_offset: int = 0,
    center_step: int = 1,
) -> tuple[int, int]:
    """Runs full-sky inference for one tile and writes results directly into the memmap."""
    if tile.valid_count == 0:
        if hasattr(output_map, "flush"):
            output_map.flush()
        return 0, batch_size

    tile_mask = _sampled_center_mask(
        maps,
        tile.y0,
        tile.y1,
        tile.x0,
        tile.x1,
        center_step=center_step,
    )
    processed = 0
    current_batch = batch_size

    for stripe_y0 in range(tile.y0, tile.y1, stripe_height):
        stripe_y1 = min(stripe_y0 + stripe_height, tile.y1)
        local_y0 = stripe_y0 - tile.y0
        local_y1 = local_y0 + (stripe_y1 - stripe_y0)
        stripe_mask = tile_mask[local_y0:local_y1, :]
        if not np.any(stripe_mask):
            continue

        cutouts = _build_valid_cutouts_for_stripe(
            maps=maps,
            y0=stripe_y0,
            y1=stripe_y1,
            x0=tile.x0,
            x1=tile.x1,
            stripe_mask=stripe_mask,
        )
        probabilities, current_batch = _infer_probabilities_with_dynamic_batch(
            model=model,
            inputs=cutouts,
            transform=transform,
            device=device,
            batch_size=current_batch,
            logger=logger,
        )

        ys, xs = np.nonzero(stripe_mask)
        output_map[stripe_y0 - y_offset + ys, tile.x0 - x_offset + xs] = probabilities
        processed += len(probabilities)

        cleanup_memory(cutouts, probabilities)

    if hasattr(output_map, "flush"):
        output_map.flush()
    return processed, current_batch


def _format_eta(seconds: float) -> str:
    """Formats ETA seconds as H:MM:SS."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _finalize_probability_fits(
    output_map: np.ndarray,
    wcs: WCS,
    output_path: Path,
    logger: logging.Logger,
) -> None:
    """Writes the final probability map FITS with 2D celestial WCS."""
    header = wcs.to_header()
    header["BUNIT"] = "probability"
    fits.PrimaryHDU(data=np.asarray(output_map), header=header).writeto(
        output_path, overwrite=True
    )
    logger.info("Saved full-sky probability FITS to %s", output_path)


def _save_probability_preview(
    output_map: np.ndarray,
    wcs: WCS,
    output_path: Path,
    logger: logging.Logger,
) -> None:
    """Renders a PNG preview with robust stretch and celestial axes."""
    stride_y = max(1, math.ceil(output_map.shape[0] / FULL_SKY_PREVIEW_MAX_HEIGHT))
    stride_x = max(1, math.ceil(output_map.shape[1] / FULL_SKY_PREVIEW_MAX_WIDTH))
    preview = np.asarray(output_map[::stride_y, ::stride_x])

    finite = preview[np.isfinite(preview)]
    if finite.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = np.percentile(finite, [1.0, 99.5])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin = float(np.nanmin(finite))
            vmax = float(np.nanmax(finite))
            if vmin == vmax:
                vmax = vmin + 1e-6

    try:
        preview_wcs = wcs.slice(
            (slice(None, None, stride_y), slice(None, None, stride_x))
        )
        fig = plt.figure(figsize=(18, 6))
        ax = fig.add_subplot(111, projection=preview_wcs)
        image = ax.imshow(preview, origin="lower", cmap="turbo", vmin=vmin, vmax=vmax)
        ax.set_xlabel("Right Ascension")
        ax.set_ylabel("Declination")
    except Exception:
        fig, ax = plt.subplots(figsize=(18, 6))
        image = ax.imshow(
            preview, origin="lower", cmap="turbo", vmin=vmin, vmax=vmax, aspect="auto"
        )
        ax.set_xlabel("X pixel")
        ax.set_ylabel("Y pixel")

    fig.colorbar(image, ax=ax, label="Cluster probability")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    logger.info("Saved full-sky preview PNG to %s", output_path)
