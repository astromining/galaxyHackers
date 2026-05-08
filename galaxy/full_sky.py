"""Standalone CLI for block-based ACT full-sky segmentation runs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import urllib.request

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS
from tqdm.auto import tqdm

from galaxy import segmentation
from galaxy.config import settings
from galaxy.registry import MODEL_REGISTRY, OPTIMIZER_NAMES


MANIFEST_VERSION = 1
STATE_VERSION = 1
BLOCK_TARGET_SECONDS = 3600.0
CALIBRATION_TARGET_VALID_CENTERS = 200_000
CALIBRATION_MAX_TILES = 4
DEFAULT_CENTER_STEP = 1
RUN_CHECKPOINT_FILENAME = "model_checkpoint.pth"
MANIFEST_FILENAME = "manifest.json"
STATE_FILENAME = "state.json"
FINAL_FITS_FILENAME = "probability_map.fits"
ASSEMBLY_MEMMAP_FILENAME = "probability_map.tmp.memmap"
PARTIAL_FITS_FILENAME = "partial_probability_map.fits"
PARTIAL_PNG_FILENAME = "partial_probability_map.png"
PARTIAL_ASSEMBLY_MEMMAP_FILENAME = "partial_probability_map.tmp.memmap"
BLOCKS_DIRNAME = "blocks"

def _ensure_fullsky_maps(logger) -> None:
    """Automatically download missing ACT full-sky maps."""

    missing = []
    for band, cfg in settings.ACT_FULL_SKY_CONFIGS.items():
        path = Path(cfg["OUTPUT_PATH"])
        if not path.exists():
            missing.append((band, path, cfg["URL"]))

    if not missing:
        return

    logger.info("Missing %d full-sky map(s). Starting download...", len(missing))
    print(f"\nMissing {len(missing)} ACT full-sky map(s). Downloading now...\n")

    for band, path, url in missing:
        print(f"Downloading {band} map...")
        try:
            try:
                with urllib.request.urlopen(url) as response:
                    total_size = int(response.info().get('Content-Length', 0))
            except:
                    total_size = None

            def download_progress(blocknum, blocksize, totalsize):
                if totalsize > 0:
                    downloaded = blocknum * blocksize
                    pbar.update(min(blocksize, downloaded - pbar.n))

            with tqdm(total=total_size, unit='B', unit_scale=True, unit_divisor=1024, 
                      desc=f"{band} map", leave=True) as pbar:
                
                urllib.request.urlretrieve(url, path, reporthook=download_progress)

            print(f"{band} downloaded.")
            logger.info("Downloaded %s map: %s", band, path)
        except Exception as e:
            print(f"Failed to download {band}: {e}")
            logger.error("Download failed for %s: %s", band, e)
            raise RuntimeError(f"Could not download {band} map") from e

    print("All ACT full-sky maps are ready.\n")


@dataclass(frozen=True)
class FullSkyRunPaths:
    """Filesystem layout for one standalone full-sky run."""

    run_dir: Path
    checkpoint: Path
    manifest: Path
    state: Path
    log: Path
    blocks_dir: Path
    final_fits: Path
    assembly_memmap: Path
    partial_fits: Path
    partial_png: Path
    partial_assembly_memmap: Path

    def block_path(self, block_id: int) -> Path:
        return Path(self.blocks_dir, f"block_{block_id:04d}.fits")

    def block_tmp_path(self, block_id: int) -> Path:
        return Path(self.blocks_dir, f"block_{block_id:04d}.tmp.fits")


def _build_run_paths(run_dir: Path) -> FullSkyRunPaths:
    run_dir = run_dir.resolve()
    return FullSkyRunPaths(
        run_dir=run_dir,
        checkpoint=Path(run_dir, RUN_CHECKPOINT_FILENAME),
        manifest=Path(run_dir, MANIFEST_FILENAME),
        state=Path(run_dir, STATE_FILENAME),
        log=Path(run_dir, "run.log"),
        blocks_dir=Path(run_dir, BLOCKS_DIRNAME),
        final_fits=Path(run_dir, FINAL_FITS_FILENAME),
        assembly_memmap=Path(run_dir, ASSEMBLY_MEMMAP_FILENAME),
        partial_fits=Path(run_dir, PARTIAL_FITS_FILENAME),
        partial_png=Path(run_dir, PARTIAL_PNG_FILENAME),
        partial_assembly_memmap=Path(run_dir, PARTIAL_ASSEMBLY_MEMMAP_FILENAME),
    )


def _default_run_dir(
    dataset: str, model_name: str, optimizer_name: str, seed: int
) -> Path:
    return Path(
        settings.SEGMENTATION_FULL_SKY_PATH,
        dataset,
        f"{model_name}_{optimizer_name}_seed_{seed}",
    )


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(path.parent, f"{path.name}.tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(temp_path, path)


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_tile_rows(tiles: list[segmentation.FullSkyTile]) -> list[dict[str, Any]]:
    """Groups row-major tiles into contiguous tile rows."""
    if not tiles:
        return []

    rows: list[dict[str, Any]] = []
    current_tiles: list[segmentation.FullSkyTile] = []
    current_y0 = tiles[0].y0

    for tile in tiles:
        if tile.y0 != current_y0:
            rows.append(
                {
                    "y0": current_tiles[0].y0,
                    "y1": current_tiles[-1].y1,
                    "tile_ids": [row_tile.tile_id for row_tile in current_tiles],
                    "valid_count": int(
                        sum(row_tile.valid_count for row_tile in current_tiles)
                    ),
                }
            )
            current_tiles = []
            current_y0 = tile.y0
        current_tiles.append(tile)

    rows.append(
        {
            "y0": current_tiles[0].y0,
            "y1": current_tiles[-1].y1,
            "tile_ids": [row_tile.tile_id for row_tile in current_tiles],
            "valid_count": int(sum(row_tile.valid_count for row_tile in current_tiles)),
        }
    )
    return rows


def _calibration_tiles(
    tiles: list[segmentation.FullSkyTile],
) -> list[segmentation.FullSkyTile]:
    selected_tiles: list[segmentation.FullSkyTile] = []
    selected_valid_centers = 0

    for tile in tiles:
        if tile.valid_count == 0:
            continue
        selected_tiles.append(tile)
        selected_valid_centers += tile.valid_count
        if (
            selected_valid_centers >= CALIBRATION_TARGET_VALID_CENTERS
            or len(selected_tiles) >= CALIBRATION_MAX_TILES
        ):
            break

    if not selected_tiles:
        raise RuntimeError(
            "Could not find any non-empty tiles for throughput calibration."
        )

    return selected_tiles


def _measure_pipeline_throughput(
    maps: segmentation.FullSkyActMaps,
    tiles: list[segmentation.FullSkyTile],
    model: torch.nn.Module,
    transform: segmentation.InferenceTransform,
    device: torch.device,
    batch_size: int,
    logger,
    stripe_height: int,
    center_step: int,
) -> tuple[float, int, dict[str, Any]]:
    """Runs a short real-data calibration to estimate valid-centers/sec."""
    calibration_tiles = _calibration_tiles(tiles)
    logger.info(
        "Starting throughput calibration on tile ids %s",
        [tile.tile_id for tile in calibration_tiles],
    )

    processed_centers = 0
    current_batch_size = batch_size
    started_at = time.perf_counter()

    for tile in calibration_tiles:
        tile_map = np.full(
            (tile.y1 - tile.y0, tile.x1 - tile.x0),
            np.nan,
            dtype=np.float32,
        )
        tile_processed, current_batch_size = segmentation._process_tile(
            tile=tile,
            maps=maps,
            output_map=tile_map,
            model=model,
            transform=transform,
            device=device,
            batch_size=current_batch_size,
            logger=logger,
            stripe_height=stripe_height,
            y_offset=tile.y0,
            x_offset=tile.x0,
            center_step=center_step,
        )
        processed_centers += tile_processed
        del tile_map

    elapsed_seconds = time.perf_counter() - started_at
    throughput = processed_centers / max(elapsed_seconds, 1e-6)
    logger.info(
        "Calibration finished: valid_centers=%s elapsed=%.2fs throughput=%.2f centers/s batch_size=%s",
        processed_centers,
        elapsed_seconds,
        throughput,
        current_batch_size,
    )

    metadata = {
        "tile_ids": [int(tile.tile_id) for tile in calibration_tiles],
        "valid_centers": int(processed_centers),
        "elapsed_seconds": float(elapsed_seconds),
        "throughput_centers_per_second": float(throughput),
        "batch_size": int(current_batch_size),
    }
    return throughput, current_batch_size, metadata


def _plan_blocks(
    rows: list[dict[str, Any]],
    target_valid_centers: float,
    throughput_centers_per_second: float,
) -> list[dict[str, Any]]:
    """Groups contiguous tile rows into approximately hour-long blocks."""
    blocks: list[dict[str, Any]] = []
    current_rows: list[dict[str, Any]] = []
    current_valid_centers = 0

    if target_valid_centers <= 0:
        target_valid_centers = 1.0

    for row in rows:
        current_rows.append(row)
        current_valid_centers += int(row["valid_count"])

        if current_valid_centers >= target_valid_centers:
            block_id = len(blocks)
            blocks.append(
                {
                    "block_id": block_id,
                    "y0": int(current_rows[0]["y0"]),
                    "y1": int(current_rows[-1]["y1"]),
                    "tile_ids": [
                        int(tile_id)
                        for current_row in current_rows
                        for tile_id in current_row["tile_ids"]
                    ],
                    "valid_count": int(current_valid_centers),
                    "estimated_runtime_seconds": float(
                        current_valid_centers / max(throughput_centers_per_second, 1e-6)
                    ),
                    "output_filename": f"block_{block_id:04d}.fits",
                }
            )
            current_rows = []
            current_valid_centers = 0

    if current_rows:
        block_id = len(blocks)
        blocks.append(
            {
                "block_id": block_id,
                "y0": int(current_rows[0]["y0"]),
                "y1": int(current_rows[-1]["y1"]),
                "tile_ids": [
                    int(tile_id)
                    for current_row in current_rows
                    for tile_id in current_row["tile_ids"]
                ],
                "valid_count": int(current_valid_centers),
                "estimated_runtime_seconds": float(
                    current_valid_centers / max(throughput_centers_per_second, 1e-6)
                ),
                "output_filename": f"block_{block_id:04d}.fits",
            }
        )

    return blocks


def _prepare_new_run_directory(paths: FullSkyRunPaths) -> None:
    """Creates a fresh run directory and refuses to reuse populated paths."""
    if paths.run_dir.exists():
        if any(paths.run_dir.iterdir()):
            raise FileExistsError(
                f"Run directory already exists and is not empty: {paths.run_dir}. "
                "Use the resume command for existing runs."
            )
    else:
        paths.run_dir.mkdir(parents=True, exist_ok=False)

    paths.blocks_dir.mkdir(parents=True, exist_ok=True)


def _load_run_metadata(paths: FullSkyRunPaths) -> tuple[dict[str, Any], dict[str, Any]]:
    if not paths.manifest.exists():
        raise FileNotFoundError(f"Run manifest was not found: {paths.manifest}")
    if not paths.state.exists():
        raise FileNotFoundError(f"Run state was not found: {paths.state}")
    return _read_json(paths.manifest), _read_json(paths.state)


def _validate_manifest(
    maps: segmentation.FullSkyActMaps,
    manifest: dict[str, Any],
    logger=None,
) -> None:
    if manifest["dataset"] != "ACT":
        raise NotImplementedError(
            "Standalone full-sky CLI currently supports only ACT."
        )

    if int(manifest["center_step"]) <= 0:
        raise ValueError(
            f"Run manifest has invalid center_step={manifest['center_step']}"
        )

    if (
        int(manifest["map_width"]) != maps.width
        or int(manifest["map_height"]) != maps.height
    ):
        raise ValueError(
            "Run manifest does not match the current ACT full-sky map shape. "
            f"manifest=({manifest['map_height']}, {manifest['map_width']}) "
            f"maps=({maps.height}, {maps.width})"
        )

    manifest_wcs_header = manifest.get("celestial_wcs_header")
    if manifest_wcs_header is None:
        if logger is not None:
            logger.warning(
                "Run manifest does not contain celestial_wcs_header; only shape validation was performed."
            )
        return

    current_wcs_header = maps.celestial_wcs.to_header_string()
    if manifest_wcs_header != current_wcs_header:
        raise ValueError(
            "Run manifest celestial WCS does not match the current ACT full-sky maps."
        )


def _verified_completed_blocks(
    blocks: list[dict[str, Any]],
    completed_block_ids: list[int],
    paths: FullSkyRunPaths,
    logger,
) -> set[int]:
    completed = set()
    for block_id in completed_block_ids:
        block_path = paths.block_path(int(block_id))
        if block_path.exists():
            completed.add(int(block_id))
        else:
            logger.warning(
                "State marked block %s as completed, but %s is missing. The block will be recomputed.",
                block_id,
                block_path,
            )

    known_block_ids = {int(block["block_id"]) for block in blocks}
    return completed & known_block_ids


def _assemble_probability_fits(
    paths: FullSkyRunPaths,
    blocks: list[dict[str, Any]],
    maps: segmentation.FullSkyActMaps,
    logger,
    output_path: Path,
    assembly_memmap_path: Path,
    strict_missing_blocks: bool,
) -> int:
    """Combines block FITS files into a probability FITS on the full ACT canvas."""
    logger.info(
        "Assembling probability FITS at %s from %s requested block files",
        output_path,
        len(blocks),
    )
    temp_fits_path = Path(output_path.parent, f"{output_path.stem}.tmp.fits")
    output_map = np.memmap(
        assembly_memmap_path,
        dtype=np.float32,
        mode="w+",
        shape=(maps.height, maps.width),
    )
    output_map[:] = np.nan
    output_map.flush()
    assembled_blocks = 0

    try:
        for block in blocks:
            block_path = paths.block_path(int(block["block_id"]))
            if not block_path.exists():
                message = f"Block FITS is missing: {block_path}"
                if strict_missing_blocks:
                    raise FileNotFoundError(message)
                logger.warning("%s. Skipping this block.", message)
                continue

            with fits.open(block_path, memmap=True) as hdul:
                block_data = hdul[0].data.astype(np.float32, copy=False)
                y0 = int(block["y0"])
                y1 = int(block["y1"])
                expected_shape = (y1 - y0, maps.width)
                if block_data.shape != expected_shape:
                    raise ValueError(
                        f"Block {block['block_id']} has shape {block_data.shape}, expected {expected_shape}"
                    )
                output_map[y0:y1, :] = block_data
                assembled_blocks += 1
            output_map.flush()

        if assembled_blocks == 0:
            raise RuntimeError("No block FITS were assembled into the output map.")

        segmentation._finalize_probability_fits(
            output_map,
            maps.celestial_wcs,
            temp_fits_path,
            logger,
        )
        os.replace(temp_fits_path, output_path)
        return assembled_blocks
    finally:
        output_map.flush()
        del output_map
        if assembly_memmap_path.exists():
            assembly_memmap_path.unlink()
        if temp_fits_path.exists():
            temp_fits_path.unlink()


def _assemble_final_fits(
    paths: FullSkyRunPaths,
    blocks: list[dict[str, Any]],
    maps: segmentation.FullSkyActMaps,
    logger,
) -> int:
    """Combines block FITS files into the final full-sky probability map."""
    return _assemble_probability_fits(
        paths=paths,
        blocks=blocks,
        maps=maps,
        logger=logger,
        output_path=paths.final_fits,
        assembly_memmap_path=paths.assembly_memmap,
        strict_missing_blocks=True,
    )


def _run_blocks(
    paths: FullSkyRunPaths,
    manifest: dict[str, Any],
    state: dict[str, Any],
) -> int:
    """Executes missing blocks and assembles the final FITS when complete."""
    logger = segmentation._configure_full_sky_logger(
        paths.log,
        logger_name=f"galaxy.full_sky.{manifest['model_name']}.{os.getpid()}",
    )

    maps: segmentation.FullSkyActMaps | None = None
    model: torch.nn.Module | None = None
    progress: tqdm | None = None
    block_progress: tqdm | None = None
    current_temp_path: Path | None = None
    completed_blocks: set[int] = set()
    batch_size = int(state.get("batch_size", 0) or 0)

    try:
        logger.info(
            "Opening standalone full-sky run at %s for model=%s optimizer=%s seed=%s",
            paths.run_dir,
            manifest["model_name"],
            manifest["optimizer_name"],
            manifest["seed"],
        )

        maps = segmentation.FullSkyActMaps.open(logger)
        _validate_manifest(maps, manifest, logger=logger)
        tiles = segmentation._build_full_sky_tiles(
            maps,
            int(manifest["tile_size"]),
            logger,
            center_step=int(manifest["center_step"]),
        )
        tile_lookup = {int(tile.tile_id): tile for tile in tiles}

        blocks = manifest["blocks"]
        completed_blocks = _verified_completed_blocks(
            blocks,
            [int(block_id) for block_id in state.get("completed_blocks", [])],
            paths,
            logger,
        )

        model_module, model_size = MODEL_REGISTRY[manifest["model_name"]]
        model, checkpoint_path = segmentation.load_model(
            model_module=model_module,
            model_name=manifest["model_name"],
            model_size=model_size,
            n_in_channels=int(manifest["n_in_channels"]),
            optimizer_name=manifest["optimizer_name"],
            checkpoint_path=paths.checkpoint,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        transform = segmentation.create_inference_transform(manifest["dataset"])

        batch_size = int(
            state.get("batch_size") or manifest["calibration"]["batch_size"]
        )
        total_valid_centers = int(manifest["total_valid_centers"])
        processed_valid_centers = sum(
            int(block["valid_count"])
            for block in blocks
            if int(block["block_id"]) in completed_blocks
        )

        logger.info(
            "Loaded model weights from %s | device=%s | batch_size=%s | center_step=%s | completed_blocks=%s/%s",
            checkpoint_path,
            device,
            batch_size,
            manifest["center_step"],
            len(completed_blocks),
            len(blocks),
        )

        progress = tqdm(
            total=len(blocks),
            initial=len(completed_blocks),
            desc=f"{manifest['model_name']} full sky",
            unit="block",
        )
        started_at = time.perf_counter()

        for block in blocks:
            block_id = int(block["block_id"])
            if block_id in completed_blocks:
                continue

            logger.info(
                "Starting block %s/%s | y=%s..%s | tiles=%s | valid_centers=%s | estimated_runtime=%.1f min",
                block_id + 1,
                len(blocks),
                block["y0"],
                block["y1"],
                len(block["tile_ids"]),
                block["valid_count"],
                float(block["estimated_runtime_seconds"]) / 60.0,
            )

            block_started_at = time.perf_counter()
            block_map = np.full(
                (int(block["y1"]) - int(block["y0"]), int(manifest["map_width"])),
                np.nan,
                dtype=np.float32,
            )
            block_processed = 0
            block_valid_centers = int(block["valid_count"])
            block_progress = tqdm(
                total=len(block["tile_ids"]),
                desc=f"block {block_id + 1}/{len(blocks)}",
                unit="tile",
                leave=False,
                position=1,
            )

            for tile_id in block["tile_ids"]:
                tile = tile_lookup[int(tile_id)]
                tile_processed, batch_size = segmentation._process_tile(
                    tile=tile,
                    maps=maps,
                    output_map=block_map,
                    model=model,
                    transform=transform,
                    device=device,
                    batch_size=batch_size,
                    logger=logger,
                    stripe_height=int(manifest["stripe_height"]),
                    y_offset=int(block["y0"]),
                    x_offset=0,
                    center_step=int(manifest["center_step"]),
                )
                block_processed += tile_processed
                block_elapsed = time.perf_counter() - block_started_at
                block_centers_per_second = block_processed / max(block_elapsed, 1e-6)
                block_remaining = max(block_valid_centers - block_processed, 0)
                block_eta_seconds = (
                    block_remaining / block_centers_per_second
                    if block_centers_per_second > 0
                    else 0.0
                )
                block_progress.update(1)
                block_progress.set_postfix(
                    tile=tile_id,
                    centers=block_processed,
                    cps=f"{block_centers_per_second:.0f}",
                    eta=segmentation._format_eta(block_eta_seconds),
                    batch=batch_size,
                )

            if block_progress is not None:
                block_progress.close()
                block_progress = None

            block_wcs = maps.celestial_wcs.slice(
                (slice(int(block["y0"]), int(block["y1"])), slice(None))
            )
            current_temp_path = paths.block_tmp_path(block_id)
            segmentation._finalize_probability_fits(
                block_map,
                block_wcs,
                current_temp_path,
                logger,
            )
            os.replace(current_temp_path, paths.block_path(block_id))
            current_temp_path = None
            del block_map

            completed_blocks.add(block_id)
            processed_valid_centers += block_processed
            state.update(
                {
                    "completed_blocks": sorted(completed_blocks),
                    "batch_size": int(batch_size),
                    "processed_valid_centers": int(processed_valid_centers),
                    "assembled": False,
                    "status": "running",
                    "updated_at_unix": time.time(),
                }
            )
            _write_json_atomic(paths.state, state)

            elapsed = time.perf_counter() - started_at
            centers_per_second = processed_valid_centers / max(elapsed, 1e-6)
            remaining_centers = max(total_valid_centers - processed_valid_centers, 0)
            eta_seconds = (
                remaining_centers / centers_per_second
                if centers_per_second > 0
                else 0.0
            )

            progress.update(1)
            progress.set_postfix(
                block=block_id,
                centers=processed_valid_centers,
                cps=f"{centers_per_second:.0f}",
                eta=segmentation._format_eta(eta_seconds),
                batch=batch_size,
            )
            logger.info(
                "Finished block %s/%s in %.2fs | processed_centers=%s | centers_per_second=%.2f | eta=%s",
                block_id + 1,
                len(blocks),
                time.perf_counter() - block_started_at,
                processed_valid_centers,
                centers_per_second,
                segmentation._format_eta(eta_seconds),
            )

        if progress is not None:
            progress.close()
            progress = None

        if len(completed_blocks) == len(blocks):
            if not state.get("assembled", False) or not paths.final_fits.exists():
                _assemble_final_fits(paths, blocks, maps, logger)
            state.update(
                {
                    "completed_blocks": sorted(completed_blocks),
                    "batch_size": int(batch_size),
                    "processed_valid_centers": int(processed_valid_centers),
                    "assembled": True,
                    "status": "completed",
                    "updated_at_unix": time.time(),
                }
            )
            _write_json_atomic(paths.state, state)
            logger.info("Standalone full-sky run completed successfully.")
        else:
            logger.info(
                "Run paused with %s/%s completed blocks.",
                len(completed_blocks),
                len(blocks),
            )

        return 0
    except KeyboardInterrupt:
        if current_temp_path is not None and current_temp_path.exists():
            current_temp_path.unlink()

        state.update(
            {
                "completed_blocks": sorted(completed_blocks),
                "batch_size": int(batch_size),
                "assembled": False,
                "status": "interrupted",
                "updated_at_unix": time.time(),
            }
        )
        _write_json_atomic(paths.state, state)
        logger.warning(
            "KeyboardInterrupt received. Current block was aborted and will be recomputed on the next resume."
        )
        raise
    finally:
        if block_progress is not None:
            block_progress.close()
        if progress is not None:
            progress.close()
        if maps is not None:
            maps.close()
        if model is not None:
            segmentation.cleanup_memory(model)
        segmentation._close_logger(logger)


def _start_command(args: argparse.Namespace) -> int:
    if args.data != "ACT":
        raise NotImplementedError(
            "Standalone full-sky CLI currently supports only ACT."
        )
    if args.center_step <= 0:
        raise ValueError(f"--center-step must be positive, got {args.center_step}")

    settings.SEED = args.seed
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint was not found: {checkpoint_path}")

    run_dir = _default_run_dir(args.data, args.model, args.optimizer, settings.SEED)
    paths = _build_run_paths(run_dir)
    _prepare_new_run_directory(paths)

    logger = segmentation._configure_full_sky_logger(
        paths.log,
        logger_name=f"galaxy.full_sky.start.{args.model}.{os.getpid()}",
    )

    maps: segmentation.FullSkyActMaps | None = None
    model: torch.nn.Module | None = None

    try:
        logger.info(
            "Creating new standalone full-sky run in %s from checkpoint %s",
            paths.run_dir,
            checkpoint_path,
        )
        _ensure_fullsky_maps(logger)

        shutil.copy2(checkpoint_path, paths.checkpoint)
        logger.info("Copied checkpoint to %s", paths.checkpoint)

        maps = segmentation.FullSkyActMaps.open(logger)
        tiles = segmentation._build_full_sky_tiles(
            maps,
            segmentation.FULL_SKY_TILE_SIZE,
            logger,
            center_step=args.center_step,
        )
        rows = _build_tile_rows(tiles)
        total_valid_centers = int(sum(tile.valid_count for tile in tiles))
        logger.info(
            "Prepared %s tiles across %s tile rows with %s valid centers using center_step=%s",
            len(tiles),
            len(rows),
            total_valid_centers,
            args.center_step,
        )

        model_module, model_size = MODEL_REGISTRY[manifest["model_name"]]
        model, checkpoint_path = segmentation.load_model(
            model_module=model_module,
            model_name=args.model,
            model_size=model_size,
            n_in_channels=len(segmentation.ACT_FULL_SKY_BAND_ORDER),
            optimizer_name=args.optimizer,
            checkpoint_path=paths.checkpoint,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        batch_size, dtype_name = segmentation._tune_inference_batch_size(
            model,
            args.model,
            device,
            logger,
        )

        transform = segmentation.create_inference_transform(args.data)
        throughput, batch_size, calibration = _measure_pipeline_throughput(
            maps=maps,
            tiles=tiles,
            model=model,
            transform=transform,
            device=device,
            batch_size=batch_size,
            logger=logger,
            stripe_height=segmentation.FULL_SKY_STRIPE_HEIGHT,
            center_step=args.center_step,
        )

        target_valid_centers = max(1, int(round(throughput * BLOCK_TARGET_SECONDS)))
        blocks = _plan_blocks(rows, target_valid_centers, throughput)
        logger.info(
            "Planned %s blocks with target_valid_centers_per_block=%s (~%.1f hours each)",
            len(blocks),
            target_valid_centers,
            BLOCK_TARGET_SECONDS / 3600.0,
        )

        y_min, y_max, x_min, x_max = segmentation._full_sky_center_bounds(maps)
        manifest = {
            "version": MANIFEST_VERSION,
            "dataset": args.data,
            "model_name": args.model,
            "optimizer_name": args.optimizer,
            "seed": int(settings.SEED),
            "n_in_channels": len(segmentation.ACT_FULL_SKY_BAND_ORDER),
            "tile_size": segmentation.FULL_SKY_TILE_SIZE,
            "stripe_height": segmentation.FULL_SKY_STRIPE_HEIGHT,
            "center_step": int(args.center_step),
            "map_height": int(maps.height),
            "map_width": int(maps.width),
            "center_bounds": {
                "y_min": int(y_min),
                "y_max": int(y_max),
                "x_min": int(x_min),
                "x_max": int(x_max),
            },
            "celestial_wcs_header": maps.celestial_wcs.to_header_string(),
            "checkpoint_filename": RUN_CHECKPOINT_FILENAME,
            "source_checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "batch_dtype": dtype_name,
            "block_target_seconds": float(BLOCK_TARGET_SECONDS),
            "target_valid_centers_per_block": int(target_valid_centers),
            "total_valid_centers": int(total_valid_centers),
            "tile_count": int(len(tiles)),
            "tile_row_count": int(len(rows)),
            "calibration": calibration,
            "blocks": blocks,
        }
        state = {
            "version": STATE_VERSION,
            "status": "running",
            "completed_blocks": [],
            "batch_size": int(batch_size),
            "processed_valid_centers": 0,
            "assembled": False,
            "updated_at_unix": time.time(),
        }

        _write_json_atomic(paths.manifest, manifest)
        _write_json_atomic(paths.state, state)
        logger.info(
            "Saved run manifest to %s and initial state to %s",
            paths.manifest,
            paths.state,
        )
    finally:
        if maps is not None:
            maps.close()
        if model is not None:
            segmentation.cleanup_memory(model)
        segmentation._close_logger(logger)

    return _run_blocks(paths, manifest, state)


def _resume_command(args: argparse.Namespace) -> int:
    run_dir = Path(args.run).expanduser().resolve()
    paths = _build_run_paths(run_dir)

    if not paths.checkpoint.exists():
        raise FileNotFoundError(f"Run checkpoint was not found: {paths.checkpoint}")

    manifest, state = _load_run_metadata(paths)
    settings.SEED = int(manifest["seed"])
    return _run_blocks(paths, manifest, state)


def _assemble_partial_command(args: argparse.Namespace) -> int:
    run_dir = Path(args.run).expanduser().resolve()
    paths = _build_run_paths(run_dir)
    manifest, state = _load_run_metadata(paths)
    settings.SEED = int(manifest["seed"])

    logger = segmentation._configure_full_sky_logger(
        paths.log,
        logger_name=f"galaxy.full_sky.assemble_partial.{manifest['model_name']}.{os.getpid()}",
    )

    maps: segmentation.FullSkyActMaps | None = None
    try:
        logger.info("Assembling partial probability FITS for run %s", paths.run_dir)
        maps = segmentation.FullSkyActMaps.open(logger)
        _validate_manifest(maps, manifest, logger=logger)

        all_completed_ids = [
            int(block_id) for block_id in state.get("completed_blocks", [])
        ]
        logger.info(
            "Found %s completed block ids in state.json", len(all_completed_ids)
        )
        completed_block_ids = _verified_completed_blocks(
            manifest["blocks"],
            all_completed_ids,
            paths,
            logger,
        )
        if not completed_block_ids:
            raise RuntimeError(
                "No completed block FITS are available in this run. Run start/resume first."
            )

        selected_blocks = [
            block
            for block in manifest["blocks"]
            if int(block["block_id"]) in completed_block_ids
        ]
        assembled_blocks = _assemble_probability_fits(
            paths=paths,
            blocks=selected_blocks,
            maps=maps,
            logger=logger,
            output_path=paths.partial_fits,
            assembly_memmap_path=paths.partial_assembly_memmap,
            strict_missing_blocks=False,
        )
        logger.info(
            "Saved partial probability FITS to %s using %s existing block files out of %s completed ids",
            paths.partial_fits,
            assembled_blocks,
            len(all_completed_ids),
        )
        return 0
    finally:
        if maps is not None:
            maps.close()
        segmentation._close_logger(logger)


def _preview_partial_command(args: argparse.Namespace) -> int:
    run_dir = Path(args.run).expanduser().resolve()
    paths = _build_run_paths(run_dir)
    manifest, _ = _load_run_metadata(paths)
    settings.SEED = int(manifest["seed"])

    if not paths.partial_fits.exists():
        raise FileNotFoundError(
            f"Partial FITS was not found: {paths.partial_fits}. Run assemble-partial first."
        )

    logger = segmentation._configure_full_sky_logger(
        paths.log,
        logger_name=f"galaxy.full_sky.preview_partial.{manifest['model_name']}.{os.getpid()}",
    )

    try:
        with fits.open(paths.partial_fits, memmap=True) as hdul:
            probability_map = hdul[0].data.astype(np.float32, copy=False)
            wcs = WCS(hdul[0].header).celestial

        finite_pixels = int(np.isfinite(probability_map).sum())
        logger.info(
            "Rendering partial preview from %s to %s | finite_pixels=%s",
            paths.partial_fits,
            paths.partial_png,
            finite_pixels,
        )
        segmentation._save_probability_preview(
            probability_map,
            wcs,
            paths.partial_png,
            logger,
        )
        return 0
    finally:
        segmentation._close_logger(logger)


def build_parser() -> argparse.ArgumentParser:
    """Builds the standalone full-sky CLI parser."""
    parser = argparse.ArgumentParser(
        description="Block-based standalone ACT full-sky segmentation",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    start_parser = subparsers.add_parser(
        "start",
        help="Create a new standalone ACT full-sky run from an explicit checkpoint",
    )
    start_parser.add_argument(
        "--checkpoint", required=True, help="Path to model weights"
    )
    start_parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_REGISTRY.keys()),
        help="Model name used to instantiate the network",
    )
    start_parser.add_argument(
        "--optimizer",
        required=True,
        choices=OPTIMIZER_NAMES,
        help="Optimizer name used for run identity",
    )
    start_parser.add_argument(
        "--data",
        choices=["ACT"],
        default="ACT",
        help="Dataset for standalone full-sky inference (currently only ACT)",
    )
    start_parser.add_argument(
        "--seed",
        type=int,
        default=settings.SEED,
        help=f"Run seed used in run identity (default: {settings.SEED})",
    )
    start_parser.add_argument(
        "--center-step",
        type=int,
        default=DEFAULT_CENTER_STEP,
        help=f"Prediction-center stride in pixels along both axes (default: {DEFAULT_CENTER_STEP})",
    )
    start_parser.set_defaults(handler=_start_command)

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume an existing standalone ACT full-sky run",
    )
    resume_parser.add_argument(
        "--run", required=True, help="Path to the existing run directory"
    )
    resume_parser.set_defaults(handler=_resume_command)

    assemble_partial_parser = subparsers.add_parser(
        "assemble-partial",
        help="Assemble a partial full-canvas FITS from completed block files",
    )
    assemble_partial_parser.add_argument(
        "--run",
        required=True,
        help="Path to the existing run directory",
    )
    assemble_partial_parser.set_defaults(handler=_assemble_partial_command)

    preview_partial_parser = subparsers.add_parser(
        "preview-partial",
        help="Render a PNG preview from partial_probability_map.fits",
    )
    preview_partial_parser.add_argument(
        "--run",
        required=True,
        help="Path to the existing run directory",
    )
    preview_partial_parser.set_defaults(handler=_preview_partial_command)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
