"""Helpers for stable checkpoint naming."""

from pathlib import Path

from galaxy.config import settings


def best_model_checkpoint_filename(
    model_name: str,
    optimizer_name: str,
    seed: int | None = None,
) -> str:
    """Builds the canonical checkpoint filename for one trained model."""
    checkpoint_seed = settings.SEED if seed is None else seed
    return f"best_weights_{model_name}_{optimizer_name}_seed_{checkpoint_seed}.pth"


def best_model_checkpoint_path(
    model_name: str,
    optimizer_name: str,
    seed: int | None = None,
) -> Path:
    """Builds the canonical checkpoint path for one trained model."""
    return Path(
        settings.BEST_MODELS_PATH,
        best_model_checkpoint_filename(model_name, optimizer_name, seed=seed),
    )
