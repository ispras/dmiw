"""Model storage shared by the loader and the algorithm settings."""

import os
from pathlib import Path


def models_root() -> Path:
    """Resolve the model directory from an override, source tree, or cache."""
    override = os.environ.get("DMIW_MODELS_ROOT")
    if override:
        return Path(override).expanduser().resolve()

    source_dir = Path(__file__).resolve().parents[1]
    checkout_models = source_dir.parent / "models"
    if source_dir.name == "src" and (checkout_models / "README.md").is_file():
        return checkout_models

    return Path.home() / ".cache" / "dmiw" / "models"
