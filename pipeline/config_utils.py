"""Read pipeline_config*.yaml and resolve its paths, so scripts don't hard-code the 28- or 25-class files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
DEFAULT_CONFIG = PIPELINE_DIR / "pipeline_config.yaml"        # 25 classes
CONFIG_28 = PIPELINE_DIR / "configs" / "pipeline_config_28.yaml"          # old 28-class setup


def repo_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DEFAULT_CONFIG).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def paths_from_config(cfg: dict[str, Any]) -> dict[str, Path | None]:
    """Absolute paths for the files that differ between the 28- and 25-class setups (None if not set)."""
    def get(section: str, key: str) -> Path | None:
        v = cfg.get(section, {}).get(key)
        return repo_path(v) if v else None

    return {
        "yolo_weights": get("models", "yolo_weights"),
        "model_meta": get("models", "model_meta"),
        "nutrition_table": get("data", "nutrition_table"),
        "density_calibration": get("data", "density_calibration"),
        "area_calibration": get("mass", "area_calibration"),
    }
