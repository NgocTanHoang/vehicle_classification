"""Project paths and configuration constants for Vehicle Image Classification."""

from __future__ import annotations

import os
from pathlib import Path

# Canonical 7-class taxonomy (alphabetical order)
CLASS_NAMES: list[str] = [
    "ambulance",
    "bicycle",
    "bus",
    "car",
    "fire_truck",
    "motorcycle",
    "truck",
]

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Label merge rules applied during cleaning
CLASS_MERGE_MAP: dict[str, str] = {
    "taxi": "car",
}

# Mapping from external_sources subdirectories to canonical class names
EXTERNAL_SOURCE_CLASS_MAP: dict[str, str] = {
    "kaggle_ambulance_dataset": "ambulance",
    "kaggle_bicycle_dataset": "bicycle",
    "firetruck_dataset_candidate": "fire_truck",
    "ambulance": "ambulance",
    "bicycle": "bicycle",
    "bus": "bus",
    "car": "car",
    "fire_truck": "fire_truck",
    "motorcycle": "motorcycle",
    "taxi": "taxi",
    "truck": "truck",
}

VALID_IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
AUG_PREFIX: str = "aug_"

# Image & preprocessing parameters
IMG_SIZE: int = 224
PROCESSED_IMG_SIZE: int = 256
MIN_SHORT_SIDE: int = 100
PHASH_THRESHOLD: int = 6

# Reproducibility, splitting, and balancing
SEED: int = 42
SPLIT_RATIO: tuple[float, float, float] = (0.7, 0.15, 0.15)
TARGET_MAX_PER_CLASS: int = 1800

# Kaggle dataset slug
KAGGLE_DATASET_SLUG: str = "ngctnhong/vehicle-7cls-processed"

# Standard ImageNet normalization statistics
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def detect_environment() -> str:
    """Detect runtime environment: 'kaggle', 'colab', or 'local'."""
    if Path("/kaggle/input").exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if Path("/content").exists() or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def _resolve_kaggle_input_root() -> Path:
    """Locate the mounted Kaggle dataset directory under /kaggle/input."""
    candidates = [
        Path("/kaggle/input/vehicle-7cls-processed"),
        Path("/kaggle/input/datasets/ngctnhong/vehicle-7cls-processed"),
    ]
    for cand in candidates:
        if (cand / "processed" / "train").exists() or (cand / "train").exists():
            return cand

    input_base = Path("/kaggle/input")
    if input_base.exists():
        for root, dirs, _ in os.walk(input_base):
            rel_depth = len(Path(root).relative_to(input_base).parts)
            if rel_depth > 4:
                dirs[:] = []
                continue
            root_path = Path(root)
            if root_path.name == "processed" and (root_path / "train").exists():
                return root_path.parent
    return candidates[0]


def get_paths(env: str | None = None) -> dict[str, Path]:
    """Return environment-aware project paths."""
    resolved_env = env or detect_environment()
    local_root = Path(__file__).resolve().parents[1]

    if resolved_env == "kaggle":
        kaggle_input_root = _resolve_kaggle_input_root()
        processed_candidate = kaggle_input_root / "processed"
        processed_dir = (
            processed_candidate
            if processed_candidate.exists()
            else kaggle_input_root
        )
        metadata_candidate = kaggle_input_root / "metadata"
        metadata_dir = (
            metadata_candidate
            if metadata_candidate.exists()
            else kaggle_input_root
        )
        working_root = Path("/kaggle/working")
        return {
            "project_root": local_root if local_root.exists() else working_root,
            "data_dir": kaggle_input_root,
            "raw_data_dir": kaggle_input_root / "raw",
            "external_sources_dir": kaggle_input_root / "raw" / "external_sources",
            "processed_data_dir": processed_dir,
            "metadata_dir": metadata_dir,
            "models_dir": working_root / "models",
            "reports_dir": working_root / "reports",
            "figures_dir": working_root / "reports" / "figures",
            "output_dir": working_root / "outputs",
        }

    if resolved_env == "colab":
        drive_root = Path("/content/drive/MyDrive/vehicle-image-classification")
        colab_root = (
            drive_root
            if drive_root.exists()
            else Path("/content/vehicle-image-classification")
        )
        data_dir = colab_root / "data"
        reports_dir = colab_root / "reports"
        return {
            "project_root": colab_root,
            "data_dir": data_dir,
            "raw_data_dir": data_dir / "raw",
            "external_sources_dir": data_dir / "raw" / "external_sources",
            "processed_data_dir": data_dir / "processed",
            "metadata_dir": data_dir / "metadata",
            "models_dir": colab_root / "models",
            "reports_dir": reports_dir,
            "figures_dir": reports_dir / "figures",
            "output_dir": colab_root / "outputs",
        }

    data_dir = local_root / "data"
    reports_dir = local_root / "reports"
    models_dir = local_root / "models"
    return {
        "project_root": local_root,
        "data_dir": data_dir,
        "raw_data_dir": data_dir / "raw",
        "external_sources_dir": data_dir / "raw" / "external_sources",
        "processed_data_dir": data_dir / "processed",
        "metadata_dir": data_dir / "metadata",
        "models_dir": models_dir,
        "reports_dir": reports_dir,
        "figures_dir": reports_dir / "figures",
        "output_dir": models_dir,
    }


ENV: str = detect_environment()
_PATHS: dict[str, Path] = get_paths(ENV)

PROJECT_ROOT: Path = _PATHS["project_root"]
DATA_DIR: Path = _PATHS["data_dir"]
RAW_DATA_DIR: Path = _PATHS["raw_data_dir"]
EXTERNAL_SOURCES_DIR: Path = _PATHS["external_sources_dir"]
PROCESSED_DATA_DIR: Path = _PATHS["processed_data_dir"]
METADATA_DIR: Path = _PATHS["metadata_dir"]
MODELS_DIR: Path = _PATHS["models_dir"]
REPORTS_DIR: Path = _PATHS["reports_dir"]
FIGURES_DIR: Path = _PATHS["figures_dir"]
OUTPUT_DIR: Path = _PATHS["output_dir"]
