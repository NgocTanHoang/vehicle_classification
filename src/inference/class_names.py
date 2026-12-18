"""Class name loading and human-readable display labels for inference."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import CLASS_NAMES, METADATA_DIR

DISPLAY_LABELS: dict[str, str] = {
    "ambulance": "Ambulance (Xe cứu thương)",
    "bicycle": "Bicycle (Xe đạp)",
    "bus": "Bus (Xe buýt)",
    "car": "Car / Taxi (Xe hơi / Taxi)",
    "fire_truck": "Fire Truck (Xe cứu hỏa)",
    "motorcycle": "Motorcycle (Xe máy)",
    "truck": "Truck (Xe tải)",
}


def load_class_names(
    mapping_path: Path = METADATA_DIR / "class_mapping.json",
) -> list[str]:
    """Load canonical 7-class order from class_mapping.json, falling back to config."""
    if mapping_path.exists():
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
        names = data.get("class_names")
        if isinstance(names, list) and len(names) > 0:
            return [str(n) for n in names]
    return list(CLASS_NAMES)


def format_label(label: str) -> str:
    """Return bilingual display label for a canonical class name."""
    return DISPLAY_LABELS.get(label, label)
