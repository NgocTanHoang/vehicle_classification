"""Download supplemental images from Open Images V7 (validation, test, train)."""

from __future__ import annotations

import concurrent.futures
import io
import threading
from pathlib import Path

import requests
from PIL import Image

from src.config import EXTERNAL_SOURCES_DIR, MIN_SHORT_SIDE

TARGETS: dict[str, int] = {
    "fire_truck": 1200,
    "bicycle": 700,
    "truck": 500,
}

MID_TO_CLASS: dict[str, str] = {
    "/m/012ndj": "fire_truck",  # Fire apparatus
    "/m/0199g": "bicycle",      # Bicycle
    "/m/07r04": "truck",        # Truck
}

CLASS_PRIORITY: tuple[str, ...] = ("fire_truck", "bicycle", "truck")

SPLIT_CSV_URLS: list[tuple[str, str]] = [
    (
        "validation",
        "https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels.csv",
    ),
    (
        "test",
        "https://storage.googleapis.com/openimages/v5/test-annotations-human-imagelabels.csv",
    ),
    (
        "train",
        "https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv",
    ),
]

S3_URL_TEMPLATE = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
MAX_LONG_SIDE = 1024
OVERSAMPLE_FACTOR = 1.3


def _count_existing(out_dir: Path) -> tuple[int, set[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    valid_count = 0
    for fp in out_dir.glob("oid_*.jpg"):
        parts = fp.stem.split("_")
        if len(parts) >= 3:
            existing_ids.add(parts[-1])
        valid_count += 1
    return valid_count, existing_ids


def _assign_group(
    image_id: str,
    matched_classes: set[str],
    split: str,
    candidates: dict[str, list[tuple[str, str]]],
    candidate_caps: dict[str, int],
    seen_ids: set[str],
) -> None:
    if not matched_classes or image_id in seen_ids:
        return
    for cls in CLASS_PRIORITY:
        if cls in matched_classes and len(candidates[cls]) < candidate_caps[cls]:
            candidates[cls].append((split, image_id))
            seen_ids.add(image_id)
            return


def _collect_candidates(
    needed: dict[str, int],
    existing_ids: set[str],
) -> dict[str, list[tuple[str, str]]]:
    candidates: dict[str, list[tuple[str, str]]] = {cls: [] for cls in TARGETS}
    candidate_caps = {
        cls: int(needed[cls] * OVERSAMPLE_FACTOR) for cls in TARGETS
    }
    seen_ids = set(existing_ids)

    def all_satisfied() -> bool:
        return all(
            len(candidates[cls]) >= candidate_caps[cls] for cls in TARGETS
        )

    for split, url in SPLIT_CSV_URLS:
        if all_satisfied():
            break
        print(f"[CSV] Streaming {split}: {url}")
        with requests.get(
            url,
            stream=True,
            timeout=60,
            headers={"Accept-Encoding": "gzip"},
        ) as resp:
            resp.raise_for_status()
            lines_iter = resp.iter_lines(decode_unicode=True)
            header = next(lines_iter, None)
            if not header:
                continue

            current_id: str | None = None
            current_classes: set[str] = set()

            for line in lines_iter:
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 4:
                    continue
                image_id, _, label_name, confidence = parts[0], parts[1], parts[2], parts[3]

                if image_id != current_id:
                    if current_id is not None:
                        _assign_group(
                            current_id,
                            current_classes,
                            split,
                            candidates,
                            candidate_caps,
                            seen_ids,
                        )
                        if split == "train" and all_satisfied():
                            break
                    current_id = image_id
                    current_classes = set()

                if confidence.strip() == "1" and label_name in MID_TO_CLASS:
                    current_classes.add(MID_TO_CLASS[label_name])

            if current_id is not None and not (split == "train" and all_satisfied()):
                _assign_group(
                    current_id,
                    current_classes,
                    split,
                    candidates,
                    candidate_caps,
                    seen_ids,
                )

        print(
            "[CSV] Candidates after",
            split,
            {cls: len(candidates[cls]) for cls in TARGETS},
        )

    return candidates


def _download_one(
    cls: str,
    split: str,
    image_id: str,
    out_dir: Path,
    lock: threading.Lock,
    counters: dict[str, int],
    target: int,
) -> bool:
    with lock:
        if counters[cls] >= target:
            return False

    url = S3_URL_TEMPLATE.format(split=split, image_id=image_id)
    content: bytes | None = None
    for _ in range(2):
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                content = resp.content
                break
        except requests.RequestException:
            continue

    if content is None:
        return False

    try:
        with Image.open(io.BytesIO(content)) as img:
            img.load()
            w, h = img.size
            if min(w, h) < MIN_SHORT_SIDE:
                return False
            rgb_img = img.convert("RGB")
            if max(w, h) > MAX_LONG_SIDE:
                scale = MAX_LONG_SIDE / max(w, h)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

            with lock:
                if counters[cls] >= target:
                    return False
                out_path = out_dir / f"oid_{split}_{image_id}.jpg"
                rgb_img.save(out_path, format="JPEG", quality=92, optimize=True)
                counters[cls] += 1
                if counters[cls] % 100 == 0 or counters[cls] == target:
                    print(f"[DL] {cls}: {counters[cls]}/{target}")
                return True
    except Exception:
        return False


def download_openimages(
    external_dir: Path = EXTERNAL_SOURCES_DIR,
    targets: dict[str, int] = TARGETS,
    max_workers: int = 24,
) -> dict[str, int]:
    """Download up to target valid images per class into external_sources/<class>/."""
    counters: dict[str, int] = {}
    existing_ids: set[str] = set()
    needed: dict[str, int] = {}

    for cls, target in targets.items():
        cnt, ids = _count_existing(external_dir / cls)
        counters[cls] = cnt
        existing_ids.update(ids)
        needed[cls] = max(0, target - cnt)
        print(f"[INIT] {cls}: existing={cnt}, target={target}, needed={needed[cls]}")

    if all(v == 0 for v in needed.values()):
        print("[DONE] All targets already satisfied.")
        return counters

    candidates = _collect_candidates(needed, existing_ids)
    lock = threading.Lock()

    tasks: list[tuple[str, str, str]] = []
    max_len = max((len(v) for v in candidates.values()), default=0)
    for i in range(max_len):
        for cls in CLASS_PRIORITY:
            if i < len(candidates[cls]):
                sp, img_id = candidates[cls][i]
                tasks.append((cls, sp, img_id))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _download_one,
                cls,
                sp,
                img_id,
                external_dir / cls,
                lock,
                counters,
                targets[cls],
            )
            for cls, sp, img_id in tasks
        ]
        for fut in concurrent.futures.as_completed(futures):
            _ = fut.result()

    print("[FINAL] Saved counts:", counters)
    return counters


if __name__ == "__main__":
    download_openimages()
