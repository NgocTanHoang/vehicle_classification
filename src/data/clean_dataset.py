"""Dataset inventory, image validation, and MD5/pHash deduplication utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    AUG_PREFIX,
    CLASS_MERGE_MAP,
    CLASS_NAMES,
    EXTERNAL_SOURCE_CLASS_MAP,
    EXTERNAL_SOURCES_DIR,
    MIN_SHORT_SIDE,
    PHASH_THRESHOLD,
    RAW_DATA_DIR,
    VALID_IMAGE_EXTENSIONS,
)

# Precomputed 8-bit popcount lookup table for fast Hamming distance on uint64 hashes
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _canonical_label(raw_label: str) -> str:
    return CLASS_MERGE_MAP.get(raw_label, raw_label)


def inventory_raw_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    external_dir: Path = EXTERNAL_SOURCES_DIR,
) -> pd.DataFrame:
    """Return a read-only count summary of raw and external images per canonical class."""
    counts: dict[str, dict[str, int]] = {
        cls: {"raw_total": 0, "raw_aug": 0, "raw_orig": 0, "ext_orig": 0}
        for cls in CLASS_NAMES
    }

    if raw_dir.exists():
        for cls_dir in sorted(raw_dir.iterdir()):
            if not cls_dir.is_dir() or cls_dir.name == "external_sources":
                continue
            target_cls = _canonical_label(cls_dir.name)
            if target_cls not in counts:
                continue
            for fp in cls_dir.rglob("*"):
                if not fp.is_file() or fp.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                    continue
                counts[target_cls]["raw_total"] += 1
                if fp.name.lower().startswith(AUG_PREFIX):
                    counts[target_cls]["raw_aug"] += 1
                else:
                    counts[target_cls]["raw_orig"] += 1

    if external_dir.exists():
        for ext_sub in sorted(external_dir.iterdir()):
            if not ext_sub.is_dir():
                continue
            mapped = EXTERNAL_SOURCE_CLASS_MAP.get(ext_sub.name)
            if not mapped:
                continue
            target_cls = _canonical_label(mapped)
            if target_cls not in counts:
                continue
            for fp in ext_sub.rglob("*"):
                if not fp.is_file() or fp.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                    continue
                if fp.name.lower().startswith(AUG_PREFIX):
                    continue
                counts[target_cls]["ext_orig"] += 1

    rows = []
    for cls in CLASS_NAMES:
        row = {"class_name": cls, **counts[cls]}
        row["combined_orig"] = row["raw_orig"] + row["ext_orig"]
        rows.append(row)
    return pd.DataFrame(rows)


def compute_md5(file_path: Path, chunk_size: int = 8192) -> str:
    """Compute hexadecimal MD5 digest of a file."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_phash_uint64(img: Image.Image) -> np.uint64:
    """Compute 64-bit perceptual hash packed into np.uint64."""
    bits = imagehash.phash(img).hash.flatten()
    packed = np.packbits(bits.astype(np.uint8))
    return np.uint64(int.from_bytes(packed.tobytes(), byteorder="big"))


def _iter_source_files(
    raw_dir: Path, external_dir: Path
) -> list[tuple[Path, str, str]]:
    """Collect (file_path, source_tag, original_label) candidates."""
    candidates: list[tuple[Path, str, str]] = []

    if raw_dir.exists():
        for cls_dir in sorted(raw_dir.iterdir()):
            if not cls_dir.is_dir() or cls_dir.name == "external_sources":
                continue
            for fp in sorted(cls_dir.rglob("*")):
                if fp.is_file():
                    candidates.append((fp, "raw", cls_dir.name))

    if external_dir.exists():
        for ext_sub in sorted(external_dir.iterdir()):
            if not ext_sub.is_dir():
                continue
            mapped = EXTERNAL_SOURCE_CLASS_MAP.get(ext_sub.name, "__UNMAPPED__")
            for fp in sorted(ext_sub.rglob("*")):
                if fp.is_file():
                    candidates.append((fp, "external", mapped))

    return candidates


def scan_and_filter_images(
    raw_dir: Path = RAW_DATA_DIR,
    external_dir: Path = EXTERNAL_SOURCES_DIR,
    min_short_side: int = MIN_SHORT_SIDE,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Scan raw and external directories, filtering invalid, aug_, and tiny images."""
    rejections: dict[str, int] = {
        "non_image": 0,
        "aug_prefix": 0,
        "unmapped_folder": 0,
        "corrupted": 0,
        "too_small": 0,
    }
    records: list[dict[str, object]] = []

    for fp, source, orig_label in _iter_source_files(raw_dir, external_dir):
        if fp.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            rejections["non_image"] += 1
            continue

        if fp.name.lower().startswith(AUG_PREFIX):
            rejections["aug_prefix"] += 1
            continue

        if orig_label == "__UNMAPPED__":
            rejections["unmapped_folder"] += 1
            continue

        merged_label = _canonical_label(orig_label)
        if merged_label not in CLASS_NAMES:
            rejections["unmapped_folder"] += 1
            continue

        try:
            with Image.open(fp) as img:
                img.load()
                width, height = img.size
                if min(width, height) < min_short_side:
                    rejections["too_small"] += 1
                    continue
                rgb_img = img.convert("RGB")
                phash_u64 = compute_phash_uint64(rgb_img)
        except Exception:
            rejections["corrupted"] += 1
            continue

        md5_val = compute_md5(fp)
        if source == "raw":
            source_detail = "data_final"
        elif fp.name.lower().startswith("oid_"):
            source_detail = "openimages_v7"
        else:
            source_detail = fp.parent.name

        records.append(
            {
                "path": str(fp),
                "filename": fp.name,
                "source": source,
                "source_detail": source_detail,
                "original_label": orig_label,
                "label": merged_label,
                "width": int(width),
                "height": int(height),
                "area": int(width * height),
                "md5": md5_val,
                "phash_u64": int(phash_u64),
            }
        )

    df = pd.DataFrame(records)
    return df, rejections


def _hamming_min_against_kept(
    candidate_hash: np.uint64,
    kept_hashes: np.ndarray,
    chunk_size: int = 512,
) -> int:
    """Compute minimum Hamming distance from candidate_hash to kept_hashes."""
    if len(kept_hashes) == 0:
        return 64
    min_dist = 64
    for start in range(0, len(kept_hashes), chunk_size):
        chunk = kept_hashes[start : start + chunk_size]
        xor_bytes = np.bitwise_xor(chunk, candidate_hash).view(np.uint8).reshape(-1, 8)
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=1)
        chunk_min = int(dists.min())
        if chunk_min < min_dist:
            min_dist = chunk_min
            if min_dist == 0:
                return 0
    return min_dist


def deduplicate_images(
    df: pd.DataFrame,
    phash_threshold: int = PHASH_THRESHOLD,
    chunk_size: int = 512,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact MD5 duplicates and near-duplicate pHash images across all classes."""
    if df.empty:
        return df.copy(), {"exact_md5_duplicate": 0, "near_phash_duplicate": 0}

    work = df.copy()
    work["_source_rank"] = (work["source"] != "raw").astype(int)
    work = work.sort_values(
        by=["_source_rank", "area", "path"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    before_md5 = len(work)
    work = work.drop_duplicates(subset=["md5"], keep="first").reset_index(drop=True)
    exact_dups = before_md5 - len(work)

    kept_indices: list[int] = []
    kept_hashes = np.empty(len(work), dtype=np.uint64)
    kept_count = 0

    hashes = work["phash_u64"].to_numpy(dtype=np.uint64)
    for idx, h in enumerate(hashes):
        if kept_count > 0:
            min_d = _hamming_min_against_kept(
                h, kept_hashes[:kept_count], chunk_size=chunk_size
            )
            if min_d <= phash_threshold:
                continue
        kept_indices.append(idx)
        kept_hashes[kept_count] = h
        kept_count += 1

    near_dups = len(work) - len(kept_indices)
    clean_df = (
        work.iloc[kept_indices]
        .drop(columns=["_source_rank"])
        .reset_index(drop=True)
    )
    return clean_df, {
        "exact_md5_duplicate": int(exact_dups),
        "near_phash_duplicate": int(near_dups),
    }


def build_clean_manifest(
    raw_dir: Path = RAW_DATA_DIR,
    external_dir: Path = EXTERNAL_SOURCES_DIR,
    min_short_side: int = MIN_SHORT_SIDE,
    phash_threshold: int = PHASH_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run scanning, filtering, and MD5 + pHash deduplication end-to-end."""
    scanned_df, scan_rejects = scan_and_filter_images(
        raw_dir=raw_dir,
        external_dir=external_dir,
        min_short_side=min_short_side,
    )
    clean_df, dedup_rejects = deduplicate_images(
        scanned_df,
        phash_threshold=phash_threshold,
    )
    combined_rejections = {**scan_rejects, **dedup_rejects}
    return clean_df, combined_rejections


if __name__ == "__main__":
    print(inventory_raw_dataset().to_string(index=False))
