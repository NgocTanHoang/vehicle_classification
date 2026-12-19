"""Controlled undersampling, stratified splitting, leakage checks, and export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    AUG_PREFIX,
    CLASS_MERGE_MAP,
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    METADATA_DIR,
    PROCESSED_DATA_DIR,
    PROCESSED_IMG_SIZE,
    SEED,
    SPLIT_RATIO,
    TARGET_MAX_PER_CLASS,
)


def undersample_balanced(
    df: pd.DataFrame,
    target_max: int = TARGET_MAX_PER_CLASS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cap oversized classes (preserving taxi representation inside 'car')."""
    if df.empty:
        return df.copy(), {}

    rng = np.random.default_rng(seed)
    work = df.copy()
    work["_tie_break"] = rng.random(len(work))

    kept_parts: list[pd.DataFrame] = []
    dropped_counts: dict[str, int] = {}

    for cls in CLASS_NAMES:
        cls_df = work[work["label"] == cls]
        n_cls = len(cls_df)
        if n_cls <= target_max:
            kept_parts.append(cls_df)
            dropped_counts[cls] = 0
            continue

        if cls == "car":
            taxi_df = cls_df[cls_df["original_label"] == "taxi"].sort_values(
                by=["area", "_tie_break"], ascending=[False, True]
            )
            max_taxi = min(len(taxi_df), int(target_max * 0.20))
            kept_taxi = taxi_df.iloc[:max_taxi]

            car_only_df = cls_df[cls_df["original_label"] != "taxi"].sort_values(
                by=["area", "_tie_break"], ascending=[False, True]
            )
            remaining = target_max - len(kept_taxi)
            kept_car = car_only_df.iloc[:remaining]
            kept_cls = pd.concat([kept_taxi, kept_car], ignore_index=True)
        else:
            kept_cls = cls_df.sort_values(
                by=["area", "_tie_break"], ascending=[False, True]
            ).iloc[:target_max]

        kept_parts.append(kept_cls)
        dropped_counts[cls] = int(n_cls - len(kept_cls))

    balanced_df = (
        pd.concat(kept_parts, ignore_index=True)
        .drop(columns=["_tie_break"])
        .reset_index(drop=True)
    )
    return balanced_df, dropped_counts


def stratified_split(
    df: pd.DataFrame,
    split_ratio: tuple[float, float, float] = SPLIT_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Assign stratified 'train', 'val', and 'test' splits."""
    if abs(sum(split_ratio) - 1.0) >= 1e-6:
        raise ValueError(f"split_ratio must sum to 1.0, got {split_ratio}")

    train_ratio, val_ratio, test_ratio = split_ratio
    work = df.copy().reset_index(drop=True)

    train_idx, temp_idx = train_test_split(
        work.index.to_numpy(),
        train_size=train_ratio,
        stratify=work["label"],
        random_state=seed,
    )

    val_share_of_temp = val_ratio / (val_ratio + test_ratio)
    temp_df = work.loc[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_df.index.to_numpy(),
        train_size=val_share_of_temp,
        stratify=temp_df["label"],
        random_state=seed,
    )

    work["split"] = ""
    work.loc[train_idx, "split"] = "train"
    work.loc[val_idx, "split"] = "val"
    work.loc[test_idx, "split"] = "test"
    return work


def verify_no_leakage(df: pd.DataFrame) -> None:
    """Verify zero aug_ filenames and zero MD5 overlap across train/val/test."""
    if df["filename"].str.lower().str.startswith(AUG_PREFIX).any():
        raise AssertionError("Found aug_ files in split manifest!")

    split_md5s = {
        sp: set(df.loc[df["split"] == sp, "md5"].tolist())
        for sp in ("train", "val", "test")
    }
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        overlap = split_md5s[a] & split_md5s[b]
        if overlap:
            raise AssertionError(
                f"MD5 leakage detected between {a} and {b}: {len(overlap)} shared hashes"
            )


from src.data.augmentation import LETTERBOX_FILL, letterbox_image


def resize_keep_aspect(
    img: Image.Image,
    short_side: int = PROCESSED_IMG_SIZE,
) -> Image.Image:
    """Resize image preserving aspect ratio so min(width, height) == short_side."""
    w, h = img.size
    if min(w, h) == short_side:
        return img
    scale = short_side / min(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def export_processed_dataset(
    df: pd.DataFrame,
    output_dir: Path = PROCESSED_DATA_DIR,
    img_size: int = PROCESSED_IMG_SIZE,
    jpeg_quality: int = 70,
    overwrite: bool = False,
    use_letterbox: bool = False,
) -> pd.DataFrame:
    """Export uniform RGB JPEG images (direct resize 256x256, Q=70, subsampling=2)."""
    if overwrite:
        for sp in ("train", "val", "test"):
            sp_dir = output_dir / sp
            if sp_dir.exists():
                shutil.rmtree(sp_dir)

    for sp in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            (output_dir / sp / cls).mkdir(parents=True, exist_ok=True)

    work = df.copy().reset_index(drop=True)
    processed_paths: list[str] = []

    for idx, row in work.iterrows():
        src_path = Path(row["path"])
        split_name = str(row["split"])
        label = str(row["label"])
        source_tag = str(row["source"])
        md5_prefix = str(row["md5"])[:8]

        dst_name = f"{label}_{source_tag}_{idx:05d}_{md5_prefix}.jpg"
        dst_path = output_dir / split_name / label / dst_name

        with Image.open(src_path) as img:
            rgb_img = img.convert("RGB")
            if use_letterbox:
                out_img = letterbox_image(rgb_img, size=img_size, fill=LETTERBOX_FILL)
            else:
                out_img = rgb_img.resize((img_size, img_size), Image.Resampling.BICUBIC)
            out_img.save(
                dst_path,
                format="JPEG",
                quality=jpeg_quality,
                subsampling=2,
                optimize=True,
            )

        processed_paths.append(str(dst_path))

    work["processed_path"] = processed_paths
    return work


def save_metadata_reports(
    df: pd.DataFrame,
    rejection_counts: dict[str, int],
    undersampled_counts: dict[str, int],
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Save split_report.csv, cleaning_summary.csv, and class_mapping.json."""
    metadata_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cls in CLASS_NAMES:
        cls_df = df[df["label"] == cls]
        n_train = int((cls_df["split"] == "train").sum())
        n_val = int((cls_df["split"] == "val").sum())
        n_test = int((cls_df["split"] == "test").sum())
        n_total = n_train + n_val + n_test
        denom = max(n_total, 1)
        rows.append(
            {
                "class_name": cls,
                "train": n_train,
                "val": n_val,
                "test": n_test,
                "total": n_total,
                "train_pct": round(100.0 * n_train / denom, 2),
                "val_pct": round(100.0 * n_val / denom, 2),
                "test_pct": round(100.0 * n_test / denom, 2),
                "undersampled_dropped": int(undersampled_counts.get(cls, 0)),
            }
        )

    tot_train = sum(r["train"] for r in rows)
    tot_val = sum(r["val"] for r in rows)
    tot_test = sum(r["test"] for r in rows)
    tot_all = tot_train + tot_val + tot_test
    denom_all = max(tot_all, 1)
    rows.append(
        {
            "class_name": "TOTAL",
            "train": tot_train,
            "val": tot_val,
            "test": tot_test,
            "total": tot_all,
            "train_pct": round(100.0 * tot_train / denom_all, 2),
            "val_pct": round(100.0 * tot_val / denom_all, 2),
            "test_pct": round(100.0 * tot_test / denom_all, 2),
            "undersampled_dropped": sum(r["undersampled_dropped"] for r in rows),
        }
    )

    pd.DataFrame(rows).to_csv(metadata_dir / "split_report.csv", index=False)

    rej_rows = [
        {"reason": k, "count": int(v)} for k, v in rejection_counts.items()
    ]
    pd.DataFrame(rej_rows).to_csv(metadata_dir / "cleaning_summary.csv", index=False)

    class_mapping = {
        "class_names": CLASS_NAMES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
        "merge_map": CLASS_MERGE_MAP,
    }
    (metadata_dir / "class_mapping.json").write_text(
        json.dumps(class_mapping, indent=2) + "\n",
        encoding="utf-8",
    )
