"""Minimal Streamlit demo app for 7-class Vehicle Image Classification."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# Import torch FIRST on Windows to avoid OpenMP/DLL conflicts
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image, ImageOps

from src.config import MODELS_DIR
from src.inference.predict import load_model, predict_with_gradcam

MODEL_OPTIONS: dict[str, str] = {
    "EfficientNet-B0 (Best — 94.13% Acc)": "efficientnet_b0",
    "MobileNetV2 (Fast — 92.88% Acc)": "mobilenetv2",
    "ViT-B/16 (89.46% Acc, requires timm)": "vit",
}


@st.cache_resource
def get_cached_model(model_key: str):
    return load_model(model_key)


def main() -> None:
    st.set_page_config(
        page_title="Vehicle Image Classification",
        layout="wide",
    )
    st.title("Vehicle Image Classification (7 Classes)")
    st.caption(
        "Taxonomy: ambulance, bicycle, bus, car (includes taxi), fire_truck, motorcycle, truck. "
        "Optimized for single-vehicle images."
    )

    available_options: dict[str, str] = {}
    for label, key in MODEL_OPTIONS.items():
        if not (MODELS_DIR / key / "best_model.pth").exists():
            continue
        if key == "vit" and importlib.util.find_spec("timm") is None:
            continue
        available_options[label] = key

    if not available_options:
        st.error("No model checkpoints found under models/.")
        st.stop()

    with st.sidebar:
        st.header("Configuration")
        selected_label = st.selectbox("Model", list(available_options.keys()))
        model_key = available_options[selected_label]

        if "vit" not in available_options.values():
            st.caption(
                "ViT-B/16 (327 MB) is omitted from the online demo due to GitHub file-size limits."
            )

        gradcam_supported = model_key in {"efficientnet_b0", "mobilenetv2"}
        show_gradcam = st.checkbox(
            "Show Grad-CAM overlay",
            value=gradcam_supported,
            disabled=not gradcam_supported,
        )
        if not gradcam_supported:
            st.caption("Grad-CAM overlay is supported for CNN models (EfficientNet-B0 / MobileNetV2).")

    sample_dir = PROJECT_ROOT / "app" / "sample_images"
    sample_files = (
        sorted(
            f
            for f in sample_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if sample_dir.exists()
        else []
    )

    input_mode = st.radio(
        "Image source",
        options=["Select sample image", "Upload an image"],
        horizontal=True,
    )

    pil_image: Image.Image | None = None
    if input_mode == "Select sample image":
        if not sample_files:
            st.info("No sample images found in `app/sample_images/`. Switch to upload mode.")
        else:
            chosen_name = st.selectbox(
                "Sample image",
                [f.name for f in sample_files],
            )
            with Image.open(sample_dir / chosen_name) as image:
                pil_image = ImageOps.exif_transpose(image).convert("RGB")
    else:
        uploaded = st.file_uploader(
            "Upload a vehicle image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            with Image.open(uploaded) as image:
                pil_image = ImageOps.exif_transpose(image).convert("RGB")

    if pil_image is None:
        st.stop()

    try:
        with st.spinner("Loading model..."):
            model, class_names = get_cached_model(model_key)
    except (FileNotFoundError, RuntimeError) as exc:
        st.warning(str(exc))
        st.stop()

    with st.spinner("Running inference..."):
        preds, overlay = predict_with_gradcam(
            model=model,
            model_name=model_key,
            img_or_path=pil_image,
            class_names=class_names,
            top_k=3,
        )

    if show_gradcam and overlay is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(pil_image, caption="Input Image", use_container_width=True)
        with col2:
            st.image(
                overlay,
                caption=f"Grad-CAM ({preds[0]['label']})",
                use_container_width=True,
            )
    else:
        st.image(pil_image, caption="Input Image", width=420)

    top1 = preds[0]
    st.metric(
        label="Top-1 Prediction",
        value=top1["display_label"],
        delta=f"{top1['probability'] * 100:.2f}% confidence",
    )

    st.subheader("Top-3 Class Probabilities")
    labels_rev = [p["display_label"] for p in reversed(preds)]
    probs_rev = [p["probability"] * 100.0 for p in reversed(preds)]

    fig, ax = plt.subplots(figsize=(7, 2.6))
    bars = ax.barh(labels_rev, probs_rev, color=["#9ecae1", "#6baed6", "#2171b5"])
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Confidence (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, probs_rev):
        ax.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
