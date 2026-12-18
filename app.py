"""Streamlit interface for diabetic retinopathy model predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "best_model.keras"
CONFIG_PATH = ROOT_DIR / "model_config.json"
MODEL_FILE_ID = "1LizOf8sR-9Tn7tbMb3MVEivhDk451UXD"
DEFAULT_CLASS_NAMES = ("No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR")
DEFAULT_IMAGE_SIZE = (300, 300)


def ensure_model_downloaded() -> None:
    """Download the trained model from Google Drive if not present locally."""
    if MODEL_PATH.is_file():
        return
    if not MODEL_FILE_ID or MODEL_FILE_ID == "PASTE_YOUR_GOOGLE_DRIVE_FILE_ID_HERE":
        st.error("Google Drive MODEL_FILE_ID is not configured in app.py.")
        st.stop()
    with st.spinner("Downloading trained model from Google Drive (first run only)..."):
        gdown.download(id=MODEL_FILE_ID, output=str(MODEL_PATH), quiet=False)


def crop_black_borders(image_rgb: np.ndarray, tolerance: int = 10) -> np.ndarray:
    """Crop outer black margins around the circular retinal fundus."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tolerance
    if not np.any(mask):
        return image_rgb
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return image_rgb[y0:y1, x0:x1]


def enhance_contrast(image_rgb: np.ndarray) -> np.ndarray:
    """Apply CLAHE to the luminance channel of an RGB image."""
    image_rgb = crop_black_borders(image_rgb)
    lab_image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    lightness, a_channel, b_channel = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


def preprocess_for_backbone(image_rgb: np.ndarray, backbone_name: str) -> np.ndarray:
    """Prepare a CLAHE-enhanced image using the training backbone's convention."""
    image = image_rgb.astype(np.float32)
    if backbone_name == "MobileNetV2":
        image = image / 127.5 - 1.0
    elif backbone_name == "DenseNet121":
        image = image[..., ::-1]
        image -= np.array((103.939, 116.779, 123.68), dtype=np.float32)
    elif backbone_name != "EfficientNetB0":
        raise ValueError(f"Unsupported model backbone: {backbone_name}")
    return np.ascontiguousarray(image[np.newaxis, ...])


def make_gradcam(
    model: keras.Model, model_input: np.ndarray, class_index: int
) -> np.ndarray:
    """Generate a normalized Grad-CAM map from the final feature extractor output."""
    extractor_idx = next(
        (
            i
            for i, layer in enumerate(model.layers)
            if isinstance(layer, keras.Model)
            and len(layer.output.shape) == 4
        ),
        None,
    )
    if extractor_idx is None:
        raise ValueError("The loaded model does not expose a feature extractor.")
    feature_extractor = model.layers[extractor_idx]
    classifier_layers = model.layers[extractor_idx + 1 :]

    input_tensor = tf.convert_to_tensor(model_input)
    with tf.GradientTape() as tape:
        feature_maps = feature_extractor(input_tensor, training=False)
        tape.watch(feature_maps)
        x = feature_maps
        for layer in classifier_layers:
            x = layer(x, training=False)
        class_score = x[:, class_index]
    gradients = tape.gradient(class_score, feature_maps)
    if gradients is None:
        raise RuntimeError("Grad-CAM gradients could not be calculated.")

    channel_weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(feature_maps[0] * channel_weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    if float(maximum.numpy()) > 0:
        heatmap = heatmap / maximum
    return heatmap.numpy()


@st.cache_resource
def load_classifier(model_path: str) -> keras.Model:
    """Cache the trained model between Streamlit reruns."""
    return keras.models.load_model(model_path)


def load_model_settings() -> tuple[str, tuple[int, int], tuple[str, ...]]:
    """Read training metadata, or use defaults before the first training run."""
    if not CONFIG_PATH.is_file():
        return "EfficientNetB0", DEFAULT_IMAGE_SIZE, DEFAULT_CLASS_NAMES
    settings: dict[str, Any] = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return (
        str(settings["backbone_name"]),
        tuple(settings["image_size"]),
        tuple(settings["class_names"]),
    )


def main() -> None:
    st.set_page_config(page_title="Diabetic Retinopathy Screening")
    st.title("Diabetic Retinopathy Prediction")
    st.write(
        "Upload a retinal fundus image to view the model's predicted stage, "
        "confidence scores, and Grad-CAM visualization."
    )
    st.warning(
        "For educational use only. This model is not a medical diagnosis or "
        "a substitute for professional eye-care advice."
    )

    ensure_model_downloaded()
    if not MODEL_PATH.is_file():
        st.error("Failed to download `best_model.keras` from Google Drive.")
        st.stop()

    backbone_name, image_size, class_names = load_model_settings()
    model = load_classifier(str(MODEL_PATH))
    uploaded_file = st.file_uploader(
        "Choose a retinal image", type=("jpeg", "jpg", "png")
    )
    if uploaded_file is None:
        return

    try:
        image_rgb = np.asarray(Image.open(uploaded_file).convert("RGB"))
    except (OSError, ValueError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        return

    enhanced_image = enhance_contrast(image_rgb)
    resized_image = cv2.resize(
        enhanced_image,
        (int(image_size[1]), int(image_size[0])),
        interpolation=cv2.INTER_AREA,
    )
    model_input = preprocess_for_backbone(resized_image, backbone_name)
    probabilities = model.predict(model_input, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    st.subheader(f"Predicted stage: {class_names[predicted_index]}")
    st.metric("Model confidence", f"{probabilities[predicted_index]:.1%}")

    image_column, heatmap_column = st.columns(2)
    image_column.image(
        enhanced_image,
        caption="CLAHE-enhanced retinal image",
        use_container_width=True,
    )
    heatmap = make_gradcam(model, model_input, predicted_index)
    heatmap = cv2.resize(
        heatmap.astype(np.float32),
        (enhanced_image.shape[1], enhanced_image.shape[0]),
    )
    colored_heatmap = cv2.applyColorMap(
        np.uint8(np.clip(heatmap, 0, 1) * 255), cv2.COLORMAP_JET
    )
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(enhanced_image, 0.6, colored_heatmap, 0.4, 0)
    heatmap_column.image(
        overlay,
        caption="Grad-CAM attention overlay",
        use_container_width=True,
    )

    st.subheader("Confidence by stage")
    confidence_table = pd.DataFrame(
        {"Stage": class_names, "Score": probabilities}
    ).sort_values("Score", ascending=False)
    confidence_table["Confidence"] = confidence_table.pop("Score").map(
        lambda score: f"{score:.1%}"
    )
    st.dataframe(confidence_table, hide_index=True, use_container_width=True)
    st.bar_chart(
        pd.DataFrame(
            {"Confidence": probabilities},
            index=class_names,
        )
    )


if __name__ == "__main__":
    main()



