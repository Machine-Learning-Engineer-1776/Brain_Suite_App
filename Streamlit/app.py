import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os
import random
import cv2
import pandas as pd

from inference import (
    find_model_path,
    tumor_probability,
    label_from_tumor_probability,
)

## This page is a portfolio demo, not a medical device. The model only answers
## tumor vs no tumor. It does not name glioma, meningioma, or pituitary.
st.title("Brain Tumor Classifier - With Synthetic Image Generator")
st.write("Upload a brain MRI and the app reports tumor vs. no tumor, with the model's probability. Optional pre-generated synthetic images are shown if that folder is present.")
st.info(
    "For research and demo use only. This is not a medical device and is not a "
    "substitute for professional medical diagnosis. The model only reports "
    "tumor vs. no tumor, with a single probability."
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

## The trained weights are not stored in GitHub. Search the usual local folders
## and stop with a clear error if they are not on disk yet.
model_path = find_model_path(APP_DIR)
try:
    if not model_path:
        raise FileNotFoundError(
            "No model file found. Train the notebook and place model_retrained.h5 "
            "or model.h5 in Models/ (see the README)."
        )
    model = tf.keras.models.load_model(model_path, compile=False)
except Exception as e:
    st.error(f"Model loading failed: {str(e)}")
    st.stop()

## Pre-generated synthetic MRIs live in a folder that is not in this repo.
## Check the working directory and the app folder; warn if the folder is missing
## instead of crashing on listdir.
synthetic_candidates = [
    os.path.join(os.getcwd(), "synthetic_images"),
    os.path.join(APP_DIR, "synthetic_images"),
]
SYNTHETIC_DIR = next((p for p in synthetic_candidates if os.path.isdir(p)), None)
if SYNTHETIC_DIR:
    synthetic_images = [f for f in os.listdir(SYNTHETIC_DIR) if f.endswith('.png')]
else:
    synthetic_images = []

if synthetic_images:
    if st.button("Generate Synthetic Image"):
        selected_image = random.choice(synthetic_images)
        synth_path = os.path.join(SYNTHETIC_DIR, selected_image)
        synth_img = Image.open(synth_path).convert('RGB').resize((224, 224), Image.Resampling.LANCZOS)
        # Center the image using columns
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:  # Middle column for centering
            ## width=112 already sizes the thumbnail. Do not pass
            ## use_container_width: Streamlit 1.38 (the repo pin) and older
            ## reject that keyword on st.image with TypeError.
            st.image(synth_img, width=112)  # Half size, centered
else:
    st.warning(
        "No synthetic images folder was found. That folder is not included in "
        "this repo. Sample images are in the sister diffusion-model project."
    )

# Single image upload section
upload_placeholder = st.empty()
uploaded_file = upload_placeholder.file_uploader("Upload MRI Image", type=["jpg", "npy"], accept_multiple_files=False)
if uploaded_file:
    # Clear previous content
    st.empty()
    st.empty()
    st.empty()

    # Load image
    if uploaded_file.name.endswith('.npy'):
        img = np.load(uploaded_file)
        if img.ndim == 2:  # Grayscale to RGB
            img = np.stack([img] * 3, axis=-1)
    else:
        img = np.array(Image.open(uploaded_file).convert('RGB'))
    # Resize to model’s expected size (224x224)
    img_pil = Image.fromarray(img)
    img_resized = img_pil.resize((224, 224), Image.Resampling.LANCZOS)
    img_array = np.array(img_resized).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    ## Run the binary model and show tumor vs no tumor plus the real score.
    ## Softmax and the four dataset folder names are no longer used here.
    try:
        pred = model.predict(img_array)
        tumor_prob = tumor_probability(pred)
        label, confidence = label_from_tumor_probability(tumor_prob)
        if label == "No tumor":
            ## Same Streamlit 1.38 st.image compatibility: no use_container_width.
            st.image(img_resized, caption="Uploaded Image")
            st.write("No tumor")
            st.write(f"Model tumor probability: {tumor_prob:.2%}")
            st.write(f"Confidence in this label: {confidence:.2%}")
            st.stop()
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        st.stop()
    # Generate tumor likelihood heatmap (approximation)
    gray_img = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2GRAY)
    heatmap = cv2.normalize(gray_img, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = cv2.GaussianBlur(heatmap, (5, 5), 0)
    coords = []
    for _ in range(3):
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(heatmap)
        coords.append((max_loc[0], max_loc[1], max_val / 255.0))  # X, Y, normalized probability
        cv2.circle(heatmap, max_loc, 5, 0, -1)  # Mask the found point

    # Merge close coordinates
    merged_coords = []
    threshold = 10
    while coords:
        x, y, prob = coords.pop(0)
        group = [(x, y, prob)]
        remaining = []
        for cx, cy, cp in coords:
            if abs(cx - x) < threshold and abs(cy - y) < threshold:
                group.append((cx, cy, cp))
            else:
                remaining.append((cx, cy, cp))
        coords = remaining
        avg_x = int(sum(c[0] for c in group) / len(group))
        avg_y = int(sum(c[1] for c in group) / len(group))
        avg_prob = max(c[2] for c in group)
        merged_coords.append((avg_x, avg_y, avg_prob))

    # Calculate average regional probability
    avg_prob = np.mean([coord[2] for coord in merged_coords]) if merged_coords else 0.0

    ## The caption uses the model label and sigmoid score. The table below is
    ## still a brightness map of the image, not a model-based tumor location.
    st.image(
        img_resized,
        caption=(
            f"Uploaded Image: {uploaded_file.name} - Prediction: {label} "
            f"(tumor probability {tumor_prob:.2f}, confidence {confidence:.2f})"
        ),
    )
    st.subheader("Brightest-region map (pixel intensity)")
    st.write("### Intensity highlight (not model localization)")
    st.write(f"**Average brightness of highlighted spots**: {avg_prob * 100:.0f}%")
    st.write(f"**Model tumor probability**: {tumor_prob:.2%}")
    st.write("**Top 3 brightest regions (pixel coordinates and relative brightness)**")
    report_data = [
        [f"Region {i+1}", f"X: {coord[0]}, Y: {coord[1]}", f"Brightness: {coord[2] * 100:.1f}%", "Core" if coord[2] > 0.7 else "Periphery"]
        for i, coord in enumerate(merged_coords)
    ]
    st.table(pd.DataFrame(report_data, columns=["Region", "Coordinates", "Brightness", "Region Type"]))
    st.write(
        "**Notes**: These coordinates are the brightest pixels after a blur. "
        "They are not a learned tumor location or a radiology report. "
        "This demo is not a medical diagnosis."
    )

    # Display original image with circles and colored pixels
    marked_img = np.array(img_resized)
    for x, y, prob in merged_coords:
        radius = 10 if len([c for c in merged_coords if abs(c[0] - x) < threshold and abs(c[1] - y) < threshold]) > 1 else 5
        cv2.circle(marked_img, (x, y), radius, (0, 0, 255), 2)  # Red circle
        # Color pixels within circle
        for i in range(max(0, x - radius), min(224, x + radius + 1)):
            for j in range(max(0, y - radius), min(224, y + radius + 1)):
                if (i - x) ** 2 + (j - y) ** 2 <= radius ** 2:
                    marked_img[j, i] = [0, 0, 255] if prob > 0.5 else [255, 0, 0]  # Red for high prob, blue for lower
    ## Same Streamlit 1.38 st.image compatibility: no use_container_width.
    st.image(marked_img, caption="Brightest highlighted regions")
