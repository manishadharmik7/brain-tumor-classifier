import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import gdown
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import EfficientNetB0
from PIL import Image


#############################################
# AUTO-DETECT LAST CONV LAYER  (ResNet/EffNet)
#############################################
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model.")




#############################################
# LOAD MODEL FROM GOOGLE DRIVE
#############################################
MODEL_URL = "https://drive.google.com/uc?id=1z_AP7KXYaB9H4kqyzsCRblZDz0qn9bNN"
MODEL_PATH = "brain_model.keras"


@st.cache_resource
def load_brain_model():
    # Download only if not already downloaded
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model… (only first time)"):
            gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

    model = load_model(
        MODEL_PATH,
        compile=False,
        custom_objects={"EfficientNetB0": EfficientNetB0}
    )
    return model



model = load_brain_model()
LAST_CONV_LAYER = get_last_conv_layer(model)
st.write("Last Conv Layer Used:", LAST_CONV_LAYER)


#############################################
# IMAGE VALIDATION
#############################################
def is_valid_mri(img_rgb):
    scores = []
    reasons = []

    # Grayscale check
    r, g, b = cv2.split(img_rgb)
    color_diff = np.mean(np.abs(r - g)) + np.mean(np.abs(g - b))
    if color_diff < 10:
        scores.append(1.0)
        reasons.append("✓ Grayscale image")
    else:
        scores.append(0.0)
        reasons.append("✗ Too colorful (MRIs are grayscale)")

    # Border vs center brightness
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    border_brightness = np.mean(gray[0:10, :]) + np.mean(gray[-10:, :]) + \
                        np.mean(gray[:, 0:10]) + np.mean(gray[:, -10:])
    border_brightness /= 4

    center_brightness = np.mean(gray[h // 4:3 * h // 4, w // 4:3 * w // 4])

    if center_brightness > border_brightness * 1.5:
        scores.append(1.0)
        reasons.append("✓ Bright center, dark borders")
    else:
        scores.append(0.3)
        reasons.append("⚠ Unusual brightness distribution")

    # Edge density – MRIs smooth
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size

    if edge_density < 0.15:
        scores.append(1.0)
        reasons.append("✓ Smooth, low-edge image")
    else:
        scores.append(0.2)
        reasons.append("✗ Too many sharp edges")

    # Contrast check
    contrast = gray.std()
    if 30 < contrast < 80:
        scores.append(1.0)
        reasons.append("✓ Good MRI contrast")
    else:
        scores.append(0.4)
        reasons.append("⚠ Unusual contrast levels")

    # Approx circle/oval
    _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        per = cv2.arcLength(largest, True)

        if per > 0:
            circularity = 4 * np.pi * area / (per * per)
            if circularity > 0.5:
                scores.append(1.0)
                reasons.append("✓ Circular/oval brain shape")
            else:
                scores.append(0.5)
                reasons.append("⚠ No clear anatomical circle")
        else:
            scores.append(0.5)
    else:
        scores.append(0.3)
        reasons.append("⚠ No anatomical shape detected")

    confidence = np.mean(scores)
    is_valid = confidence > 0.6
    return is_valid, reasons, confidence


#############################################
# PREPROCESS IMAGE
#############################################
def preprocess_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(img, (224, 224))
    normalized = resized.astype("float32") / 255.0
    img_array = np.expand_dims(normalized, axis=0)

    return img_array, resized, img


#############################################
# GRAD-CAM
#############################################
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        conv_out, pred = grad_model(img_array)
        loss = pred[0]  # good for binary sigmoid output

    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


#############################################
# STREAMLIT UI
#############################################
st.set_page_config(page_title="Brain Tumor Classifier", layout="wide")
st.title("🧠 Brain Tumor MRI Classifier")
st.markdown("*Upload a brain MRI to detect possible tumors*")

uploaded_file = st.file_uploader("📤 Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img_array, img_resized, img_original = preprocess_image(uploaded_file)

    st.subheader("🔍 Step 1: MRI Validation")
    is_valid, reasons, val_score = is_valid_mri(img_original)

    with st.expander("📋 Validation Details", expanded=not is_valid):
        for r in reasons:
            st.write(r)
        st.progress(val_score)
        st.write(f"**Validation Confidence: {val_score:.1%}**")

    if not is_valid:
        st.error("❌ This does not appear to be a brain MRI.")
        st.stop()

    st.success("✅ MRI Verified")

    st.subheader("🧠 Step 2: Tumor Prediction")
    pred = float(model.predict(img_array, verbose=0)[0][0])
    label = "Tumor Detected" if pred > 0.5 else "No Tumor"
    conf = max(pred, 1 - pred)

    if pred > 0.5:
        st.error(f"**Prediction: {label}**")
    else:
        st.success(f"**Prediction: {label}**")

    st.metric("Confidence", f"{conf:.1%}")

    if conf < 0.75:
        st.warning("⚠ Low confidence. Consult a medical expert.")

    st.subheader("🔥 Step 3: Grad-CAM Heatmap")

    heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER)
    heatmap = cv2.resize(heatmap, (img_resized.shape[1], img_resized.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)

    col1, col2 = st.columns(2)
    col1.image(img_resized, caption="Original MRI", use_container_width=True)
    col2.image(overlay, caption="Model Attention", use_container_width=True)

    st.divider()
    st.caption("⚕ Medical Disclaimer: This tool is for educational use only.")

else:
    st.info("👆 Upload a brain MRI to start analysis.")

