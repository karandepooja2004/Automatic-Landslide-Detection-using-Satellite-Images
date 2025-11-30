import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(page_title="Landslide Risk Dashboard", layout="wide")

# Load trained model
model = tf.keras.models.load_model("Landslide_UNet_RGB_Model.h5")

st.title("🌍 Landslide Risk Detection Dashboard")
st.write("Upload a normal image (JPG/PNG) to detect landslides.")

# Upload image
uploaded_file = st.file_uploader("Upload an RGB Image", type=["jpg", "jpeg", "png"])

# ============================================================
# ✅ Preprocess RGB image
# ============================================================
def preprocess_rgb_image(uploaded_file):
    img = Image.open(uploaded_file).convert("RGB")  # Force RGB
    st.write("🧾 Original image size:", img.size)

    # Resize to model input size
    img = img.resize((128, 128))

    # Convert to array & normalize
    img = np.array(img).astype(np.float32) / 255.0

    st.write("✅ Processed image shape:", img.shape)
    return img

# ============================================================
# ✅ Prediction + UI Display
# ============================================================
if uploaded_file is not None:
    image = preprocess_rgb_image(uploaded_file)
    input_img = np.expand_dims(image, axis=0)  # (1,128,128,3)

    # Predict (U-Net outputs mask)
    pred_mask = (model.predict(input_img) > 0.5).astype(np.uint8)

    # Show results
    st.subheader("🛰️ Landslide Risk Prediction Map")

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    # Show input RGB image
    ax[0].imshow(image)
    ax[0].set_title("Uploaded RGB Image")

    # Show predicted mask
    ax[1].imshow(pred_mask[0, :, :, 0], cmap='Reds')
    ax[1].set_title("Predicted Landslide Mask")

    for a in ax:
        a.axis('off')

    st.pyplot(fig)

    # Risk score = mean of mask
    risk_score = np.mean(pred_mask)

    # Display risk level
    if risk_score > 0.6:
        st.error(f"⚠️ High Landslide Risk Detected (Score: {risk_score:.2f})")
    elif risk_score > 0.3:
        st.warning(f"🟠 Medium Risk (Score: {risk_score:.2f})")
    else:
        st.success(f"✅ Low Landslide Risk (Score: {risk_score:.2f})")
