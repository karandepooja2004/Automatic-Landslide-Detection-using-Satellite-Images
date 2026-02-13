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
import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
from datetime import datetime
import time

# ------------------------------------------------------------
# Basic page config
# ------------------------------------------------------------
st.set_page_config(
    page_title="Landslide Risk Detection",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ------------------------------------------------------------
# Load trained U-Net model (real model)
# ------------------------------------------------------------
@st.cache_resource
def load_unet_model():
    return tf.keras.models.load_model("Landslide_UNet_RGB_Model.h5")

model = load_unet_model()

# ------------------------------------------------------------
# Custom CSS (UI only)
# ------------------------------------------------------------
st.markdown("""
    <style>
        .main {
            padding: 0rem 1rem;
            background: linear-gradient(135deg, rgba(15,23,42,1) 0%, rgba(15,23,42,0.98) 60%, rgba(15,23,42,1) 100%);
        }
        .metric-container {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            padding: 1.5rem;
            border-radius: 1rem;
            border: 1px solid #334155;
        }
        .header-container {
            text-align: center;
            padding: 2rem 0;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.1) 0%, rgba(20, 184, 166, 0.1) 100%);
            border-radius: 1rem;
            margin-bottom: 2rem;
            border: 1px solid #10b98130;
        }
        .success-box {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(20, 184, 166, 0.2) 100%);
            padding: 1.5rem;
            border-radius: 1rem;
            border-left: 4px solid #10b981;
        }
        .warning-box {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.2) 0%, rgba(251, 146, 60, 0.2) 100%);
            padding: 1.5rem;
            border-radius: 1rem;
            border-left: 4px solid #f59e0b;
        }
        .error-box {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.2) 0%, rgba(244, 63, 94, 0.2) 100%);
            padding: 1.5rem;
            border-radius: 1rem;
            border-left: 4px solid #ef4444;
        }
        .info-card {
            background: #1e293b;
            padding: 1rem;
            border-radius: 0.5rem;
            border: 1px solid #334155;
        }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
with st.container():
    st.markdown("""
        <div class="header-container">
            <h1 style="margin: 0; color: #2379cf;">🌍 Landslide Risk Detection</h1>
            <p style="margin: 0.5rem 0 0 0; color: #120729; font-size: 1.1rem;">
                Advanced AI-powered analysis to identify potential landslide risks from satellite and aerial imagery
            </p>
        </div>
    """, unsafe_allow_html=True)

# Top metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
        <div class="metric-container">
            <div style="font-size: 2rem; color: #60a5fa; margin-bottom: 0.5rem;">📤</div>
            <h3 style="margin: 0; color: #f1f5f9; font-size: 1rem;">Upload Image</h3>
            <p style="margin: 0.5rem 0 0 0; color: #94a3b8; font-size: 0.9rem;">JPG, JPEG, PNG formats</p>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class="metric-container">
            <div style="font-size: 2rem; color: #a78bfa; margin-bottom: 0.5rem;">🤖</div>
            <h3 style="margin: 0; color: #f1f5f9; font-size: 1rem;">AI Analysis</h3>
            <p style="margin: 0.5rem 0 0 0; color: #94a3b8; font-size: 0.9rem;">U-Net deep learning model</p>
        </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
        <div class="metric-container">
            <div style="font-size: 2rem; color: #10b981; margin-bottom: 0.5rem;">📊</div>
            <h3 style="margin: 0; color: #f1f5f9; font-size: 1rem;">Risk Assessment</h3>
            <p style="margin: 0.5rem 0 0 0; color: #94a3b8; font-size: 0.9rem;">Detailed visualization & scoring</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ------------------------------------------------------------
# Upload section
# ------------------------------------------------------------
st.subheader("📁 Upload Satellite Image")
col_upload, col_info = st.columns([2, 1])

with col_upload:
    uploaded_file = st.file_uploader(
        "Drag and drop or click to upload",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

with col_info:
    st.markdown("""
        <div class="info-card">
            <p style="margin: 0; color: #60a5fa; font-size: 0.85rem;"><strong>💡 Tip:</strong></p>
            <p style="margin: 0.3rem 0 0 0; color: #cbd5e1; font-size: 0.8rem;">Use high-resolution RGB satellite or aerial imagery for best results</p>
        </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def preprocess_rgb_image(uploaded_file):
    """Preprocess RGB image for model input"""
    img = Image.open(uploaded_file).convert("RGB")
    original_size = img.size

    img = img.resize((128, 128))
    img_array = np.array(img).astype(np.float32) / 255.0

    return img_array, original_size

def get_risk_level(score):
    """Determine risk level and styling"""
    if score > 0.6:
        return "High Risk", "🔴", "error-box", "#ef4444"
    elif score > 0.3:
        return "Medium Risk", "🟠", "warning-box", "#f59e0b"
    else:
        return "Low Risk", "🟢", "success-box", "#10b981"

def generate_html_report(risk_score, risk_level, original_size):
    """Generate downloadable HTML report string"""
    risk_percent = risk_score * 100
    timestamp = datetime.now().strftime("%d/%m/%Y, %I:%M:%S %p")

    # width of progress bar in %
    bar_width = min(max(risk_percent, 1), 100)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Landslide Risk Detection - Analysis Report</title>
<style>
    body {{
        font-family: Arial, sans-serif;
        background: #f3f4f6;
        margin: 0;
        padding: 0;
    }}
    .container {{
        max-width: 1100px;
        margin: 20px auto;
        background: #ffffff;
        padding: 20px 30px 40px 30px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.2);
        border-radius: 8px;
    }}
    h1 {{
        font-size: 26px;
        margin-bottom: 10px;
        color: #111827;
    }}
    h2 {{
        font-size: 20px;
        margin-top: 30px;
        margin-bottom: 10px;
        color: #111827;
    }}
    .risk-banner {{
        background: #fef9c3;
        border-left: 5px solid #eab308;
        padding: 16px 20px;
        margin-top: 20px;
        margin-bottom: 30px;
        border-radius: 4px;
    }}
    .risk-title {{
        font-size: 20px;
        font-weight: bold;
        color: #92400e;
    }}
    .risk-score {{
        margin-top: 8px;
        font-size: 14px;
        color: #374151;
    }}
    .bar-bg {{
        margin-top: 10px;
        width: 100%;
        height: 10px;
        background: #e5e7eb;
        border-radius: 999px;
        overflow: hidden;
    }}
    .bar-fill {{
        height: 100%;
        width: {bar_width:.1f}%;
        background: linear-gradient(90deg, #22c55e, #eab308, #ef4444);
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin-top: 10px;
        font-size: 14px;
    }}
    th, td {{
        border: 1px solid #e5e7eb;
        padding: 8px 10px;
        text-align: left;
    }}
    th {{
        background: #f9fafb;
        font-weight: 600;
        color: #374151;
    }}
    .footer {{
        margin-top: 25px;
        font-size: 11px;
        color: #6b7280;
        text-align: left;
    }}
</style>
</head>
<body>
<div class="container">
    <h1>Landslide Risk Detection - Analysis Report</h1>

    <div class="risk-banner">
        <div class="risk-title">{risk_level}</div>
        <div class="risk-score">Risk Score: <strong>{risk_score:.3f}</strong> ({risk_percent:.1f}%)</div>
        <div class="bar-bg">
            <div class="bar-fill"></div>
        </div>
    </div>

    <h2>Analysis Details</h2>
    <table>
        <tr>
            <th>Parameter</th>
            <th>Value</th>
        </tr>
        <tr>
            <td>Model Architecture</td>
            <td>U-Net RGB</td>
        </tr>
        <tr>
            <td>Input Dimensions</td>
            <td>128 × 128 pixels</td>
        </tr>
        <tr>
            <td>Original Image Dimensions</td>
            <td>{original_size[0]} × {original_size[1]} pixels</td>
        </tr>
        <tr>
            <td>Risk Level</td>
            <td>{risk_level}</td>
        </tr>
        <tr>
            <td>Confidence Score</td>
            <td>{risk_percent:.1f}%</td>
        </tr>
        <tr>
            <td>Analysis Timestamp</td>
            <td>{timestamp}</td>
        </tr>
    </table>

    <h2>Risk Classification</h2>
    <table>
        <tr>
            <th>Classification</th>
            <th>Score Range</th>
        </tr>
        <tr>
            <td>Low Risk</td>
            <td>0.0 – 0.3</td>
        </tr>
        <tr>
            <td>Medium Risk</td>
            <td>0.3 – 0.6</td>
        </tr>
        <tr>
            <td>High Risk</td>
            <td>0.6 – 1.0</td>
        </tr>
    </table>

    <div class="footer">
        Report generated on {timestamp} | Powered by U-Net Deep Learning Architecture
    </div>
</div>
</body>
</html>
"""
    return html

# ------------------------------------------------------------
# Main logic
# ------------------------------------------------------------
if uploaded_file is not None:
    st.markdown("---")

    processing_container = st.container()
    with processing_container:
        progress_bar = st.progress(0)
        status_text = st.empty()

    with st.spinner("🔄 Processing image..."):
        image_array, original_size = preprocess_rgb_image(uploaded_file)
        progress_bar.progress(33)
        status_text.text("✓ Image loaded and preprocessed (128×128)")

        input_img = np.expand_dims(image_array, axis=0)
        progress_bar.progress(66)
        status_text.text("✓ Running U-Net model...")

        # Real U-Net prediction
        pred_mask = (model.predict(input_img) > 0.5).astype(np.uint8)  # (1,128,128,1)

        progress_bar.progress(100)
        status_text.text("✓ Analysis complete!")

    progress_bar.empty()
    status_text.empty()

    # Risk score from predicted mask (0–1)
    risk_score = float(np.mean(pred_mask))
    risk_level, emoji, box_class, color = get_risk_level(risk_score)

    st.markdown("---")
    st.subheader("🛰️ Analysis Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.markdown("**Original Image**")
        fig_original = plt.figure(figsize=(6, 6))
        plt.imshow(image_array)
        plt.axis('off')
        plt.tight_layout()
        st.pyplot(fig_original, use_container_width=True)

    with result_col2:
        st.markdown("**Predicted Landslide Risk Map**")
        fig_mask = plt.figure(figsize=(6, 6))
        plt.imshow(pred_mask[0, :, :, 0], cmap='Reds')
        plt.axis('off')
        plt.tight_layout()
        st.pyplot(fig_mask, use_container_width=True)

    st.markdown("---")

    # Risk summary & details
    risk_container = st.container()
    with risk_container:
        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:
            st.markdown(f"""
                <div class="{box_class}">
                    <div style="display: flex; align-items: center; gap: 1rem;">
                        <div style="font-size: 2.5rem;">{emoji}</div>
                        <div>
                            <h2 style="margin: 0; color: {color}; font-size: 1.5rem;">{risk_level}</h2>
                            <p style="margin: 0.5rem 0 0 0; color: #cbd5e1;">
                                Risk Score: <span style="font-weight: bold; font-family: monospace; font-size: 1.1rem;">{risk_score:.3f}</span>
                            </p>
                        </div>
                    </div>
                    <div style="margin-top: 1rem;">
                        <div style="width: 100%; background: #334155; border-radius: 0.5rem; height: 8px; overflow: hidden;">
                            <div style="width: {risk_score * 100}%; height: 100%;
                                background: linear-gradient(90deg, {color}aa 0%, {color} 100%);
                                transition: width 0.5s ease;"></div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with metric_col2:
            st.markdown(f"""
                <div class="metric-container">
                    <h3 style="margin: 0; color: #f1f5f9; margin-bottom: 1rem;">Analysis Details</h3>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; font-size: 0.9rem;">
                        <div>
                            <p style="margin: 0; color: #94a3b8;"><strong>Model</strong></p>
                            <p style="margin: 0.3rem 0 0 0; color: #cbd5e1; font-family: monospace;">U-Net RGB</p>
                        </div>
                        <div>
                            <p style="margin: 0; color: #94a3b8;"><strong>Input Size</strong></p>
                            <p style="margin: 0.3rem 0 0 0; color: #cbd5e1; font-family: monospace;">128×128</p>
                        </div>
                        <div>
                            <p style="margin: 0; color: #94a3b8;"><strong>Original Size</strong></p>
                            <p style="margin: 0.3rem 0 0 0; color: #cbd5e1; font-family: monospace;">{original_size[0]}×{original_size[1]}</p>
                        </div>
                        <div>
                            <p style="margin: 0; color: #94a3b8;"><strong>Confidence</strong></p>
                            <p style="margin: 0.3rem 0 0 0; color: #cbd5e1; font-family: monospace;">{risk_score * 100:.1f}%</p>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Buttons: Analyze another + Download report
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    # with col_btn1:
    #     if st.button("🔄 Analyze Another Image", use_container_width=True, key="reset"):
    #         st.rerun()

    with col_btn2:
        report_html = generate_html_report(risk_score, risk_level, original_size)
        file_name = f"landslide-report-{int(time.time())}.html"
        st.download_button(
            "📥 Download Report",
            data=report_html,
            file_name=file_name,
            mime="text/html",
            use_container_width=True,
            key="download"
        )

else:
    st.info("👆 Start by uploading an image above", icon="ℹ️")

