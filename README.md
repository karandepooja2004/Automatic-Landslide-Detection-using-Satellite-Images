# 🌍 Automated Detection of Small-Scale Landslides Using Multitemporal Satellite Images
**📌 Project Overview**

This project uses deep learning to automatically detect small-scale landslides from satellite images. It processes RGB images using a U-Net segmentation model, predicting landslide-affected areas and generating a risk heatmap. A Streamlit-based dashboard allows users to upload images (JPG/PNG), visualize predictions, and assess landslide risk.

**🎯 Objectives**

  Automatically detect landslide-prone regions from satellite images
  
  Convert multichannel satellite .h5 data to RGB
  
  Train a deep learning model (U-Net) for pixel-wise segmentation
  
  Provide a user-friendly web dashboard for real-time predictions
  
  Generate risk maps (Low / Medium / High) based on predicted mask

**🧠 Technologies Used**

  Python
  
  TensorFlow / Keras (U-Net model)
  
  OpenCV, NumPy, PIL, h5py
  
  Matplotlib & Seaborn (visualization)
  
  Streamlit (web dashboard interface)

**📦 Dataset**

  Landslide4Sense Dataset (ISRO NRSC / Bhuvan)
  
  Contains multispectral satellite images stored as .h5 files
  
  This project extracts RGB channels for model training

  **Download dataset from :**
      https://drive.google.com/drive/folders/13MB5rGvk8HqxO0U0nye7UFQJ361mPcWP?usp=sharing

**🚀 Features**

  Upload JPG / PNG images
  
  Automatic preprocessing (resize, normalize, format conversion)
  
  Pixel-wise segmentation mask for landslide detection
  
  Generates risk score and heatmap
  
  Real-time prediction through Streamlit Dashboard
  
  Suitable for disaster management and early warning systems

**🖥️ Streamlit Dashboard**

User can:

  Upload an RGB satellite image
  
  View the processed image
  
  View predicted landslide mask
  
  See risk level (Low / Medium / High)
  
  Run using:
  
    streamlit run GUI.py
