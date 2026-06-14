# 🛰️ AI-Driven Aerial Vehicle Counter & Geospatial Web Tool

An interactive computer vision web application built to localize, detect, and count vehicles in aerial and satellite imagery. This project serves as a foundational implementation in Remote Sensing (RS) and Earth Observation (EO) analysis.

## 🚀 Live Visual Preview
*(Tip: Take a screenshot or a short GIF of your Streamlit localhost page running and upload it right here to hook viewers instantly!)*

## ✨ Key Features
- **Real-Time Object Detection:** Utilizes YOLO architectures tuned for top-down target objects.
- **Geofenced Coordinates:** Capable of restricting object counts to custom geographic bounding boxes.
- **Interactive Web Interface:** Streamlined user dashboard built using Streamlit for drag-and-drop image analysis.

## 🛠️ Tech Stack & Architecture
- **Language:** Python
- **Deep Learning Framework:** PyTorch (Accelerated via Apple Silicon MPS backend)
- **Computer Vision:** Ultralytics YOLO, OpenCV
- **Geospatial Processing:** Rasterio, GeoPandas, Shapely
- **Deployment:** Streamlit

## 💻 How to Run Locally

1. Clone this repository:
   ```bash
   git clone [https://github.com/thedsatyam/aerial-vehicle-counter.git](https://github.com/thedsatyam/aerial-vehicle-counter.git)
   cd aerial-vehicle-counter
2. Install Dependecies:
   pip install -r requirements.txt
3. Launch the web tool:
   streamlit run app.py    