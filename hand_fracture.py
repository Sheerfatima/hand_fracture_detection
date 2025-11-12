import streamlit as st
from PIL import Image
import torch
from ultralytics import YOLO
import numpy as np
import tempfile
import os

# Streamlit page setup
st.set_page_config(page_title="🩻 Hand Fracture Detection", layout="centered")

st.title("🩻 Hand Fracture Detection App")
st.write("Upload a hand X-ray image to detect fractures using your trained YOLO model.")

# Load model once and cache it
@st.cache_resource
def load_model():
    model = YOLO("best.pt")  # Path to your YOLO model
    return model

model = load_model()

# Upload image
uploaded_file = st.file_uploader("Upload a hand X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    # Save temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)
        tmp_path = tmp.name

    # Run YOLO model on image
    st.write("🔍 Detecting fractures...")
    results = model.predict(source=tmp_path, conf=0.25)

    # Display annotated result image
    result_img = results[0].plot()  # returns a NumPy array
    st.image(result_img, caption="Detection Result", use_container_width=True)

    # Extract boxes (detections)
    boxes = results[0].boxes
    if len(boxes) > 0:
        st.error(f"⚠️ {len(boxes)} possible fracture(s) detected.")
        for i, box in enumerate(boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls]
            st.write(f"- {label}: {conf*100:.2f}% confidence")
    else:
        st.success("✅ No fractures detected!")

    # Clean up
    os.remove(tmp_path)


