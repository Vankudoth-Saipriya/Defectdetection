import os
import streamlit as st
from ultralytics import YOLO
from PIL import Image

# Load model
model = YOLO("best.pt")

st.title("Steel Defect Detection")

# File uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    save_path = os.path.join("uploads", uploaded_file.name)
    os.makedirs("uploads", exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Run prediction
    results = model.predict(source=save_path, save=True)

    # Instead of hardcoding path, get the exact saved image from results
    for r in results:
        im_array = r.plot()  # plot predictions on the image (numpy array)
        im = Image.fromarray(im_array[..., ::-1])  # convert BGR → RGB
        st.image(im, caption="Detection Results", use_container_width=True)
