import streamlit as st
import requests
from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"  # change after deploy

st.set_page_config(page_title="Plant Doctor", layout="centered")

st.title("🌿 AI Plant Disease Detector")

file = st.file_uploader("Upload Leaf Image", type=["jpg", "png", "jpeg"])

if file:
    image = Image.open(file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing..."):
        response = requests.post(
            API_URL,
            files={"file": file.getvalue()}
        )

    if response.status_code == 200:
        data = response.json()

        st.subheader("🔍 Predictions")

        for p in data["predictions"]:
            st.write(f"{p['class']} - {p['confidence']*100:.2f}%")
            st.write(f"{p['class no']}")
            st.progress(p["confidence"])

        st.subheader("💊 Treatment")
        st.write(data["treatment"])

        if data["is_healthy"]:
            st.success("Healthy Plant ✅")
        else:
            st.warning("Disease Detected ⚠️")
    else:
        st.error("API Error")