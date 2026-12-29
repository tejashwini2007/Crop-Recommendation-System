
import streamlit as st
import pandas as pd
import requests
import joblib
import os

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

bundle = joblib.load(BASE_DIR / "model.joblib")

features = bundle["features"]

df = pd.read_csv(
    BASE_DIR / "Crop_recommendation.csv"
)

st.set_page_config(
    page_title="Crop Recommendation",
    page_icon="🌱"
)

st.title("🌱 Crop Recommendation System")

st.write(
    "Enter soil and weather details "
    "to predict the best crop."
)

# API status
try:
    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    if response.ok:
        st.success("API Connected")
    else:
        st.error("API connection failed")

except requests.RequestException:
    st.warning("Start the FastAPI server first.")

st.subheader("Enter Crop Details")

with st.form("crop_form"):

    values = {}

    labels = {
        "N": "Nitrogen",
        "P": "Phosphorus",
        "K": "Potassium",
        "temperature": "Temperature",
        "humidity": "Humidity",
        "ph": "Soil pH",
        "rainfall": "Rainfall"
    }

    for feature in features:

        options = sorted(
            df[feature].dropna().unique().tolist()
        )

        values[feature] = st.selectbox(
            labels.get(feature, feature),
            options
        )

    submit = st.form_submit_button(
        "Predict Crop",
        use_container_width=True
    )

if submit:

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=values,
            timeout=20
        )

        if response.ok:

            result = response.json()

            st.success("Prediction Successful!")

            st.subheader("Recommended Crop")

            st.title(
                "🌾 " + result["prediction"].upper()
            )

            st.metric(
                "Model Confidence",
                f'{result["confidence"] * 100:.2f}%'
            )

        else:
            st.error(response.text)

    except requests.RequestException as error:
        st.error(f"API Error: {error}")
