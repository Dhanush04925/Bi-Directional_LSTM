import streamlit as st
import numpy as np
import pickle

from tensorflow.keras.models import load_model

# Load model
model = load_model(
    "models/bilstm_weather.keras"
)

# Load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("🌦 Weather Forecasting using Bidirectional LSTM")

st.write(
    "Enter the previous 24 temperature values."
)

temps = []

for i in range(24):

    value = st.number_input(
        f"Temperature {i+1}",
        value=20.0,
        key=i
    )

    temps.append(value)

if st.button("Predict"):

    data = np.array(
        temps
    ).reshape(-1,1)

    data = scaler.transform(data)

    data = np.array(
        [data]
    )

    prediction = model.predict(data)

    result = scaler.inverse_transform(
        prediction
    )

    st.success(
        f"Predicted Next Temperature: {result[0][0]:.2f} °C"
    )