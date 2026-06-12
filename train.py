import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Bidirectional

# Load dataset
df = pd.read_csv("data/weatherHistory.csv")

# Use temperature column
temperature = df[['Temperature (C)']]

# Scaling
scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    temperature
)

# Save scaler
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Create sequences
window_size = 24

X = []
y = []

for i in range(window_size, len(scaled_data)):
    X.append(
        scaled_data[i-window_size:i]
    )

    y.append(
        scaled_data[i]
    )

X = np.array(X)
y = np.array(y)

print("X Shape:", X.shape)

# BiLSTM Model
model = Sequential()

model.add(
    Bidirectional(
        LSTM(
            units=50,
            return_sequences=False
        ),
        input_shape=(window_size,1)
    )
)

model.add(Dense(25))

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()

model.fit(
    X,
    y,
    epochs=5,
    batch_size=32,
    validation_split=0.2
)

model.save(
    "models/bilstm_weather.keras"
)

print("Model Saved Successfully")