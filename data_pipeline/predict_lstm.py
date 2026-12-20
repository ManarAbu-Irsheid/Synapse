import numpy as np
from tensorflow import keras

model = keras.models.load_model("lstm_drowsiness.keras")
scaler = np.load("lstm_scaler.npz")

def predict_window(window_15x5: np.ndarray):
    # window_15x5 shape: (15, 5)
    x = window_15x5.reshape(1, 15, 5).astype(np.float32)
    mean = scaler["mean"]
    scale = scaler["scale"]
    x_scaled = (x - mean) / np.where(scale == 0, 1.0, scale)
    prob_drowsy = float(model.predict(x_scaled, verbose=0)[0][0])
    label = "drowsy" if prob_drowsy >= 0.5 else "alert"
    return label, prob_drowsy
