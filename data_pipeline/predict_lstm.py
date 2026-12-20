"""استخدام الموديل (لعضو 4). المدخل: نافذة (15, 5) = [ear, mar, pitch, yaw, roll]
بمعدل 5 عيّنات بالثانية (عيّنة كل 0.2 ثانية)."""
import os
import numpy as np
from tensorflow import keras

BASE = os.path.dirname(os.path.abspath(__file__))   # مجلد هالملف نفسه
TAG = "0_1_2_3_4"    # غيّريها إذا اخترتوا موديل بأعمدة ثانية (مثلاً 0_2_3_4)
model = keras.models.load_model(os.path.join(BASE, f"lstm_drowsiness_{TAG}.keras"))
scaler = np.load(os.path.join(BASE, f"lstm_scaler_{TAG}.npz"))
COLS = scaler["cols"].tolist()


def predict_window(window_15x5: np.ndarray):
    """يرجع (label, prob_drowsy)."""
    x = np.asarray(window_15x5, dtype=np.float32)[:, COLS]          # (15, عدد الأعمدة)
    x = (x - scaler["mean"]) / np.where(scaler["std"] == 0, 1.0, scaler["std"])
    prob = float(model.predict(x[None].astype(np.float32), verbose=0)[0][0])
    return ("drowsy" if prob >= 0.5 else "alert"), prob