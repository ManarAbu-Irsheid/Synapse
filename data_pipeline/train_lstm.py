import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report

T, F = 15, 5   # طول النافذة، عدد الـ features


def load_split(path):
    d = np.load(path)
    return d["X"], d["y"]


def fit_scaler(X):
    """mean/std من التدريب بس، لكل feature."""
    flat = X.reshape(-1, X.shape[-1])
    return flat.mean(axis=0), flat.std(axis=0) + 1e-6


def apply_scaler(X, mean, std):
    return ((X - mean) / std).astype("float32")


def build_model():
    m = models.Sequential([
        layers.Input(shape=(T, F)),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=["accuracy"])
    return m


def fake_data(n=600):
    """بيانات وهمية للتأكد إن الكود شغّال فقط."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, T, F)).astype("float32")
    y = (X[:, :, 1].mean(axis=1) > 0).astype("int64")
    return X, y


if __name__ == "__main__":
    if len(sys.argv) > 1:              # python train_lstm.py مجلد_lstm_out
        d = sys.argv[1]
        Xtr, ytr = load_split(f"{d}/lstm_train.npz")
        Xva, yva = load_split(f"{d}/lstm_val.npz")
        Xte, yte = load_split(f"{d}/lstm_test.npz")
    else:                              # بدون وسيط: بيانات وهمية
        Xtr, ytr = fake_data(600)
        Xva, yva = fake_data(150)
        Xte, yte = fake_data(150)

    mean, std = fit_scaler(Xtr)
    Xtr, Xva, Xte = [apply_scaler(x, mean, std) for x in (Xtr, Xva, Xte)]

    # نوازن الفئات (drowsy أقل من alert غالباً)
    n1 = max(int(ytr.sum()), 1)
    n0 = max(int((ytr == 0).sum()), 1)
    class_w = {0: len(ytr) / (2 * n0), 1: len(ytr) / (2 * n1)}

    model = build_model()
    cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xva, yva),
              epochs=40, batch_size=32, class_weight=class_w,
              callbacks=[cb], verbose=2)

    prob = model.predict(Xte, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)
    print("\nTest accuracy:", float((pred == yte).mean()))
    print("Confusion matrix:\n", confusion_matrix(yte, pred))
    print(classification_report(yte, pred, target_names=["alert", "drowsy"]))

    model.save("lstm_drowsiness.keras")
    np.savez("lstm_scaler.npz", mean=mean, std=std)
    print("saved: lstm_drowsiness.keras + lstm_scaler.npz")