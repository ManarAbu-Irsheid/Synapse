"""تدريب الـ LSTM.

الاستخدام:
  python data_pipeline/train_lstm.py                      # داتا وهمية (للتجربة بس)
  python data_pipeline/train_lstm.py <lstm_out>           # كل الـ features
  python data_pipeline/train_lstm.py <lstm_out> 0,2,3,4   # أعمدة محددة (تجارب المقارنة)

الأعمدة: 0=ear  1=mar  2=pitch  3=yaw  4=roll
"""
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report

T = 15   # طول النافذة


def load_split(path):
    d = np.load(path)
    return d["X"], d["y"]


def fit_scaler(X):
    """mean/std من التدريب بس، لكل feature."""
    flat = X.reshape(-1, X.shape[-1])
    return flat.mean(axis=0), flat.std(axis=0) + 1e-6


def apply_scaler(X, mean, std):
    return ((X - mean) / std).astype("float32")


def build_model(n_features):
    m = models.Sequential([
        layers.Input(shape=(T, n_features)),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m


def fake_data(n=600):
    """بيانات وهمية للتأكد إن الكود شغّال فقط."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, T, 5)).astype("float32")
    y = (X[:, :, 1].mean(axis=1) > 0).astype("int64")
    return X, y


if __name__ == "__main__":
    if len(sys.argv) > 1:
        d = sys.argv[1]
        Xtr, ytr = load_split(f"{d}/lstm_train.npz")
        Xva, yva = load_split(f"{d}/lstm_val.npz")
        Xte, yte = load_split(f"{d}/lstm_test.npz")
    else:
        Xtr, ytr = fake_data(600)
        Xva, yva = fake_data(150)
        Xte, yte = fake_data(150)

    cols = [int(c) for c in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2, 3, 4]
    tag = "_".join(map(str, cols))
    Xtr, Xva, Xte = [x[:, :, cols] for x in (Xtr, Xva, Xte)]
    print("الأعمدة المستخدمة:", cols, " شكل التدريب:", Xtr.shape)

    mean, std = fit_scaler(Xtr)
    Xtr, Xva, Xte = [apply_scaler(x, mean, std) for x in (Xtr, Xva, Xte)]

    # نوازن الفئات
    n1 = max(int(ytr.sum()), 1)
    n0 = max(int((ytr == 0).sum()), 1)
    class_w = {0: len(ytr) / (2 * n0), 1: len(ytr) / (2 * n1)}

    model = build_model(len(cols))
    cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)
    model.fit(Xtr, ytr, validation_data=(Xva, yva),
              epochs=40, batch_size=32, class_weight=class_w,
              callbacks=[cb], verbose=2)

    prob = model.predict(Xte, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)
    print(f"\n===== النتيجة (أعمدة {cols}) =====")
    print("Test accuracy:", round(float((pred == yte).mean()), 4))
    print("Confusion matrix (صفوف=الحقيقي، أعمدة=المتوقع):\n", confusion_matrix(yte, pred))
    print(classification_report(yte, pred, target_names=["alert", "drowsy"]))

    model.save(f"lstm_drowsiness_{tag}.keras")
    np.savez(f"lstm_scaler_{tag}.npz", mean=mean, std=std, cols=np.array(cols))
    print(f"saved: lstm_drowsiness_{tag}.keras + lstm_scaler_{tag}.npz")