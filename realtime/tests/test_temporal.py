"""Run:  python realtime/tests/test_temporal.py   (needs TensorFlow for the LSTM part)

Uses a DUMMY LSTM with random weights and Member 3's real architecture, only to prove that the
loading / scaling / windowing code works. It says nothing about the accuracy of her real model.
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from temporal import AsyncPredictor, FeatureWindow, HeadPoseTracker, LSTMPredictor  # noqa: E402


def test_head_pose_baseline():
    hp = HeadPoseTracker(calib_s=5.0, sign=1.0)
    t, devs = 0.0, []
    for _ in range(200):                      # 6.7 s at 30 fps, camera sits 8 deg "off"
        t += 1 / 30
        devs.append(hp.update(t, 8.0))
    assert devs[10] is None and hp.calibrating is False
    assert abs(devs[-1]) < 1e-6               # straight ahead -> deviation 0
    assert abs(hp.update(t + 0.03, 38.0) - 30.0) < 1e-6   # nodding 30 deg down
    hp2 = HeadPoseTracker(5.0, sign=-1.0)
    for i in range(200):
        hp2.update(i / 30, 0.0)
    assert hp2.update(10.0, -25.0) == 25.0    # sign flip works
    hp2.reset()
    assert hp2.calibrating


def test_feature_window_rate_and_ffill():
    fw = FeatureWindow(T=15, rate_hz=5.0)
    rows, t, last_w = 0, 0.0, None
    for i in range(300):                      # 10 s at 30 fps
        t = i / 30
        feats = [0.3, 0.1, 0.0, 1.0, 2.0] if i < 150 else None     # face lost after 5 s
        w = fw.push(t, feats)
        if w is not None:
            rows += 1
            last_w = w
            assert w.shape == (15, 5)
    assert 25 <= rows <= 36, rows             # ~ (10 s * 5 Hz) - 14 warm-up rows
    assert np.allclose(last_w[-1], [0.3, 0.1, 0.0, 1.0, 2.0])        # forward-filled


def test_feature_window_no_burst_after_stall():
    fw = FeatureWindow(T=3, rate_hz=5.0)
    n = sum(fw.push(t, [1, 1, 1, 1, 1]) is not None for t in (0.0, 0.1, 0.2, 5.0, 5.05, 5.2))
    assert n <= 4


def _dummy_model(path):
    from tensorflow import keras
    from tensorflow.keras import layers
    m = keras.Sequential([layers.Input(shape=(15, 5)), layers.LSTM(64), layers.Dropout(0.3),
                          layers.Dense(32, activation="relu"), layers.Dense(1, activation="sigmoid")])
    m.save(path)


def test_lstm_predictor_scaler_keys():
    mean = np.array([0.263, 0.181, 0.326, -19.842, -1.759], "float32")
    std = np.array([0.096, 0.296, 8.711, 24.171, 6.326], "float32")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _dummy_model(d / "m.keras")
        np.savez(d / "s_std.npz", mean=mean, std=std)         # what train_lstm.py really saves
        np.savez(d / "s_scale.npz", mean=mean, scale=std)     # what predict_lstm.py wrongly expects
        a = LSTMPredictor(d / "m.keras", d / "s_std.npz")
        b = LSTMPredictor(d / "m.keras", d / "s_scale.npz")
        assert a.available and b.available
        w = np.random.default_rng(0).normal(size=(15, 5)).astype("float32") * std + mean
        pa, pb = a.predict(w), b.predict(w)
        assert 0.0 <= pa <= 1.0 and abs(pa - pb) < 1e-6
        # scaling is applied: shifting the raw window changes the output
        assert abs(a.predict(w) - a.predict(w + 5 * std)) > 1e-6
        missing = LSTMPredictor(d / "nope.keras", d / "s_std.npz")
        assert not missing.available                         # missing model -> graceful


def test_async_predictor_smoothing_and_staleness():
    ap = AsyncPredictor(lambda x: x, smooth_n=3)
    for v in (0.2, 0.4, 0.9):
        while not ap.submit(v):
            time.sleep(0.005)
        time.sleep(0.05)
    assert abs(ap.latest(1.0) - 0.5) < 1e-9
    time.sleep(0.3)
    assert ap.latest(0.1) is None                             # stale -> None
    ap.close()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(tests)} tests passed")
