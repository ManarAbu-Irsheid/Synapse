"""Member 3 integration: head-pose baseline, 5 Hz feature window, LSTM wrapper.

Training format (Member 3's build_lstm_data.py / train_lstm.py):
  window  = 15 rows x 5 features [ear, mar, pitch, yaw, roll], 5 rows per second (3 s)
  scaler  = (x - mean) / std     (lstm_scaler.npz keys: mean, std)
  output  = probability of "drowsy"
"""
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np


def find_first(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


class HeadPoseTracker:
    """Turns raw pitch into 'degrees the head is down compared with the driver's normal position'.

    The first `calib_s` seconds (face visible) define the baseline, because a webcam is never
    exactly at eye level. Until then update() returns None (nodding is not judged).
    """

    def __init__(self, calib_s=5.0, sign=1.0):
        self.calib_s, self.sign = calib_s, sign
        self.reset()

    def reset(self):
        self._t0, self._samples, self.baseline = None, [], None

    @property
    def calibrating(self):
        return self.baseline is None

    def progress(self, t):
        return 0.0 if self._t0 is None else min(1.0, (t - self._t0) / self.calib_s)

    def update(self, t, pitch):
        if pitch is None:
            return None
        if self.baseline is None:
            if self._t0 is None:
                self._t0 = t
            self._samples.append(pitch)
            if t - self._t0 >= self.calib_s and len(self._samples) >= 10:
                self.baseline = float(np.median(self._samples))
            return None
        return self.sign * (pitch - self.baseline)


class FeatureWindow:
    """Samples [ear, mar, pitch, yaw, roll] at a fixed rate and keeps the last T rows.

    Like the training data, a missing face repeats the last row (forward fill).
    push() is called every frame; it returns a (T, 5) array only when a NEW row was added
    and the window is full, otherwise None.
    """

    def __init__(self, T=15, rate_hz=5.0):
        self.T, self.dt = T, 1.0 / rate_hz
        self._rows = deque(maxlen=T)
        self._next = None
        self._last = None

    def push(self, t, feats):
        if feats is not None:
            self._last = list(feats)
        if self._next is None:
            self._next = t
        if t < self._next:
            return None
        self._next = max(self._next + self.dt, t)       # keep the rate; never burst after a stall
        if self._last is None:
            return None
        self._rows.append(self._last)
        return np.asarray(self._rows, "float32") if len(self._rows) == self.T else None


class LSTMPredictor:
    def __init__(self, model_path, scaler_path):
        self.model = None
        try:
            from tensorflow import keras
            self.model = keras.models.load_model(str(model_path), compile=False)
            d = np.load(str(scaler_path))
            self.mean = d["mean"].astype("float32")
            # Member 3's train_lstm.py saves "std"; her predict_lstm.py wrongly reads "scale"
            self.std = (d["std"] if "std" in d else d["scale"]).astype("float32")
            self.std = np.where(self.std == 0, 1.0, self.std)
            shape = tuple(self.model.input_shape[1:])
            self.T, self.F = shape
            self.predict(np.zeros(shape, "float32") + self.mean)           # warm-up
            print(f"[info] LSTM loaded: input {shape}, scaler OK")
        except Exception as e:
            print(f"[warn] LSTM disabled: {e}")
            self.model = None

    @property
    def available(self):
        return self.model is not None

    def predict(self, window):
        """window (T, F) raw features -> drowsy probability."""
        x = ((np.asarray(window, "float32") - self.mean) / self.std)[None].astype("float32")
        return float(self.model(x, training=False).numpy()[0, 0])


class AsyncPredictor:
    """Runs fn(x) in a background thread. submit() is ignored while busy; latest() returns the
    mean of the last `smooth_n` results that are not older than max_age (else None)."""

    def __init__(self, fn, smooth_n=1):
        self.fn = fn
        self._hist = deque(maxlen=smooth_n)
        self._lock = threading.Lock()
        self._cv = threading.Condition()
        self._job, self._busy, self._stop, self._warned = None, False, False, False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, x):
        with self._cv:
            if self._job is not None or self._busy:
                return False
            self._job = x
            self._cv.notify()
            return True

    def latest(self, max_age):
        now = time.monotonic()
        with self._lock:
            vals = [v for ts, v in self._hist if now - ts <= max_age]
        return float(np.mean(vals)) if vals else None

    def _run(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                x, self._job, self._busy = self._job, None, True
            try:
                v = self.fn(x)
                with self._lock:
                    self._hist.append((time.monotonic(), v))
            except Exception as e:
                if not self._warned:
                    print(f"[warn] background predictor error: {e}")
                    self._warned = True
            finally:
                self._busy = False

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
