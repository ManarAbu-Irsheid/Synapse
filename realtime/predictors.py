"""Wrappers around Member 2's Keras models.

Preprocessing is imported from Member 1's face_utils so training and real-time
use exactly the same code (grayscale 64x64 for eyes, RGB 96x96 for mouth, /255).
If TensorFlow or a model file is missing the wrapper reports available=False and
main.py falls back to EAR / MAR, so the system still runs.
"""
import threading
import time
from pathlib import Path

import numpy as np

from face_utils import preprocess_eye, preprocess_mouth


def _load(path, name):
    try:
        from tensorflow import keras
    except ImportError:
        print(f"[warn] TensorFlow not installed -> {name} CNN disabled")
        return None
    if not Path(path).exists():
        print(f"[warn] {name} model not found at {path} -> {name} CNN disabled")
        return None
    try:
        return keras.models.load_model(str(path), compile=False)
    except Exception as e:  # corrupt file, version mismatch ...
        print(f"[warn] could not load {name} model: {e}")
        return None


_AUGMENT_LAYERS = ("RandomFlip", "RandomBrightness", "RandomContrast")
SLOW_CALL_S = 1.0          # a CNN call slower than this (after warm-up) is unusable in real time


def _strip_augmentation(model):
    """The saved mouth model contains random flip / brightness / contrast layers.
    Inside the full model they stay ACTIVE at inference (same image -> different output on every
    call, verified), and they cost time. Rebuild the same network without them, sharing the
    same weights. Returns (model, number_of_removed_layers)."""
    try:
        from tensorflow import keras
        keep = [l for l in model.layers
                if l.__class__.__name__ not in _AUGMENT_LAYERS + ("InputLayer",)]
        removed = len(model.layers) - 1 - len(keep)
        if removed <= 0:
            return model, 0
        slim = keras.Sequential([keras.Input(shape=model.input_shape[1:])] + keep)
        return slim, removed
    except Exception as e:
        print(f"[warn] could not strip augmentation layers ({e}); using the model as saved")
        return model, 0


class EyeClassifier:
    """p_open in [0, 1]  (0 = closed, 1 = open)."""

    def __init__(self, path):
        self.model = _load(path, "eye")
        if self.model is not None:
            self._warmup()

    def _warmup(self):
        """Run the REAL code path (random image, 1 and 2 eyes) so nothing is lazily built later."""
        img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        for _ in range(3):
            self.predict_p_open(img, None)
            self.predict_p_open(img, img)
        print(f"[info] eye CNN warm-up: {time.perf_counter() - t0:.1f}s")

    @property
    def available(self):
        return self.model is not None

    def predict_p_open(self, left_roi, right_roi):
        rois = [r for r in (left_roi, right_roi) if r is not None]
        if self.model is None or not rois:
            return None
        batch = np.stack([preprocess_eye(r) for r in rois])      # both eyes in ONE call
        return float(np.mean(self.model(batch, training=False).numpy()))


class MouthClassifier:
    """p_yawn in [0, 1]  (0 = normal, 1 = yawn)."""

    def __init__(self, path):
        self.model = _load(path, "mouth")
        self.disabled = False
        if self.model is not None:
            self.model, removed = _strip_augmentation(self.model)
            print(f"[info] mouth CNN: removed {removed} inference-time augmentation layers")
            self._warmup()

    def _warmup(self):
        """Real code path, timed. If a call is still very slow after the first one, switch the
        mouth CNN off (the system then uses MAR only) instead of freezing the yawn detection."""
        img = np.random.default_rng(0).integers(0, 255, (96, 96, 3), dtype=np.uint8)
        for i in range(3):
            t0 = time.perf_counter()
            self.predict_p_yawn(img)
            dt = time.perf_counter() - t0
            print(f"[info] mouth CNN warm-up call {i + 1}: {dt * 1000:.0f} ms")
            if i >= 1 and dt > SLOW_CALL_S:
                self.disabled = True
                print(f"[warn] mouth CNN is too slow on this machine ({dt:.1f} s/call) "
                      f"-> yawn detection will use MAR only")
                break

    @property
    def available(self):
        return self.model is not None and not self.disabled

    def predict_p_yawn(self, mouth_roi):
        if self.model is None or mouth_roi is None:
            return None
        x = preprocess_mouth(mouth_roi)[None]
        return float(self.model(x, training=False).numpy()[0, 0])


class InferenceWorker:
    """Runs the CNNs in a background thread so the camera/display loop never waits for TensorFlow.

    The main loop calls submit() every frame (ignored while the worker is busy) and latest()
    to read the newest result. A result older than max_age is reported as None, so a stalled
    model can never leave an old decision in force.
    """

    def __init__(self, eye_clf=None, mouth_clf=None, prof=None):
        self.eye, self.mouth, self.prof = eye_clf, mouth_clf, prof
        self._cv = threading.Condition()
        self._job = None
        self._busy = False
        self._stop = False
        self._lock = threading.Lock()
        self._p_open = self._p_yawn = None
        self._t_open = self._t_yawn = 0.0
        self._warned = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, left, right, mouth, run_mouth):
        with self._cv:
            if self._job is not None or self._busy:
                return False                     # still working on the previous frame: drop this one
            self._job = (left, right, mouth, run_mouth)
            self._cv.notify()
            return True

    def latest(self, max_age):
        now = time.monotonic()
        with self._lock:
            p_open = self._p_open if now - self._t_open <= max_age else None
            p_yawn = self._p_yawn if now - self._t_yawn <= max_age else None
        return p_open, p_yawn

    def _run(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                left, right, mouth, run_mouth = self._job
                self._job = None
                self._busy = True
            try:
                if self.eye is not None and self.eye.available:
                    t0 = time.perf_counter()
                    p = self.eye.predict_p_open(left, right)
                    self._add("eye_cnn", time.perf_counter() - t0)
                    with self._lock:
                        self._p_open, self._t_open = p, time.monotonic()
                if self.mouth is not None and self.mouth.available:
                    if run_mouth:
                        t0 = time.perf_counter()
                        p = self.mouth.predict_p_yawn(mouth)
                        self._add("mouth_cnn", time.perf_counter() - t0)
                    else:
                        p = 0.0                  # mouth nearly closed: no yawn, skip the CNN
                    with self._lock:
                        self._p_yawn, self._t_yawn = p, time.monotonic()
            except Exception as e:               # never kill the thread
                if not self._warned:
                    print(f"[warn] CNN worker error: {e}")
                    self._warned = True
            finally:
                self._busy = False

    def _add(self, name, dt):
        if self.prof is not None:
            self.prof.add(name, dt)

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify()
