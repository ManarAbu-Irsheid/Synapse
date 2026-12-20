"""Times the two CNNs on THIS machine, to find out why a call is slow.

    python realtime/tests/bench_models.py

Prints the library versions and the time of 4 consecutive calls for each variant.
(If the machine is very slow the whole script can take 1-2 minutes: let it finish.)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import Config  # noqa: E402

import tensorflow as tf    # noqa: E402
from tensorflow import keras  # noqa: E402

cfg = Config()
print(f"python {sys.version.split()[0]} | tensorflow {tf.__version__} | keras {keras.__version__}")
print("CPU threads (intra/inter):", tf.config.threading.get_intra_op_parallelism_threads(),
      "/", tf.config.threading.get_inter_op_parallelism_threads())
print("GPUs:", tf.config.list_physical_devices("GPU"), "\n")


def bench(label, fn, n=4):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"{label:38s}", " ".join(f"{t:8.0f}" for t in times), " ms")


print(f"{'variant':38s}", " ".join(f"{'call ' + str(i + 1):>8s}" for i in range(4)))
rng = np.random.default_rng(0)

# ---- eye ----
eye = keras.models.load_model(str(cfg.eye_model_path), compile=False)
xe = rng.random((2, 64, 64, 1)).astype("float32")
bench("eye   model(x, training=False)", lambda: eye(xe, training=False).numpy())

# ---- mouth ----
mouth = keras.models.load_model(str(cfg.mouth_model_path), compile=False)
xm = rng.random((1, 96, 96, 3)).astype("float32")
bench("mouth full model(x, training=False)", lambda: mouth(xm, training=False).numpy())

skip = ("InputLayer", "RandomFlip", "RandomBrightness", "RandomContrast")
slim = keras.Sequential([keras.Input((96, 96, 3))] + [l for l in mouth.layers
                                                      if l.__class__.__name__ not in skip])
bench("mouth slim (no augmentation layers)", lambda: slim(xm, training=False).numpy())

fn = tf.function(lambda x: slim(x, training=False),
                 input_signature=[tf.TensorSpec([None, 96, 96, 3], tf.float32)])
bench("mouth slim + tf.function", lambda: fn(xm).numpy())

a = [float(mouth(xm, training=False).numpy()[0, 0]) for _ in range(3)]
b = [float(slim(xm, training=False).numpy()[0, 0]) for _ in range(3)]
print("\nsame image, 3 calls, full model:", np.round(a, 4), "<- should be identical")
print("same image, 3 calls, slim model:", np.round(b, 4))
