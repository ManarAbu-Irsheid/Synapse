import cv2
import numpy as np
from face_utils import process_video
from head_pose import head_pose

N_FEATURES = 5   # [ear, mar, pitch, yaw, roll]


def video_to_features(path, step=1):
    """يحوّل فيديو لمصفوفة (عدد الفريمات, 5)."""
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    rows, last = [], None
    for i, res in process_video(path, step=step):
        row = None
        if res is not None:
            a = head_pose(res["pts"], (h, w))
            if a is not None:
                p, y, r = a
                row = [res["ear"], res["mar"], p, y, r]
        if row is None:          # ما في وجه: نكرر آخر قيمة
            row = last if last is not None else [0.0] * N_FEATURES
        rows.append(row)
        last = row
    return np.array(rows, dtype="float32")


def make_windows(feats, T=30, stride=5):
    """نوافذ منزلقة: كل نافذة T فريم. الشكل (عدد النوافذ, T, 5)."""
    if len(feats) < T:
        return np.empty((0, T, feats.shape[1]), dtype="float32")
    return np.stack([feats[s:s + T]
                     for s in range(0, len(feats) - T + 1, stride)])


if __name__ == "__main__":
    import sys
    f = video_to_features(sys.argv[1], step=1)
    X = make_windows(f, T=30, stride=5)
    print("features:", f.shape, " windows:", X.shape)
    names = ["ear", "mar", "pitch", "yaw", "roll"]
    for i, n in enumerate(names):
        print(f"{n:6s} min={f[:, i].min():7.2f}  max={f[:, i].max():7.2f}  mean={f[:, i].mean():7.2f}")