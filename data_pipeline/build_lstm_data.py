import os, sys
import numpy as np, pandas as pd
from face_utils import HEAD_POSE_IDS
from head_pose import head_pose_from_points
from labeling import label_frames

FRAME_SHAPE = (720, 1280)   # HDTV720 (ارتفاع, عرض) - تأكدي من أبعاد الفيديو
RATE = 5                    # 25 fps / step 5
T = 15                      # 15 صف = 3 ثواني
STRIDE = 3


def df_to_features(df):
    """يرجع (عدد الصفوف, 5) = [ear, mar, pitch, yaw, roll]."""
    feats = np.full((len(df), 5), np.nan, dtype="float32")
    for i, row in df.iterrows():
        if not row["face"]:
            continue
        pts = [(row[f"x{k}"], row[f"y{k}"]) for k in HEAD_POSE_IDS]
        a = head_pose_from_points(pts, FRAME_SHAPE)
        if a is not None:
            feats[i] = [row["ear"], row["mar"], *a]
    feats = pd.DataFrame(feats).ffill().bfill().fillna(0).values
    return feats.astype("float32")


def window_label(l):
    """1 = تثاؤب، 0 = عادي، -1 = تجاهل (مؤقتاً: الحدود قابلة للتعديل)."""
    if (l == 1).mean() >= 0.5:
        return 1
    if (l == 0).mean() >= 0.8:
        return 0
    return -1


def build_split(feat_dir, videos):
    X, y, g = [], [], []
    for name in videos:
        p = os.path.join(feat_dir, name[:-4] + ".csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        if "mar" not in df.columns:
            continue
        lab, _ = label_frames(df, neg_ratio=1.0, rate=RATE)
        feats = df_to_features(df)
        for s in range(0, len(df) - T + 1, STRIDE):
            l = window_label(lab[s:s + T])
            if l == -1:
                continue
            X.append(feats[s:s + T]); y.append(l); g.append(name)
    return np.array(X, "float32"), np.array(y, "int64"), np.array(g)


if __name__ == "__main__":
    feat_dir, lab_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    for split in ["train", "val", "test"]:
        vids = pd.read_csv(f"{lab_dir}/mouth_{split}.csv").video.unique()
        X, y, g = build_split(feat_dir, vids)
        np.savez(f"{out}/lstm_{split}.npz", X=X, y=y, g=g)
        print(split, X.shape, "drowsy:", int(y.sum()), "alert:", int((y == 0).sum()))