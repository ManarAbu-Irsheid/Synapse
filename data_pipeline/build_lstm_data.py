"""يبني نوافذ الـ LSTM من ملفات handoff تبع Manar.

الاستخدام:
  python data_pipeline/build_lstm_data.py <مجلد features> <ملف video_splits.csv> <مجلد المخرجات>

المخرجات: lstm_train.npz / lstm_val.npz / lstm_test.npz  (X, y, g)
  X: (عدد النوافذ, T, 5)  = [ear, mar, pitch, yaw, roll]
  y: 1 = drowsy ، 0 = alert
  g: اسم الفيديو (للتأكد إنه ما في فيديو مكرر بين الأقسام)
"""
import os, sys
import numpy as np, pandas as pd
from face_utils import HEAD_POSE_IDS
from head_pose import head_pose_from_points
from labeling import label_frames

FRAME_SHAPE = (720, 1280)   # (ارتفاع, عرض) لفيديوهات HDTV720
RATE = 5                    # 25 fps / step 5 = 5 صفوف بالثانية
T = 15                      # 15 صف = 3 ثواني
STRIDE = 3

# ---- تعريف مؤقت لنعاس العين (Microsleep): لازم الفريق يوافق عليه ----
EAR_THR = 0.15              # EAR أقل من هالقيمة = عين مسكرة
CLOSE_MIN_S = 1.0           # إغلاق متواصل >= ثانية = علامة نعاس
CLEAR_MARGIN_S = 2.0        # البعد عن أي إغلاق عشان الصف يعتبر alert


def df_to_features(df):
    """(عدد الصفوف, 5) = [ear, mar, pitch, yaw, roll]."""
    feats = np.full((len(df), 5), np.nan, dtype="float32")
    for i, row in enumerate(df.itertuples(index=False)):
        if not row.face:
            continue
        r = row._asdict()
        pts = [(r[f"x{k}"], r[f"y{k}"]) for k in HEAD_POSE_IDS]
        a = head_pose_from_points(pts, FRAME_SHAPE)
        if a is not None:
            feats[i] = [r["ear"], r["mar"], *a]
    feats = pd.DataFrame(feats).ffill().bfill().fillna(0).values
    return feats.astype("float32")


def label_eye_closure(df):
    """labels لنعاس العين من EAR. 1 = إغلاق طويل، 0 = بعيد عنه وعينه مفتوحة، -1 = تجاهل."""
    ear = df.ear.rolling(3, center=True, min_periods=1).median().values
    face = df.face.values.astype(bool)
    closed = (np.nan_to_num(ear, nan=1.0) < EAR_THR) & face

    segs, i = [], 0
    while i < len(closed):
        if closed[i]:
            j = i
            while j < len(closed) and closed[j]:
                j += 1
            if (j - i) / RATE >= CLOSE_MIN_S:
                segs.append((i, j))
            i = j
        else:
            i += 1

    lab = np.full(len(df), -1)
    idx = np.arange(len(df))
    dist = np.full(len(df), np.inf)
    for a, b in segs:
        lab[a:b] = 1
        d = np.where(idx < a, a - idx, np.where(idx >= b, idx - b + 1, 0))
        dist = np.minimum(dist, d)
    neg = face & (dist > CLEAR_MARGIN_S * RATE) & (np.nan_to_num(ear, nan=0.0) >= EAR_THR)
    lab[neg & (lab != 1)] = 0
    return lab, segs


def window_label(l):
    """1 = drowsy ، 0 = alert ، -1 = تجاهل (النسب قابلة للتعديل)."""
    if (l == 1).mean() >= 0.5:
        return 1
    if (l == 0).mean() >= 0.8:
        return 0
    return -1


def video_labels(df, cls):
    """label لكل صف: تثاؤب (من MAR) للـ Yawning ، وإغلاق عين (من EAR) للـ Microsleep."""
    if cls == "Yawning":
        lab, _ = label_frames(df, neg_ratio=1.0, rate=RATE)
    else:
        lab, _ = label_eye_closure(df)
    return lab


def build_split(feat_dir, rows):
    X, y, g = [], [], []
    for r in rows.itertuples(index=False):
        p = os.path.join(feat_dir, r.video[:-4] + ".csv")
        if not os.path.exists(p):
            print("مفقود:", r.video)
            continue
        df = pd.read_csv(p)
        if "mar" not in df.columns:          # ما انلقى وجه أبداً
            continue
        lab = video_labels(df, r.cls)
        feats = df_to_features(df)
        for s in range(0, len(df) - T + 1, STRIDE):
            l = window_label(lab[s:s + T])
            if l == -1:
                continue
            X.append(feats[s:s + T]); y.append(l); g.append(r.video)
    return np.array(X, "float32"), np.array(y, "int64"), np.array(g)


if __name__ == "__main__":
    feat_dir, splits_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    sp = pd.read_csv(splits_csv)
    sp = sp[sp.split != "excluded"]          # الفيديوهات المستبعدة ما بنستخدمها

    seen = {}
    for split in ["train", "val", "test"]:
        part = sp[sp.split == split]
        X, y, g = build_split(feat_dir, part)
        np.savez(f"{out}/lstm_{split}.npz", X=X, y=y, g=g)
        seen[split] = set(g)
        for cls in ["Yawning", "Microsleep"]:
            vids = set(part[part.cls == cls].video)
            m = np.isin(g, list(vids))
            print(f"{split:5s} {cls:10s} فيديوهات={len(vids):3d} نوافذ={int(m.sum()):5d} "
                  f"drowsy={int(y[m].sum()):5d} alert={int((y[m] == 0).sum()):5d}")
        print(f"{split:5s} المجموع X={X.shape}  drowsy={int(y.sum())}  alert={int((y == 0).sum())}\n")

    assert not seen["train"] & seen["val"] and not seen["train"] & seen["test"] \
        and not seen["val"] & seen["test"], "في فيديو مكرر بين الأقسام!"
    print("تمام: ما في فيديو مكرر بين الأقسام")