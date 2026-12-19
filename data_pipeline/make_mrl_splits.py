"""Rebuild the MRL Eye train/val/test split, grouped by subject (seed 42).
Usage: python make_mrl_splits.py --out <dir>
Compares the result with the committed splits/ folder when it exists."""
import os, re, glob, argparse
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = "/kaggle/input/datasets/imadeddinedjerarda/mrl-eye-dataset/mrleyedataset"
HERE = os.path.dirname(os.path.abspath(__file__))

def label_of(path):
    d = os.path.basename(os.path.dirname(path)).lower()
    return 0 if "close" in d else 1 if "open" in d else None   # 0 closed, 1 open

def subject_of(path):
    m = re.match(r"(s\d+)_", os.path.basename(path))
    return m.group(1) if m else None

def build(root, out, seed=42):
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame({"path": sorted(glob.glob(root + "/**/*.png", recursive=True))})
    df["label"] = df.path.map(label_of)
    df["subject"] = df.path.map(subject_of)
    df = df.dropna(subset=["label", "subject"]).astype({"label": int}).reset_index(drop=True)
    print("صور:", len(df), "| أشخاص:", df.subject.nunique(), "|", df.label.value_counts().to_dict())

    g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, tmp = next(g1.split(df, groups=df.subject))
    train, temp = df.iloc[tr], df.iloc[tmp].reset_index(drop=True)
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va, te = next(g2.split(temp, groups=temp.subject))
    parts = {"train": train, "val": temp.iloc[va], "test": temp.iloc[te]}

    for name, part in parts.items():
        part.to_csv(f"{out}/mrl_{name}.csv", index=False)
        print(f"{name:5s} | أشخاص: {part.subject.nunique():3d} | صور: {len(part):6d} | {part.label.value_counts().to_dict()}")
        old_csv = f"{HERE}/splits/mrl_{name}.csv"
        if os.path.exists(old_csv):
            same = set(pd.read_csv(old_csv).subject) == set(part.subject)
            print("      نفس الأشخاص كالتقسيم المرفوع؟", same)
    assert not set(parts["train"].subject) & set(parts["val"].subject)
    assert not set(parts["train"].subject) & set(parts["test"].subject)
    assert not set(parts["val"].subject) & set(parts["test"].subject)
    print("تمام: ما في تداخل أشخاص بين الأقسام")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default="/kaggle/working/mrl_splits_check")
    a = ap.parse_args()
    build(a.root, a.out)
