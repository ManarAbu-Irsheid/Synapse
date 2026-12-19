"""Split NITYMED Microsleep videos by video (fixed seed): 3 test, 3 val, rest train."""
import os, glob, random, argparse
import pandas as pd

DEFAULT_ROOT = "/kaggle/input/datasets/nikospetrellis/nitymed/DSM_Dataset-HDTV720"

def split(root, out, seed=42, n_val=3, n_test=3):
    vids = sorted(v for v in glob.glob(root + "/**/*.mp4", recursive=True) if "/Microsleep/" in v)
    random.Random(seed).shuffle(vids)
    parts = {"test": vids[:n_test],
             "val": vids[n_test:n_test + n_val],
             "train": vids[n_test + n_val:]}
    df = pd.DataFrame([{"video": os.path.basename(v), "split": s, "path": v}
                       for s, vs in parts.items() for v in vs])
    os.makedirs(out, exist_ok=True)
    df.to_csv(f"{out}/microsleep_splits.csv", index=False)
    print("عدد الفيديوهات:", len(df), df.split.value_counts().to_dict())
    print(df[["video", "split"]].to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="/kaggle/working/nitymed_out/labels")
    a = ap.parse_args()
    split(a.root, a.out)
