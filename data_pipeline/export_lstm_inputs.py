"""Small tables for the LSTM (numbers only, no images or videos):
video_splits.csv (video, cls, n_yawn_segments, split) and yawn_segments.csv.
Needs <out>/features, <out>/labels/mouth_{train,val,test}.csv and <out>/labels/microsleep_splits.csv.
Assumes 25 fps and 5 rows per second (step 5)."""
import os, glob, argparse
import pandas as pd
from labeling import label_frames

def main(out):
    lab, feat, dst = f"{out}/labels", f"{out}/features", f"{out}/handoff"
    os.makedirs(dst, exist_ok=True)
    split_of = {}
    for s in ("train", "val", "test"):
        for v in pd.read_csv(f"{lab}/mouth_{s}.csv").video.unique():
            split_of[v] = s
    ms = pd.read_csv(f"{lab}/microsleep_splits.csv")
    split_of.update(dict(zip(ms.video, ms.split)))

    rows, segs_out = [], []
    for f in sorted(glob.glob(feat + "/*.csv")):
        df = pd.read_csv(f)
        name, cls = df.video[0], df.cls[0]
        segs = label_frames(df, neg_ratio=1.0, rate=5)[1] if "mar" in df.columns else []
        for a, b in segs:
            s, e = int(df.frame.iloc[a]), int(df.frame.iloc[b - 1])
            segs_out.append({"video": name, "start_frame": s, "end_frame": e,
                             "start_s": s / 25, "end_s": e / 25})
        default = "excluded" if cls == "Yawning" else "unassigned"
        rows.append({"video": name, "cls": cls, "n_yawn_segments": len(segs),
                     "split": split_of.get(name, default)})
    vs = pd.DataFrame(rows)
    vs.to_csv(f"{dst}/video_splits.csv", index=False)
    pd.DataFrame(segs_out).to_csv(f"{dst}/yawn_segments.csv", index=False)
    print(vs.groupby(["cls", "split"]).size())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/nitymed_out")
    main(ap.parse_args().out)
