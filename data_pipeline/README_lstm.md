# Temporal Modeling & Head Pose (Member 3)

Classifies a 3-second window of driver face signals as **alert (0)** or **drowsy (1)** with an LSTM,
and estimates head pose (pitch / yaw / roll) from MediaPipe landmarks.

## Files
| File | What it does |
|---|---|
| `head_pose.py` | Pitch / yaw / roll from 6 face landmarks (`cv2.solvePnP`). Run it directly for a webcam test. |
| `build_lstm_data.py` | Builds sliding windows + labels from Member 1's per-video feature CSVs and `video_splits.csv`. |
| `train_lstm.py` | Trains / evaluates the LSTM. Optional 2nd argument selects feature columns (used for the ablation below). |
| `predict_lstm.py` | Inference helper for the real-time pipeline: `predict_window(window) -> (label, prob_drowsy)`. |
| `nodding.py` | Rule-based head-nodding detector from the pitch signal. |
| `build_sequences.py` | Small test tool: turns a single video into features + windows (not part of the final pipeline). |

## Input data
- Feature CSVs from `extract_frames.py` (Member 1): one row per **5th frame** of each NITYMED video (25 fps → **5 rows/s**), with EAR, MAR and 6 landmark coordinates.
- Splits from `video_splits.csv`, **by video**: Yawning 60 / 13 / 14 (train / val / test), Microsleep 13 / 3 / 3. The 20 excluded Yawning videos (not exactly 3 detected yawns) are not used.
- Frame size is assumed to be 1280×720 (HDTV720) when computing head pose from the CSV coordinates.

## Feature vector (per time step)
`[ear, mar, pitch, yaw, roll]`  (columns 0–4).
Missing-face rows are filled with the nearest valid row (forward / backward fill).

## Windows
- Window length `T = 15` rows (**3 s**), stride 3 rows (0.6 s).
- Window label: **drowsy** if ≥ 50 % of its rows are drowsy, **alert** if ≥ 80 % of its rows are alert, otherwise the window is dropped.

| Split | Windows | Drowsy | Alert |
|---|---|---|---|
| Train | 2,989 | 1,144 | 1,845 |
| Val | 462 | 227 | 235 |
| Test | 675 | 286 | 389 |

## Labels (rule-based, not manually annotated)
- **Yawning videos:** `labeling.py` (Member 1): yawn = MAR > 0.25 for ≥ 1.5 s; alert rows are ≥ 2 s away from any yawn.
- **Microsleep videos:** provisional eye-closure rule (`label_eye_closure`): EAR (3-row median) < 0.15 for ≥ 1 s = drowsy; alert rows are ≥ 2 s away from any closure with EAR ≥ 0.15. **This definition still has to be agreed with the team.**

## Model
`LSTM(64) → Dropout(0.3) → Dense(32, ReLU) → Dense(1, sigmoid)`.
Adam, binary cross-entropy, class weights, batch 32, up to 40 epochs, EarlyStopping (patience 5 on val loss, best weights restored).
Features are standardized with the **mean / std of the training set only**.

## Results (test set: 675 windows from 17 unseen videos)
| Experiment | Features | Accuracy | Drowsy recall | Alert recall | Missed drowsy | False alarms |
|---|---|---|---|---|---|---|
| 1 | ear, mar, pitch, yaw, roll | **98.52 %** | 1.00 | 0.98 | 1 | 9 |
| 2 | ear, pitch, yaw, roll (no MAR) | 79.56 % | 0.84 | 0.76 | 46 | 92 |
| 3 | pitch, yaw, roll (head only) | 61.33 % | 0.83 | 0.46 | 49 | 212 |
| – | Majority-class baseline (always "alert") | 57.6 % | 0 | 1 | 286 | 0 |

Experiment 1 confusion matrix (rows = true, cols = predicted):

|  | alert | drowsy |
|---|---|---|
| **alert** | 380 | 9 |
| **drowsy** | 1 | 285 |

### How to read these numbers
- The labels are **derived from MAR (yawns) and EAR (eye closure)**. Experiment 1 receives exactly those signals, so its 98.5 % mostly shows that the LSTM learned the labeling rules. It should **not** be presented as proof that the model understands drowsiness.
- Removing MAR drops accuracy to 79.6 %; EAR is still an input in experiment 2 and still leaks the Microsleep labels.
- Head pose alone is only slightly better than the majority baseline: NITYMED labels are not based on head movement, so this dataset cannot measure how useful head pose is.

## Head pose and nodding
- Pitch is **positive when the head moves down**. Angles are wrapped to [-90°, 90°] to remove solvePnP flips. A webcam check with the head upright gave values within about ±15°.
- Uses a generic 3D face model and an approximate camera matrix (focal length = image width), so angles are approximate.
- `nodding.py`: head is "nodding" when pitch stays ≥ 15° above its baseline for ≥ 1 s. Thresholds are provisional and the rule was only tested on synthetic values, not on real driving data. It is **not** an input to the LSTM.

## Limitations
- Labels are rule-based thresholds, not manual annotation; the Microsleep eye-closure rule is provisional (with EAR < 0.15 for ≥ 1 s, long closures also appear in 52 of the 107 Yawning videos, so the threshold does not separate the two classes cleanly).
- Only 17 test videos; the split is by video, not by driver (about 21 drivers), so results may be optimistic.
- Only 19 Microsleep videos are available.
- The CNN outputs (eye open probability, yawn probability) are **not** used yet: EAR and MAR come directly from the landmarks. Feeding the CNN outputs into the LSTM is future work.
- Not yet evaluated in real time on a webcam.

## Reproduce
```
python data_pipeline/build_lstm_data.py <features dir> <handoff/video_splits.csv> lstm_out
python data_pipeline/train_lstm.py lstm_out 0,1,2,3,4      # experiment 1
python data_pipeline/train_lstm.py lstm_out 0,2,3,4        # experiment 2
python data_pipeline/train_lstm.py lstm_out 2,3,4          # experiment 3
```
Feature CSVs, windows (`lstm_out/`) and trained models (`*.keras`, `lstm_scaler*.npz`) are **not committed** (NITYMED licence CC BY-ND 4.0 and `.gitignore`); trained files are shared outside the repo.

## Use in real time (Member 4)
```python
from predict_lstm import predict_window     # needs lstm_drowsiness_0_1_2_3_4.keras + lstm_scaler_0_1_2_3_4.npz
label, p = predict_window(window)           # window: (15, 5) = [ear, mar, pitch, yaw, roll]
```
- Sample the camera at **5 samples per second** (one every 0.2 s) and keep the last 15 samples.
- EAR / MAR come from `face_utils.py`; pitch / yaw / roll from `head_pose.head_pose(pts, frame.shape)`.
- Decision threshold 0.5 (can be tuned without retraining).
- Expect a few TensorFlow info/warning lines at start-up; they are harmless.