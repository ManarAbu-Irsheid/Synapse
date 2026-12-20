# Real-Time Integration (Member 4)

Runs the whole system live: webcam -> MediaPipe -> eye/mouth CNNs -> temporal rules -> alert.

## Setup
Unzip this folder into the repo root, next to `data_pipeline/` and `models/`:

```
Synapse/
  data_pipeline/   (Member 1)
  models/          (Member 2: eye_cnn/eye_cnn_baseline.keras, mouth_cnn/mouth_cnn_tuned.keras)
  realtime/        (this folder)
```
Member 3 (Nour) files:
- `head_pose.py`: a copy is included in `realtime/` and used only if `data_pipeline/` has no `head_pose.py` of its own
- `lstm_drowsiness.keras` + `lstm_scaler.npz` -> put in `models/lstm/` (the trained model file was NOT in her zip yet)
Without them the system still runs (head pose off / LSTM off), it prints which part is missing.
```
pip install -r requirements.txt
pip install pygame          # optional, best alarm backend on every OS
python realtime/main.py
```
First run downloads `face_landmarker.task` (internet needed once, done by `face_utils.py`).

Options: `--source clip.mp4` (test on a video), `--no-sound`, `--no-cnn` (EAR/MAR only),
`--eye-mode cnn|ear|either`, `--no-mouth-cnn` (yawn from MAR only), `--no-lstm`, `--profile` (ms per stage every 3 s). Keys: `q` quit, `m` mute, `r` redo the head-position calibration.

## Files
| File | Role |
|---|---|
| `main.py` | camera thread, MediaPipe, CNN calls, overlay, alarm control |
| `drowsiness.py` | temporal rules -> OK / WARNING / ALERT (pure Python, tested) |
| `temporal.py` | Member 3 glue: head-pose baseline, 5 Hz feature window, LSTM wrapper, background predictor |
| `predictors.py` | wrappers for Member 2's models (uses Member 1's `preprocess_*`) |
| `alert.py` | siren generated in memory (pygame / winsound / terminal bell) |
| `config.py` | every threshold in one place |
| `tests/test_logic.py` | 11 simulated-timeline tests: `python realtime/tests/test_logic.py` |
| `tests/test_temporal.py` | window / baseline / LSTM-loading tests (dummy LSTM): `python realtime/tests/test_temporal.py` |
| `tests/bench_models.py` | times both CNNs on your machine (diagnoses slow calls) |

## Decision rules (all in seconds, so FPS does not change behaviour)
| Level | Triggers |
|---|---|
| ALERT (sound) | eyes closed >= 1.5 s, yawn >= 1 s, PERCLOS >= 30 % over 30 s, face missing >= 3 s, head nodding (>= 20 deg down for 1.5 s) |
| WARNING (visual) | eyes closed >= 0.8 s, PERCLOS >= 15 %, 3 yawns in 5 min, smoothed LSTM >= 0.7 |

`yawn_triggers_alert = False` in `config.py` turns the yawn siren back into an orange warning.
A yawn needs CNN `p_yawn >= 0.5` AND `MAR >= 0.25` for >= 1 s (the CNN was never tested on talking).
Alert stays on for at least 2 s to avoid flicker.

## FPS optimisation already included
- Webcam is read in a background thread (always the newest frame).
- CNNs run in a background thread (`InferenceWorker`): the camera loop never waits for TensorFlow.
  A result older than `cnn_max_age_s` (0.7 s) is ignored, so a stalled model cannot leave an old decision in force.
- Both eyes go in one batch; the models are warmed up at start-up (prints the warm-up time).
- Mouth CNN is skipped while MAR < 0.15 (mouth nearly closed).
- Measured on a CPU: eye CNN ~17 ms, mouth CNN ~27 ms per call.

## Member 3 integration
- **Head pose** (`head_pose.py`): computed on every frame. The first 5 s with a face are the baseline
  ("looking straight ahead", the webcam is never exactly at eye level); then
  `down = pitch - baseline`. The overlay shows `head: down +12.0 (P .. Y .. R ..)`; press `r` to recalibrate.
  Sign convention: positive pitch = head DOWN. This was derived from her 3D model on synthetic projections;
  **check it on the real camera** (nod down: "down" must become positive; if it goes negative set `nod_sign = -1`).
- **LSTM**: one row `[ear, mar, pitch, yaw, roll]` every 0.2 s (5 Hz, like the 25 fps / step 5 training data),
  window of 15 rows (3 s), scaled with her `mean/std`, run in a background thread, last 5 outputs averaged.
  A smoothed probability >= 0.7 gives a WARNING (not a siren) because her "drowsy" label also covers yawns,
  which the rules already treat as a warning. Set `lstm_triggers_alert = True` to make it sound the alarm.

### Things to tell Member 3
1. `models/lstm/lstm_drowsiness.keras` is missing from her zip: only `lstm_scaler.npz` was there.
2. `predict_lstm.py` reads `scaler["scale"]` but `train_lstm.py` saves `"std"` -> KeyError.
   (`temporal.py` accepts both.)
3. The labels are computed from EAR / MAR (EAR < 0.15 for >= 1 s, MAR > 0.25 for >= 1.5 s) and EAR / MAR are
   also input features, so a high test accuracy is partly the model re-learning the labeling rule.
   Say so in the report; it is not independent evidence. Pitch / yaw / roll can only help if the data shows it.
4. Her scaler has yaw mean -19.8 (std 24): the training videos were not frontal, a webcam is. Yaw may be a nuisance
   feature in real time; try the LSTM without it or watch the output when you turn your head.

## Not verified yet (needs a real webcam)
- Eye CNN accuracy on a normal webcam: it was trained on MRL infrared crops.
  If it misses closures, use `--eye-mode either` or `ear`, or tune `eye_open_threshold` (e.g. 0.6-0.75).
- Thresholds (`ear_closed_threshold`, PERCLOS levels) are reasonable defaults, not tuned on real drivers.

## Finding for Member 2 (mouth model)
`mouth_cnn_tuned.keras` contains RandomFlip / RandomBrightness / RandomContrast layers. When the saved model is
called (also with `model.predict`), the same image gives a different `p_yawn` on every call (spread up to ~0.07 on a
test batch), so those layers are not inactive at inference in our environment. `predictors.py` rebuilds the same
network without them (same weights) for real-time use. Please re-run the test-set evaluation with that slim model
to confirm the accuracy in the README still holds.
