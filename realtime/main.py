"""Driver drowsiness detection: real-time pipeline (Member 4).

    python realtime/main.py                    # webcam 0
    python realtime/main.py --source clip.mp4  # test on a video file
    python realtime/main.py --no-sound --no-cnn

Keys: q = quit, m = mute / unmute, r = recalibrate head position.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                          # config, drowsiness, ...
sys.path.insert(0, str(HERE.parent / "data_pipeline"))  # Member 1: face_utils

from config import Config                      # noqa: E402
from drowsiness import DrowsinessMonitor       # noqa: E402
from alert import Alarm                        # noqa: E402

COLORS = {0: (0, 170, 0), 1: (0, 165, 255), 2: (0, 0, 255)}   # BGR
LABELS = {0: "OK", 1: "WARNING", 2: "DROWSY - WAKE UP!"}


class VideoSource:
    """Webcam read in a background thread (always the newest frame, lower latency),
    or a plain sequential video file."""

    def __init__(self, source, cfg):
        self.is_file = isinstance(source, str)
        self.cap = cv2.VideoCapture(source)
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._idx = 0
        self._frame, self._seq, self._seen = None, 0, 0
        self._lock = threading.Lock()
        self._stop = False
        if not self.is_file:
            threading.Thread(target=self._grab, daemon=True).start()

    def opened(self):
        return self.cap.isOpened()

    def _grab(self):
        while not self._stop:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._seq = f, self._seq + 1

    def read(self):
        """-> (ok, frame, t_seconds). t is video time for files, monotonic clock for webcam."""
        if self.is_file:
            ok, f = self.cap.read()
            self._idx += 1
            return ok, f, self._idx / self.fps
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._seq != self._seen:
                    self._seen = self._seq
                    frame = self._frame.copy() if self._frame is not None else None
                    return frame is not None, frame, time.monotonic()
            time.sleep(0.002)
        return False, None, None

    def release(self):
        self._stop = True
        time.sleep(0.05)
        self.cap.release()


class Prof:
    """--profile: prints the average time of each stage every 3 s."""

    def __init__(self, on):
        self.on, self.acc, self.n, self.last = on, {}, {}, time.monotonic()
        self._lock = threading.Lock()

    def add(self, name, dt):
        with self._lock:
            self.acc[name] = self.acc.get(name, 0.0) + dt
            self.n[name] = self.n.get(name, 0) + 1

    def report(self, fps, mouth_open):
        if not self.on or time.monotonic() - self.last < 3.0:
            return
        with self._lock:
            parts = [f"{k} {self.acc[k] / self.n[k] * 1000:5.1f}ms (x{self.n[k]})" for k in self.acc]
            self.acc, self.n, self.last = {}, {}, time.monotonic()
        print(f"[profile] FPS {fps:4.1f} | mouth_open={mouth_open} | " + " | ".join(parts))


def decide_eyes_closed(cfg, p_open, ear):
    cnn = None if p_open is None else p_open < cfg.eye_open_threshold
    ear_c = ear < cfg.ear_closed_threshold
    if cfg.eye_mode == "ear" or cnn is None:
        return ear_c
    if cfg.eye_mode == "either":
        return cnn or ear_c
    return cnn


def decide_yawn(cfg, p_yawn, mar):
    wide = mar >= cfg.mar_yawn_threshold
    if p_yawn is None:                      # no mouth model -> MAR only
        return wide
    return p_yawn >= cfg.yawn_threshold and (wide or not cfg.require_mar_for_yawn)


def draw_overlay(frame, st, face, p_open, p_yawn, ear, mar, fps, muted, head_line, lstm_line):
    h, w = frame.shape[:2]
    color = COLORS[st.level]
    if st.level == 2:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 10)
    cv2.rectangle(frame, (0, 0), (w, 34), color, -1)
    cv2.putText(frame, LABELS[st.level], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"{fps:4.1f} FPS" + ("  [muted]" if muted else ""), (w - 190, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    fmt = lambda v: "--" if v is None else f"{v:.2f}"
    lines = [
        f"EAR {ear:.2f}  MAR {mar:.2f}" if face else "NO FACE",
        f"p_open {fmt(p_open)}  p_yawn {fmt(p_yawn)}",
        head_line,
        lstm_line,
        f"closed {st.eyes_closed_s:.1f}s  PERCLOS {st.perclos:.0%}  yawns {st.yawns_recent}",
    ] + [f"! {r}" for r in st.reasons]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 58 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255) if text.startswith("!") else (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or path to a video file")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-cnn", action="store_true", help="EAR/MAR only (no TensorFlow needed)")
    ap.add_argument("--no-mouth-cnn", action="store_true", help="yawn from MAR only")
    ap.add_argument("--no-lstm", action="store_true", help="do not load the LSTM")
    ap.add_argument("--eye-mode", choices=["cnn", "ear", "either"])
    ap.add_argument("--profile", action="store_true", help="print time per stage every 3 s")
    args = ap.parse_args()

    cfg = Config()
    if args.eye_mode:
        cfg.eye_mode = args.eye_mode
    source = int(args.source) if args.source.isdigit() else args.source

    from face_utils import FaceTracker                       # downloads face_landmarker.task on first run
    tracker = FaceTracker()
    prof = Prof(args.profile)

    # ---- Member 3: head pose (data_pipeline/head_pose.py) ----
    try:
        from head_pose import head_pose as compute_head_pose
    except Exception as e:
        compute_head_pose = None
        print(f"[warn] head pose disabled ({e}). Copy head_pose.py into data_pipeline/")
    from temporal import HeadPoseTracker, FeatureWindow, LSTMPredictor, AsyncPredictor, find_first
    hp = HeadPoseTracker(cfg.head_calib_s, cfg.nod_sign)

    # ---- Member 2: CNNs ----
    eye_clf = mouth_clf = eye_worker = mouth_worker = None
    if not args.no_cnn:
        from predictors import EyeClassifier, MouthClassifier, InferenceWorker
        eye_clf = EyeClassifier(cfg.eye_model_path)
        if not args.no_mouth_cnn:
            mouth_clf = MouthClassifier(cfg.mouth_model_path)
    use_eye = eye_clf is not None and eye_clf.available
    use_mouth = mouth_clf is not None and mouth_clf.available
    print(f"[info] eye CNN: {use_eye} | mouth CNN: {use_mouth} | eye_mode: {cfg.eye_mode}")
    # one thread per model: a slow mouth CNN can never starve the eye CNN
    if use_eye:
        eye_worker = InferenceWorker(eye_clf, None, prof)
    if use_mouth:
        mouth_worker = InferenceWorker(None, mouth_clf, prof)

    # ---- Member 3: LSTM (needs the trained model file) ----
    lstm_worker = fwin = None
    if not args.no_cnn and not args.no_lstm and compute_head_pose is not None:
        mpath = (
            cfg.resolved_lstm_model_path()
            if hasattr(cfg, "resolved_lstm_model_path")
            else find_first(cfg.lstm_model_candidates)
        )
        spath = (
            cfg.resolved_lstm_scaler_path()
            if hasattr(cfg, "resolved_lstm_scaler_path")
            else find_first(cfg.lstm_scaler_candidates)
        )
        if mpath and spath:
            lstm = LSTMPredictor(mpath, spath)
            if lstm.available:
                lstm_worker = AsyncPredictor(lstm.predict, cfg.lstm_smooth_n)
                fwin = FeatureWindow(cfg.lstm_T, cfg.lstm_rate_hz)
        else:
            print("[info] LSTM model not found (models/lstm/lstm_drowsiness.keras + lstm_scaler.npz) "
                  "-> running without LSTM")

    src = VideoSource(source, cfg)
    if not src.opened():
        sys.exit(f"Cannot open video source: {args.source}")
    monitor = DrowsinessMonitor(cfg)
    alarm = Alarm(enabled=not args.no_sound, wav_path=cfg.alarm_wav)

    frame_i, fps, last_wall, last_level = 0, 0.0, time.monotonic(), 0
    try:
        while True:
            ok, frame, t = src.read()
            if not ok:
                break
            t0 = time.perf_counter()
            out = tracker.process(frame, t * 1000)
            prof.add("mediapipe", time.perf_counter() - t0)
            face = out is not None
            ear = mar = 0.0
            eyes_closed = yawn = None
            p_open = p_yawn = None
            pose = None

            if face:
                ear, mar = out["ear"], out["mar"]
                # CNNs run in background threads; this never blocks the camera loop
                if eye_worker is not None:
                    eye_worker.submit(out["left_eye"], out["right_eye"], None, False)
                    p_open, _ = eye_worker.latest(cfg.cnn_max_age_s)     # None if missing / too old
                if mouth_worker is not None:
                    mouth_worker.submit(None, None, out["mouth"], mar >= cfg.mouth_cnn_mar_gate)
                    _, p_yawn = mouth_worker.latest(cfg.cnn_max_age_s)
                eyes_closed = decide_eyes_closed(cfg, p_open, ear)       # None -> falls back to EAR
                if use_mouth:
                    # CNN result missing or stale: do not guess a yawn
                    yawn = False if p_yawn is None else decide_yawn(cfg, p_yawn, mar)
                else:
                    yawn = decide_yawn(cfg, None, mar)
                if compute_head_pose is not None:
                    pose = compute_head_pose(out["pts"], frame.shape)    # (pitch, yaw, roll) or None

            pitch_dev = hp.update(t, pose[0] if pose else None)          # degrees down vs baseline

            lstm_p = None
            if lstm_worker is not None:
                feats = [ear, mar, *pose] if (face and pose) else None
                win = fwin.push(t, feats)                                # one row every 0.2 s
                if win is not None:
                    lstm_worker.submit(win)
                lstm_p = lstm_worker.latest(cfg.lstm_max_age_s)

            st = monitor.update(t, face, eyes_closed, yawn, head_pitch=pitch_dev, lstm_prob=lstm_p)

            if st.level == 2:
                alarm.start()
            else:
                alarm.stop()
            if st.level != last_level:
                print(f"[{t:7.1f}s] {LABELS[last_level]} -> {LABELS[st.level]}  {st.reasons}")
                last_level = st.level

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last_wall, 1e-6) if fps else 1 / max(now - last_wall, 1e-6)
            last_wall = now

            if compute_head_pose is None:
                head_line = "head: off"
            elif hp.calibrating:
                head_line = f"head: calibrating {hp.progress(t):.0%} - look straight ahead"
            elif pose and pitch_dev is not None:
                head_line = (f"head: down {pitch_dev:+5.1f}  (P {pose[0]:.0f} Y {pose[1]:.0f} R {pose[2]:.0f})")
            elif pose:
                head_line = "head: calibrated"
            else:
                head_line = "head: --"
            lstm_line = "LSTM: off" if lstm_worker is None else (
                "LSTM: warming up" if lstm_p is None else f"LSTM: {lstm_p:.2f}")
            draw_overlay(frame, st, face, p_open, p_yawn, ear, mar, fps, not alarm.enabled,
                         head_line, lstm_line)
            prof.report(fps, face and mar >= cfg.mouth_cnn_mar_gate)
            cv2.imshow("Driver Drowsiness Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                alarm.enabled = not alarm.enabled
                alarm.stop()
            if key == ord("r"):
                hp.reset()
            frame_i += 1
    finally:
        for w in (eye_worker, mouth_worker, lstm_worker):
            if w is not None:
                w.close()
        alarm.close()
        src.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()