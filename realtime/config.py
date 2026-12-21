"""All tunable settings in one place (Member 4).

Everything time-based is in SECONDS, not frames, so behaviour does not change
when the FPS changes (a slow laptop and a fast one give the same result).
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolve_existing_path(candidates: tuple[Path, ...]) -> Path | None:
    """Return the first existing path from candidates, or None if missing."""
    for path in candidates:
        if path.exists():
            return path
    return None


@dataclass
class Config:
    # ---------- paths ----------
    models_dir: Path = ROOT / "models"

    # ---------- camera ----------
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480

    # ---------- models ----------
    eye_model_path: Path = field(
        default_factory=lambda: ROOT / "models" / "eye_cnn" / "eye_cnn_baseline.keras"
    )
    mouth_model_path: Path = field(
        default_factory=lambda: ROOT / "models" / "mouth_cnn" / "mouth_cnn_tuned.keras"
    )

    # ---------- per-frame decisions ----------
    eye_mode: str = "cnn"               # "cnn" | "ear" | "either" (cnn falls back to ear if no model)
    eye_open_threshold: float = 0.5     # p_open < this -> eye closed (Member 2: 0.5)
    ear_closed_threshold: float = 0.20  # EAR < this -> eye closed (fallback / "ear" mode)
    yawn_threshold: float = 0.5         # p_yawn >= this -> yawn (Member 2: 0.5, 0.1 = max recall)
    mar_yawn_threshold: float = 0.32    # same MAR threshold used to label the dataset (labeling.py)
    require_mar_for_yawn: bool = True   # CNN yawn must ALSO have a wide-open mouth (cuts false alarms)

    # ---------- FPS optimisation ----------
    cnn_max_age_s: float = 0.7          # a CNN result older than this is ignored (fallback to EAR/MAR)
    mouth_cnn_mar_gate: float = 0.15    # skip the mouth CNN while MAR is below this (mouth ~closed)

    # ---------- temporal rules (seconds) ----------
    eye_open_debounce_s: float = 0.25   # an "open" gap shorter than this does not end a closure
    eyes_closed_warn_s: float = 1.0
    eyes_closed_alert_s: float = 2.5    # microsleep
    perclos_window_s: float = 30.0
    perclos_min_data_s: float = 10.0
    perclos_warn: float = 0.15          # fraction of the window with closed eyes
    perclos_alert: float = 0.30
    yawn_min_s: float = 3.5             # yawn must persist this long to count
    yawn_triggers_alert: bool = True    # a confirmed yawn sounds the siren (False = orange warning only)
    yawn_gap_s: float = 0.7             # flicker tolerance inside one yawn
    yawn_window_s: float = 300.0
    yawns_warn_count: int = 3           # yawns inside the window -> warning
    no_face_alert_s: float = 3.0        # driver not visible (head dropped / turned away)
    alert_hold_s: float = 2.0           # keep the alarm on at least this long once triggered

    # ---------- Member 3: head pose + LSTM ----------
    head_calib_s: float = 5.0           # first seconds = "looking straight ahead" baseline (key r = redo)
    nod_sign: float = 1.0               # +1: positive pitch = head DOWN (verified on synthetic geometry only)
    nod_pitch_deg: float = 20.0         # head down by more than this (vs baseline) ...
    nod_hold_s: float = 1.5             # ... for this long -> head nodding (ALERT)
    lstm_model_candidates: tuple[Path, ...] = field(
        default_factory=lambda: (
            ROOT / "models" / "lstm" / "lstm_drowsiness.keras",
            ROOT / "lstm_drowsiness.keras",
        )
    )
    lstm_scaler_candidates: tuple[Path, ...] = field(
        default_factory=lambda: (
            ROOT / "models" / "lstm" / "lstm_scaler.npz",
            ROOT / "lstm_scaler.npz",
        )
    )
    lstm_T: int = 15                    # rows per window (training: 15 rows = 3 s)
    lstm_rate_hz: float = 5.0           # rows per second (training: 25 fps / step 5 = 5 Hz)
    lstm_smooth_n: int = 5              # average the last N predictions (~1 s)
    lstm_max_age_s: float = 1.5         # ignore an LSTM result older than this
    lstm_threshold: float = 0.7         # smoothed drowsy probability >= this ...
    lstm_triggers_alert: bool = False   # ... WARNING by default: its "drowsy" label also covers yawns

    # ---------- alarm ----------
    alarm_wav: str = ""                 # optional path to a .wav file; empty = generated siren

    def resolved_lstm_model_path(self) -> Path | None:
        return resolve_existing_path(self.lstm_model_candidates)

    def resolved_lstm_scaler_path(self) -> Path | None:
        return resolve_existing_path(self.lstm_scaler_candidates)