"""Temporal decision logic: turns per-frame signals into OK / WARNING / ALERT.

Pure Python (no OpenCV / TensorFlow), so it can be unit-tested with a fake timeline.
Levels: 0 = OK, 1 = WARNING (visual only), 2 = ALERT (visual + sound).
"""
from collections import deque
from dataclasses import dataclass, field

from config import Config


@dataclass
class Status:
    level: int = 0
    reasons: list = field(default_factory=list)
    eyes_closed_s: float = 0.0
    perclos: float = 0.0
    yawns_recent: int = 0
    yawning: bool = False
    no_face_s: float = 0.0


class DrowsinessMonitor:
    def __init__(self, cfg: Config):
        self.c = cfg
        self._last_t = None
        # eyes
        self._closed_since = None
        self._last_closed_t = None
        self._open_since = None
        self._samples = deque()          # (t, dt, closed) for PERCLOS
        self._tot = 0.0
        self._clo = 0.0
        # yawns
        self._yawn_since = None
        self._yawn_last_true = None
        self._yawn_counted = False
        self._yawn_times = deque()
        # others
        self._no_face_since = None
        self._nod_since = None
        self._alert_until = -1.0
        self._held_reasons = []

    def update(self, t, face_present, eyes_closed, yawn,
               head_pitch=None, lstm_prob=None) -> Status:
        """Call once per frame.

        t            time in seconds (monotonic)
        face_present False when MediaPipe found no face
        eyes_closed  bool (None if unknown)
        yawn         bool, per-frame yawn decision
        head_pitch   degrees the head is tilted DOWN relative to the calibrated baseline
                     (positive = down), from Member 3 (optional)
        lstm_prob    drowsy probability from Member 3's LSTM (optional)
        """
        c = self.c
        dt = 0.0 if self._last_t is None else min(t - self._last_t, 0.5)
        self._last_t = t
        alert, warn = [], []

        # ---- face visibility ----
        no_face_s = 0.0
        if not face_present:
            if self._no_face_since is None:
                self._no_face_since = t
            no_face_s = t - self._no_face_since
            self._closed_since = None
            self._open_since = None
            if no_face_s >= c.no_face_alert_s:
                alert.append("driver not visible")
        else:
            self._no_face_since = None

        # ---- eyes: continuous closure + PERCLOS ----
        if face_present and eyes_closed is not None:
            if eyes_closed:
                if self._closed_since is None:
                    self._closed_since = t
                self._last_closed_t = t
                self._open_since = None
            else:
                if self._open_since is None:
                    self._open_since = t
                if t - self._open_since >= c.eye_open_debounce_s:
                    self._closed_since = None
            if dt > 0:
                self._samples.append((t, dt, bool(eyes_closed)))
                self._tot += dt
                if eyes_closed:
                    self._clo += dt
        while self._samples and t - self._samples[0][0] > c.perclos_window_s:
            _, d, was_closed = self._samples.popleft()
            self._tot -= d
            if was_closed:
                self._clo -= d
        perclos = self._clo / self._tot if self._tot >= c.perclos_min_data_s else 0.0
        # measured up to the LAST closed frame, so it does not keep growing during an open-gap
        closed_s = ((self._last_closed_t - self._closed_since)
                    if self._closed_since is not None else 0.0)

        if closed_s >= c.eyes_closed_alert_s:
            alert.append(f"eyes closed {closed_s:.1f}s")
        elif closed_s >= c.eyes_closed_warn_s:
            warn.append("eyes closing")
        if perclos >= c.perclos_alert:
            alert.append(f"PERCLOS {perclos:.0%}")
        elif perclos >= c.perclos_warn:
            warn.append(f"PERCLOS {perclos:.0%}")

        # ---- yawning ----
        yawning_now = False
        if face_present and yawn:
            self._yawn_last_true = t
            if self._yawn_since is None:
                self._yawn_since = t
            if t - self._yawn_since >= c.yawn_min_s:
                yawning_now = True
                if not self._yawn_counted:
                    self._yawn_times.append(t)
                    self._yawn_counted = True
        elif self._yawn_last_true is None or t - self._yawn_last_true >= c.yawn_gap_s:
            self._yawn_since = None
            self._yawn_counted = False
        while self._yawn_times and t - self._yawn_times[0] > c.yawn_window_s:
            self._yawn_times.popleft()
        if yawning_now:
            (alert if c.yawn_triggers_alert else warn).append("yawning")
        if len(self._yawn_times) >= c.yawns_warn_count:
            warn.append(f"{len(self._yawn_times)} yawns / {c.yawn_window_s / 60:.0f} min")

        # ---- head nodding (Member 3 hook) ----
        if head_pitch is not None and head_pitch >= c.nod_pitch_deg:
            if self._nod_since is None:
                self._nod_since = t
            if t - self._nod_since >= c.nod_hold_s:
                alert.append("head nodding")
        else:
            self._nod_since = None

        # ---- LSTM (Member 3 hook) ----
        if lstm_prob is not None and lstm_prob >= c.lstm_threshold:
            (alert if c.lstm_triggers_alert else warn).append(f"LSTM {lstm_prob:.0%}")

        # ---- final level (alert is held a little to avoid flicker) ----
        if alert:
            self._alert_until = t + c.alert_hold_s
            self._held_reasons = alert
        if alert or t < self._alert_until:
            level, reasons = 2, alert or self._held_reasons
        elif warn:
            level, reasons = 1, warn
        else:
            level, reasons = 0, []

        return Status(level, list(reasons), closed_s, perclos,
                      len(self._yawn_times), yawning_now, no_face_s)
