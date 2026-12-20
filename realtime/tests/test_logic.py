"""Run:  python realtime/tests/test_logic.py   (no camera / TensorFlow needed)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config                  # noqa: E402
from drowsiness import DrowsinessMonitor   # noqa: E402

FPS = 30


def run(segments, cfg=None):
    """segments: list of (seconds, dict(face, closed, yawn, pitch)). Returns [(t, Status)]."""
    m, t, out = DrowsinessMonitor(cfg or Config()), 0.0, []
    for secs, s in segments:
        for _ in range(int(secs * FPS)):
            t += 1 / FPS
            out.append((t, m.update(t, s.get("face", True), s.get("closed", False),
                                    s.get("yawn", False), head_pitch=s.get("pitch"))))
    return out


OPEN, CLOSED = {"closed": False}, {"closed": True}


def first_level(res, level):
    return next((t for t, s in res if s.level >= level), None)


def test_normal_and_blink():
    res = run([(10, OPEN), (0.25, CLOSED), (5, OPEN)])
    assert max(s.level for _, s in res) == 0, "a normal blink must not trigger anything"


def test_microsleep():
    res = run([(5, OPEN), (3, CLOSED)])
    tw, ta = first_level(res, 1), first_level(res, 2)
    assert 5.7 < tw < 6.1, tw           # warning at ~0.8 s of closure
    assert 6.4 < ta < 6.7, ta           # alert at ~1.5 s of closure


def test_alert_released_after_recovery():
    res = run([(5, OPEN), (2, CLOSED), (6, OPEN)])
    assert res[-1][1].level < 2, "siren must stop once the eyes are open again"
    # a microsleep leaves a PERCLOS warning (visual only) until the 30 s window forgets it
    res = run([(5, OPEN), (2, CLOSED), (45, OPEN)])
    assert res[-1][1].level == 0


def test_single_misclassified_frame_does_not_reset_closure():
    cfg = Config()
    segs = [(1.0, CLOSED), (1 / FPS, OPEN), (0.8, CLOSED)]   # one "open" frame in the middle
    res = run(segs, cfg)
    assert max(s.level for _, s in res) == 2


def test_yawn_counted_once():
    res = run([(5, OPEN), (2.5, {"yawn": True}), (5, OPEN)])
    assert res[-1][1].yawns_recent == 1
    assert max(s.level for _, s in res) == 2, "a confirmed yawn must sound the siren"


def test_yawn_siren_starts_after_one_second():
    res = run([(5, OPEN), (3, {"yawn": True})])
    t = first_level(res, 2)
    assert 5.9 < t < 6.2, t


def test_yawn_warning_only_if_configured():
    cfg = Config()
    cfg.yawn_triggers_alert = False
    res = run([(5, OPEN), (2.5, {"yawn": True}), (5, OPEN)], cfg)
    assert max(s.level for _, s in res) == 1


def test_talking_not_counted_as_yawn():
    segs = []
    for _ in range(6):                          # 0.5 s bursts with gaps
        segs += [(0.5, {"yawn": True}), (0.9, OPEN)]
    res = run(segs)
    assert res[-1][1].yawns_recent == 0


def test_three_yawns_warn():
    segs = []
    for _ in range(3):
        segs += [(2, {"yawn": True}), (10, OPEN)]
    res = run(segs)
    assert res[-1][1].level == 1 and res[-1][1].yawns_recent == 3


def test_no_face_alert():
    res = run([(3, OPEN), (4, {"face": False})])
    assert first_level(res, 2) is not None


def test_perclos_without_long_closure():
    # closed 0.7 s / open 1.3 s  -> 35 % closed, no single closure reaches 0.8 s
    segs = [(10, OPEN)] + [(0.7, CLOSED), (1.3, OPEN)] * 20
    res = run(segs)
    assert max(s.eyes_closed_s for _, s in res) < 0.8
    assert max(s.level for _, s in res) == 2, "PERCLOS rule should fire"


def test_head_nod_hook():
    res = run([(2, OPEN), (3, {"pitch": 30})])          # head 30 deg DOWN vs baseline
    assert first_level(res, 2) is not None


def test_looking_up_is_not_a_nod():
    res = run([(2, OPEN), (4, {"pitch": -30})])
    assert max(s.level for _, s in res) == 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"\n{len(tests)} tests passed")
