"""رصد إيماءة سقوط الراس (Nodding) من قيم Pitch.
Pitch موجب = نزول الراس. القيم بمعدل 5 عيّنات بالثانية."""
import numpy as np


def detect_nodding(pitch, rate=5, drop_deg=15.0, min_s=1.0, baseline=None):
    """True إذا الراس نازل >= drop_deg درجة عن الوضع الطبيعي لمدة متواصلة >= min_s ثانية.

    baseline: الوضع الطبيعي للراس. إذا ما انعطى، بنستخدم median للقيم نفسها
    (بالتشغيل الفعلي الأفضل تحسبيه من آخر ~30 ثانية، وإلا السائق اللي راسه نازل أصلاً ما بينكشف).
    """
    pitch = np.asarray(pitch, dtype="float32")
    if len(pitch) == 0:
        return False
    base = np.median(pitch) if baseline is None else baseline
    down = (pitch - base) > drop_deg
    need = max(int(min_s * rate), 1)
    run = 0
    for d in down:
        run = run + 1 if d else 0
        if run >= need:
            return True
    return False


if __name__ == "__main__":
    # اختبار سريع بقيم مصطنعة
    normal = np.random.default_rng(0).normal(0, 3, 60)
    nod = normal.copy(); nod[20:40] += 25            # نزول 4 ثواني
    blink = normal.copy(); blink[20:22] += 25        # نزول 0.4 ثانية فقط
    print("راس عادي :", detect_nodding(normal))
    print("نزول طويل:", detect_nodding(nod))
    print("نزول قصير:", detect_nodding(blink))