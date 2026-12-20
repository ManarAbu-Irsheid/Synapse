# Copy of Member 3 (Nour)'s data_pipeline/head_pose.py, used only if data_pipeline/ has no head_pose.py.
import cv2
import numpy as np
from face_utils import HEAD_POSE_IDS   # [1, 152, 33, 263, 61, 291]

# نموذج وجه 3D تقريبي (بالملّيمتر) بنفس ترتيب HEAD_POSE_IDS
# المحاور: x يمين، y لتحت، z لقدام (بعيد عن الكاميرا)
MODEL_3D = np.array([
    (   0.0,    0.0,   0.0),   # 1   رأس الأنف
    (   0.0,  330.0,  65.0),   # 152 الذقن
    (-225.0, -170.0, 135.0),   # 33  زاوية العين (يسار الصورة)
    ( 225.0, -170.0, 135.0),   # 263 زاوية العين (يمين الصورة)
    (-150.0,  150.0, 125.0),   # 61  زاوية الفم (يسار الصورة)
    ( 150.0,  150.0, 125.0),   # 291 زاوية الفم (يمين الصورة)
], dtype=np.float64)


def head_pose_from_points(image_pts, frame_shape):
    """image_pts: (6,2) بنفس ترتيب HEAD_POSE_IDS. يرجع (pitch, yaw, roll) بالدرجات."""
    h, w = frame_shape[:2]
    image_pts = np.asarray(image_pts, dtype=np.float64)

    # مصفوفة الكاميرا التقريبية
    cam = np.array([[w, 0, w / 2],
                    [0, w, h / 2],
                    [0, 0, 1]], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_3D, image_pts, cam, np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    pitch, yaw, roll = cv2.RQDecomp3x3(R)[0]

    # تصحيح الـ flip: نحصر الزوايا بين -90 و+90
    if pitch > 90:   pitch -= 180
    if pitch < -90:  pitch += 180
    if roll > 90:    roll -= 180
    if roll < -90:   roll += 180

    return float(pitch), float(yaw), float(roll)


def head_pose(pts, frame_shape):
    """من كل نقاط الوجه (للكاميرا والفيديو)."""
    return head_pose_from_points(pts[HEAD_POSE_IDS], frame_shape)


# ===== اختبار بالكاميرا =====
if __name__ == "__main__":
    import time
    from face_utils import FaceTracker

    cap = cv2.VideoCapture(0)
    tracker = FaceTracker()
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = tracker.process(frame, (time.time() - t0) * 1000)
        if res is not None:
            a = head_pose(res["pts"], frame.shape)
            if a:
                p, y, r = a
                print(f"Pitch {p:6.1f}  Yaw {y:6.1f}  Roll {r:6.1f}")
                cv2.putText(frame, f"Pitch {p:6.1f}  Yaw {y:6.1f}  Roll {r:6.1f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("head pose", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()