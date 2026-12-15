
import cv2
import time
import numpy as np

from collections import deque
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "deployment/DEER_11KP_V1/models/"
    "deer_11kp_v1_openvino_model"
)

CONF = 0.65
KP_CONF = 0.50
IMGSZ = 640

KEYPOINT_NAMES = [
    "right_eye",
    "left_eye",
    "nose",
    "right_earbase",
    "left_earbase",
    "right_earend",
    "left_earend",
    "mouth_end_right",
    "mouth_end_left",
    "upper_jaw",
    "lower_jaw"
]

GROUPS = {
    "3KP": list(range(3)),
    "5KP": list(range(5)),
    "11KP": list(range(11))
}

mode = "11KP"

assert MODEL_PATH.is_dir()

model = YOLO(str(MODEL_PATH), task="pose")

cap = cv2.VideoCapture(0)

assert cap.isOpened(), "Webcam unavailable"

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

fps_history = deque(maxlen=30)

GREEN = (0, 255, 0)
CYAN = (255, 255, 0)
ORANGE = (0, 180, 255)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GRAY = (130, 130, 130)

def kp_color(k):
    if k < 3:
        return GREEN
    if k < 5:
        return CYAN
    return ORANGE

def text(image, message, position,
         color=WHITE, size=0.48):

    cv2.putText(
        image,
        message,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        1,
        cv2.LINE_AA
    )

print("=== DEER-CV REALTIME VIEWER ===")
print("1: 3KP")
print("2: 5KP")
print("3: 11KP")
print("Q / ESC: Exit")

try:
    while True:

        started = time.perf_counter()

        ok, frame = cap.read()

        if not ok:
            break

        h, w = frame.shape[:2]

        result = model.predict(
            source=frame,
            imgsz=IMGSZ,
            conf=CONF,
            rect=False,
            device="xpu",
            verbose=False,
            save=False
        )[0]

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        keypoints = (
            result.keypoints.data.cpu().numpy()
            if result.keypoints is not None
            else np.empty((0, 11, 3))
        )

        canvas = frame.copy()

        panel = np.full(
            (h, 310, 3),
            25,
            dtype=np.uint8
        )

        fps = (
            1.0 / np.mean(fps_history)
            if fps_history else 0.0
        )

        # ==================================
        # PERFORMANCE INFORMATION
        # ==================================

        text(panel, "DEER-CV | YOLO26n", (12, 24))
        text(panel, "Backend: OpenVINO GPU", (12, 46))

        text(
            panel,
            f"FPS: {fps:.1f}",
            (12, 68), GREEN
        )

        text(
            panel,
            f"Inference: {result.speed['inference']:.2f} ms",
            (12, 90)
        )

        text(panel, f"Mode: {mode}", (12, 112))

        text(
            panel,
            f"Heads detected: {len(boxes)}",
            (12, 134)
        )

        # ==================================
        # DRAW BOUNDING BOXES
        # ==================================

        for box, score in zip(boxes, scores):

            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                GREEN, 2
            )

            text(
                canvas,
                f"deer_head {score:.2f}",
                (max(0, x1), max(16, y1 - 8)),
                GREEN
            )

        # ==================================
        # LANDMARK VISUALIZATION
        # ==================================

        if len(boxes) == 1 and keypoints.shape == (1, 11, 3):

            kp = keypoints[0]

            valid = (
                np.isfinite(kp).all(axis=1)
                & (kp[:, 2] >= KP_CONF)
                & (kp[:, 0] >= 0)
                & (kp[:, 0] < w)
                & (kp[:, 1] >= 0)
                & (kp[:, 1] < h)
                & np.any(kp[:, :2] != 0, axis=1)
            )

            active_keys = GROUPS[mode]

            for k in active_keys:

                if not valid[k]:
                    continue

                x, y = map(int, kp[k, :2])

                color = kp_color(k)

                cv2.circle(
                    canvas, (x, y),
                    4, color, -1
                )

                cv2.putText(
                    canvas,
                    f"K{k}",
                    (x + 5, max(12, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3,
                    cv2.LINE_AA
                )

                text(
                    canvas, f"K{k}",
                    (x + 5, max(12, y - 5)),
                    color, 0.45
                )

            # Per-keypoint confidence
            for k in range(11):

                color = (
                    kp_color(k)
                    if valid[k] else GRAY
                )

                text(
                    panel,
                    f"K{k:<2} {KEYPOINT_NAMES[k]:17s} "
                    f"{kp[k, 2]:.2f}",
                    (12, 158 + k * 18),
                    color, 0.43
                )


            # ==================================
            # QUALITY GATE V1
            # ==================================

            reasons = []

            x1, y1, x2, y2 = boxes[0]

            bw = x2 - x1
            bh = y2 - y1

            # 1. Minimum head size
            if bw < 100 or bh < 100:
                reasons.append("HEAD TOO SMALL")

            # 2. Bounding box edge check
            if (
                x1 <= 3 or y1 <= 3
                or x2 >= w - 3
                or y2 >= h - 3
            ):
                reasons.append("HEAD AT EDGE")

            # 3. Detection confidence
            if scores[0] < CONF:
                reasons.append("LOW DET CONF")

            # 4. Core facial geometry
            eye_distance = 0.0
            roll_angle = 0.0

            if valid[:3].all():

                eye_r = kp[0, :2]
                eye_l = kp[1, :2]
                nose = kp[2, :2]

                eye_vector = eye_l - eye_r

                eye_distance = float(
                    np.linalg.norm(eye_vector)
                )

                if eye_distance < 30:
                    reasons.append("EYES TOO CLOSE")

                if eye_distance > 1e-6:

                    dx, dy = eye_vector

                    roll_angle = abs(float(
                        np.degrees(
                            np.arctan2(dy, dx)
                        )
                    ))

                    if roll_angle > 20:
                        reasons.append("HEAD TILTED")

                    # Nose position relative
                    # to the eye axis
                    axis = eye_vector / eye_distance

                    perpendicular = np.array([
                        -axis[1], axis[0]
                    ])

                    nose_vector = nose - eye_r

                    nose_projection = (
                        np.dot(nose_vector, axis)
                        / eye_distance
                    )

                    nose_depth = (
                        np.dot(
                            nose_vector,
                            perpendicular
                        ) / eye_distance
                    )

                    if not (
                        0.15 <= nose_projection <= 0.85
                        and
                        0.25 <= nose_depth <= 2.5
                    ):
                        reasons.append("POSE CHECK")

            else:
                reasons.append("CORE KP MISSING")

            # 5. Evaluate each landmark group
            quality_results = {}

            for i, (name, keys) in enumerate(
                GROUPS.items()
            ):

                count = int(valid[keys].sum())
                total = len(keys)

                group_reasons = reasons.copy()

                if count != total:
                    group_reasons.append("KP INCOMPLETE")

                ready = len(group_reasons) == 0

                quality_results[name] = {
                    "ready": ready,
                    "reasons": group_reasons
                }

                status = "ACCEPT" if ready else "WAIT"

                text(
                    panel,
                    f"{name}: {count}/{total} {status}",
                    (12, 372 + i * 23),
                    GREEN if ready else ORANGE
                )

            # 6. Active mode quality information
            active_quality = quality_results[mode]

            if active_quality["ready"]:
                message = "Quality: PASS"
                quality_color = GREEN
            else:
                message = active_quality["reasons"][0]
                quality_color = RED

            text(
                panel,
                message,
                (12, 445),
                quality_color,
                0.45
            )


            text(
                panel,
                "Multiple heads - WAIT",
                (12, 165), ORANGE
            )

        else:

            text(
                panel,
                "No usable single head",
                (12, 165), RED
            )

        text(
            panel,
            "1:3KP  2:5KP  3:11KP  Q:Exit",
            (12, h - 15), WHITE, 0.42
        )

        # ==================================
        # DISPLAY
        # ==================================

        display = np.hstack([canvas, panel])

        cv2.imshow("DEER-CV Realtime", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):
            mode = "3KP"

        elif key == ord("2"):
            mode = "5KP"

        elif key == ord("3"):
            mode = "11KP"

        elif key in [ord("q"), 27]:
            break

        fps_history.append(
            time.perf_counter() - started
        )

finally:
    cap.release()
    cv2.destroyAllWindows()

print("=== VIEWER STOPPED ===")
