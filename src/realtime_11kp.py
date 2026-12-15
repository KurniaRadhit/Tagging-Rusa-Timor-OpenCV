
import cv2
import time
import numpy as np

from collections import deque
from pathlib import Path
from ultralytics import YOLO


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "deployment/DEER_11KP_V1/models/"
    "deer_11kp_v1_openvino_model"
)

DEVICE = "xpu"
IMGSZ = 640

CONF = 0.65
KP_CONF = 0.50

CAMERA_ID = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

PANEL_WIDTH = 340
PANEL_MIN_HEIGHT = 540

# Quality Gate V1
MIN_HEAD_WIDTH = 100
MIN_HEAD_HEIGHT = 100
MIN_EYE_DISTANCE = 30
MAX_ROLL_ANGLE = 20
EDGE_MARGIN = 3

NOSE_PROJECTION_MIN = 0.15
NOSE_PROJECTION_MAX = 0.85

NOSE_DEPTH_MIN = 0.25
NOSE_DEPTH_MAX = 2.50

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


# ==========================================
# 2. COLORS (BGR)
# ==========================================

GREEN = (0, 255, 0)
CYAN = (255, 255, 0)
ORANGE = (0, 180, 255)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GRAY = (130, 130, 130)
BLACK = (0, 0, 0)
DARK = (25, 25, 25)


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def kp_color(k):

    if k < 3:
        return GREEN

    if k < 5:
        return CYAN

    return ORANGE


def text(
    image,
    message,
    position,
    color=WHITE,
    size=0.48,
    thickness=1
):

    cv2.putText(
        image,
        message,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA
    )


def separator(panel, y):

    cv2.line(
        panel,
        (12, y),
        (PANEL_WIDTH - 12, y),
        (65, 65, 65),
        1
    )


# ==========================================
# 4. KEYPOINT VALIDATION
# ==========================================

def validate_keypoints(kp, width, height):

    valid = (
        np.isfinite(kp).all(axis=1)
        & (kp[:, 2] >= KP_CONF)
        & (kp[:, 0] >= 0)
        & (kp[:, 0] < width)
        & (kp[:, 1] >= 0)
        & (kp[:, 1] < height)
        & np.any(kp[:, :2] != 0, axis=1)
    )

    return valid


# ==========================================
# 5. QUALITY GATE V1
# ==========================================

def evaluate_quality(
    box,
    score,
    kp,
    valid,
    width,
    height
):

    reasons = []

    x1, y1, x2, y2 = map(float, box)

    bw = x2 - x1
    bh = y2 - y1

    eye_distance = None
    roll_angle = None
    nose_projection = None
    nose_depth = None

    # --------------------------------------
    # Minimum head size
    # --------------------------------------

    if (
        bw < MIN_HEAD_WIDTH
        or bh < MIN_HEAD_HEIGHT
    ):
        reasons.append("HEAD TOO SMALL")

    # --------------------------------------
    # Bounding box edge check
    # --------------------------------------

    if (
        x1 <= EDGE_MARGIN
        or y1 <= EDGE_MARGIN
        or x2 >= width - EDGE_MARGIN
        or y2 >= height - EDGE_MARGIN
    ):
        reasons.append("HEAD AT EDGE")

    # --------------------------------------
    # Detection confidence
    # --------------------------------------

    if score < CONF:
        reasons.append("LOW DET CONF")

    # --------------------------------------
    # Core facial geometry
    # --------------------------------------

    if valid[:3].all():

        eye_r = kp[0, :2]
        eye_l = kp[1, :2]
        nose = kp[2, :2]

        eye_vector = eye_l - eye_r

        eye_distance = float(
            np.linalg.norm(eye_vector)
        )

        if eye_distance < MIN_EYE_DISTANCE:
            reasons.append("EYES TOO CLOSE")

        if eye_distance > 1e-6:

            dx, dy = eye_vector

            roll_angle = abs(float(
                np.degrees(
                    np.arctan2(dy, dx)
                )
            ))

            if roll_angle > MAX_ROLL_ANGLE:
                reasons.append("HEAD TILTED")

            # Eye-axis normalization

            axis = eye_vector / eye_distance

            perpendicular = np.array([
                -axis[1],
                axis[0]
            ])

            nose_vector = nose - eye_r

            nose_projection = float(
                np.dot(nose_vector, axis)
                / eye_distance
            )

            nose_depth = float(
                np.dot(
                    nose_vector,
                    perpendicular
                ) / eye_distance
            )

            # Preliminary pose check

            if not (
                NOSE_PROJECTION_MIN
                <= nose_projection
                <= NOSE_PROJECTION_MAX
                and
                NOSE_DEPTH_MIN
                <= nose_depth
                <= NOSE_DEPTH_MAX
            ):
                reasons.append("POSE CHECK")

    else:

        reasons.append("CORE KP MISSING")

    # --------------------------------------
    # Evaluate every keypoint group
    # --------------------------------------

    quality_results = {}

    for name, keys in GROUPS.items():

        count = int(valid[keys].sum())
        total = len(keys)

        group_reasons = reasons.copy()

        if count != total:
            group_reasons.append("KP INCOMPLETE")

        ready = len(group_reasons) == 0

        quality_results[name] = {
            "ready": ready,
            "count": count,
            "total": total,
            "reasons": group_reasons
        }

    return {
        "groups": quality_results,
        "bbox_width": bw,
        "bbox_height": bh,
        "eye_distance": eye_distance,
        "roll_angle": roll_angle,
        "nose_projection": nose_projection,
        "nose_depth": nose_depth
    }


# ==========================================
# 6. DRAW BOUNDING BOX
# ==========================================

def draw_box(canvas, box, score, color):

    x1, y1, x2, y2 = map(int, box)

    cv2.rectangle(
        canvas,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    text(
        canvas,
        f"deer_head {score:.2f}",
        (
            max(0, x1),
            max(16, y1 - 8)
        ),
        color,
        0.50,
        1
    )


# ==========================================
# 7. DRAW KEYPOINTS
# ==========================================

def draw_keypoints(canvas, kp, valid, mode):

    active_keys = GROUPS[mode]

    for k in active_keys:

        if not valid[k]:
            continue

        x, y = map(int, kp[k, :2])

        color = kp_color(k)

        # Black outline
        cv2.circle(
            canvas,
            (x, y),
            5,
            BLACK,
            -1
        )

        # Keypoint marker
        cv2.circle(
            canvas,
            (x, y),
            4,
            color,
            -1
        )

        label_position = (
            x + 5,
            max(12, y - 5)
        )

        # Text outline
        text(
            canvas,
            f"K{k}",
            label_position,
            BLACK,
            0.45,
            3
        )

        # Keypoint ID
        text(
            canvas,
            f"K{k}",
            label_position,
            color,
            0.45,
            1
        )


# ==========================================
# 8. MODEL INITIALIZATION
# ==========================================

assert MODEL_PATH.is_dir(), (
    f"Model not found: {MODEL_PATH}"
)

model = YOLO(
    str(MODEL_PATH),
    task="pose"
)

print("=== DEER-CV REALTIME VIEWER ===")
print("Model: YOLO26n Pose 11KP")
print("Backend: OpenVINO GPU")
print("Quality Gate: V1 FIX")
print("Detection confidence:", CONF)
print("Keypoint confidence:", KP_CONF)

print("\nControls:")
print("1 : 3KP")
print("2 : 5KP")
print("3 : 11KP")
print("Q / ESC : Exit")


# ==========================================
# 9. CAMERA INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(CAMERA_ID)

assert cap.isOpened(), "Webcam unavailable"

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    CAMERA_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    CAMERA_HEIGHT
)

cap.set(
    cv2.CAP_PROP_FPS,
    CAMERA_FPS
)

fps_history = deque(maxlen=30)

print("\nCamera initialized")
print(
    "Resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

print(
    "Camera FPS:",
    cap.get(cv2.CAP_PROP_FPS)
)


# ==========================================
# 10. MAIN REALTIME LOOP
# ==========================================

try:

    while True:

        started = time.perf_counter()

        ok, frame = cap.read()

        if not ok:

            print("Camera read failed")
            break

        h, w = frame.shape[:2]

        # ==================================
        # MODEL INFERENCE
        # ==================================

        result = model.predict(
            source=frame,
            imgsz=IMGSZ,
            conf=CONF,
            rect=False,
            device=DEVICE,
            verbose=False,
            save=False
        )[0]

        boxes = (
            result.boxes.xyxy.cpu().numpy()
        )

        scores = (
            result.boxes.conf.cpu().numpy()
        )

        keypoints = (
            result.keypoints.data.cpu().numpy()
            if result.keypoints is not None
            else np.empty((0, 11, 3))
        )

        num_heads = len(boxes)

        # ==================================
        # PREPARE DISPLAY
        # ==================================

        canvas = frame.copy()

        display_height = max(
            h,
            PANEL_MIN_HEIGHT
        )

        # Pad image without changing its scale
        if h < display_height:

            canvas = cv2.copyMakeBorder(
                canvas,
                0,
                display_height - h,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=DARK
            )

        panel = np.full(
            (
                display_height,
                PANEL_WIDTH,
                3
            ),
            25,
            dtype=np.uint8
        )

        fps = (
            1.0 / np.mean(fps_history)
            if fps_history
            else 0.0
        )

        # ==================================
        # HEADER INFORMATION
        # ==================================

        text(
            panel,
            "DEER-CV | YOLO26n",
            (12, 24),
            WHITE,
            0.58
        )

        text(
            panel,
            "Backend: OpenVINO GPU",
            (12, 46)
        )

        text(
            panel,
            f"FPS: {fps:.1f}",
            (12, 68),
            GREEN
        )

        text(
            panel,
            f"Inference: "
            f"{result.speed['inference']:.2f} ms",
            (12, 90)
        )

        text(
            panel,
            f"Mode: {mode}",
            (12, 112),
            CYAN
        )

        text(
            panel,
            f"Heads detected: {num_heads}",
            (12, 134)
        )

        separator(panel, 145)

        # ==================================
        # CONDITION 1: SINGLE HEAD
        # ==================================

        if (
            num_heads == 1
            and keypoints.shape == (1, 11, 3)
        ):

            kp = keypoints[0]

            valid = validate_keypoints(
                kp, w, h
            )

            quality = evaluate_quality(
                box=boxes[0],
                score=scores[0],
                kp=kp,
                valid=valid,
                width=w,
                height=h
            )

            quality_results = quality["groups"]

            active_quality = (
                quality_results[mode]
            )

            # Green if accepted,
            # orange if rejected by quality gate

            box_color = (
                GREEN
                if active_quality["ready"]
                else ORANGE
            )

            draw_box(
                canvas,
                boxes[0],
                scores[0],
                box_color
            )

            draw_keypoints(
                canvas,
                kp,
                valid,
                mode
            )

            # ------------------------------
            # Keypoint confidence panel
            # ------------------------------

            for k in range(11):

                color = (
                    kp_color(k)
                    if valid[k]
                    else GRAY
                )

                text(
                    panel,
                    f"K{k:<2} "
                    f"{KEYPOINT_NAMES[k]:17s} "
                    f"{kp[k, 2]:.2f}",
                    (12, 165 + k * 18),
                    color,
                    0.43
                )

            separator(panel, 357)

            # ------------------------------
            # Group quality status
            # ------------------------------

            for i, (name, status) in enumerate(
                quality_results.items()
            ):

                ready = status["ready"]

                label = (
                    "ACCEPT" if ready else "WAIT"
                )

                count = status["count"]
                total = status["total"]

                text(
                    panel,
                    f"{name}: {count}/{total} {label}",
                    (12, 380 + i * 22),
                    GREEN if ready else ORANGE
                )

            separator(panel, 435)

            # ------------------------------
            # Geometry information
            # ------------------------------

            eye_distance = quality["eye_distance"]
            roll_angle = quality["roll_angle"]

            eye_message = (
                f"{eye_distance:.1f} px"
                if eye_distance is not None
                else "N/A"
            )

            roll_message = (
                f"{roll_angle:.1f} deg"
                if roll_angle is not None
                else "N/A"
            )

            text(
                panel,
                f"Eye distance: {eye_message}",
                (12, 455),
                WHITE,
                0.43
            )

            text(
                panel,
                f"Head roll: {roll_message}",
                (12, 475),
                WHITE,
                0.43
            )

            # ------------------------------
            # Active quality status
            # ------------------------------

            if active_quality["ready"]:

                message = "Quality: PASS"
                quality_color = GREEN

            else:

                message = (
                    active_quality["reasons"][0]
                )

                quality_color = RED

            text(
                panel,
                message,
                (12, 498),
                quality_color,
                0.48
            )

        # ==================================
        # CONDITION 2: MULTIPLE HEADS
        # ==================================

        elif num_heads > 1:

            for box, score in zip(
                boxes, scores
            ):

                draw_box(
                    canvas,
                    box,
                    score,
                    ORANGE
                )

            text(
                panel,
                "Multiple heads - WAIT",
                (12, 168),
                ORANGE
            )

            text(
                panel,
                "Only one head is allowed",
                (12, 190),
                GRAY,
                0.43
            )

            text(
                panel,
                "Quality: WAIT",
                (12, 498),
                ORANGE
            )

        # ==================================
        # CONDITION 3: NO DETECTION
        # ==================================

        elif num_heads == 0:

            text(
                panel,
                "No deer head detected",
                (12, 168),
                RED
            )

            text(
                panel,
                "Waiting for detection...",
                (12, 190),
                GRAY,
                0.43
            )

            text(
                panel,
                "Quality: WAIT",
                (12, 498),
                ORANGE
            )

        # ==================================
        # CONDITION 4: INVALID KP OUTPUT
        # ==================================

        else:

            text(
                panel,
                "Invalid keypoint output",
                (12, 168),
                RED
            )

            text(
                panel,
                "Quality: WAIT",
                (12, 498),
                ORANGE
            )

        # ==================================
        # FOOTER
        # ==================================

        separator(
            panel,
            display_height - 30
        )

        text(
            panel,
            "1:3KP  2:5KP  3:11KP  Q:Exit",
            (12, display_height - 12),
            WHITE,
            0.42
        )

        # ==================================
        # DISPLAY
        # ==================================

        display = np.hstack([
            canvas,
            panel
        ])

        cv2.imshow(
            "DEER-CV Realtime",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):

            mode = "3KP"

        elif key == ord("2"):

            mode = "5KP"

        elif key == ord("3"):

            mode = "11KP"

        elif key in [
            ord("q"),
            ord("Q"),
            27
        ]:

            break

        fps_history.append(
            time.perf_counter() - started
        )


# ==========================================
# 11. CLEANUP
# ==========================================

finally:

    cap.release()
    cv2.destroyAllWindows()

print("\n=== VIEWER STOPPED ===")
