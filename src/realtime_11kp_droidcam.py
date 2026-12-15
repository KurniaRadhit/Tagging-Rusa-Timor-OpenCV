
import cv2
import time
import numpy as np

from collections import deque
from pathlib import Path
from ultralytics import YOLO


# ==========================================
# 1. MODEL CONFIGURATION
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

# Temporal smoothing
EMA_ALPHA = 0.35
REQUIRED_FRAMES = 10
MIN_TRACK_IOU = 0.50

# Quality gate
MIN_HEAD_WIDTH = 100
MIN_HEAD_HEIGHT = 100
MIN_EYE_DISTANCE = 30
MAX_ROLL_ANGLE = 20
EDGE_MARGIN = 3

NOSE_PROJECTION_MIN = 0.15
NOSE_PROJECTION_MAX = 0.85
NOSE_DEPTH_MIN = 0.25
NOSE_DEPTH_MAX = 2.50

# Display configuration
PANEL_WIDTH = 360
PANEL_HEIGHT = 640

MAX_DISPLAY_WIDTH = 1280
MAX_DISPLAY_HEIGHT = 800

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
show_ema = True


# ==========================================
# 2. DROIDCAM CONFIGURATION
# ==========================================

print("=== DROIDCAM CONNECTION ===")

DROIDCAM_IP = input(
    "Masukkan WiFi IP DroidCam: "
).strip()

DROIDCAM_PORT = input(
    "Masukkan port [4747]: "
).strip() or "4747"

CAMERA_URL = (
    f"http://{DROIDCAM_IP}:"
    f"{DROIDCAM_PORT}/video/640x480"
)

print("Camera URL:", CAMERA_URL)


# ==========================================
# 3. COLORS (BGR)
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
# 4. DISPLAY HELPERS
# ==========================================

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


def kp_color(k):

    if k < 3:
        return GREEN

    if k < 5:
        return CYAN

    return ORANGE


# ==========================================
# 5. DRAW BOUNDING BOX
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
        (max(0, x1), max(16, y1 - 8)),
        color,
        0.55
    )


# ==========================================
# 6. DRAW LANDMARKS
# ==========================================

def draw_keypoints(canvas, points, valid, mode):

    for k in GROUPS[mode]:

        if not valid[k]:
            continue

        x, y = map(int, points[k, :2])

        color = kp_color(k)

        cv2.circle(
            canvas,
            (x, y),
            6,
            BLACK,
            -1
        )

        cv2.circle(
            canvas,
            (x, y),
            4,
            color,
            -1
        )

        position = (
            x + 6,
            max(12, y - 6)
        )

        text(
            canvas,
            f"K{k}",
            position,
            BLACK,
            0.50,
            3
        )

        text(
            canvas,
            f"K{k}",
            position,
            color,
            0.50
        )


# ==========================================
# 7. KEYPOINT VALIDATION
# ==========================================

def validate_keypoints(kp, w, h):

    return (
        np.isfinite(kp).all(axis=1)
        & (kp[:, 2] >= KP_CONF)
        & (kp[:, 0] >= 0)
        & (kp[:, 0] < w)
        & (kp[:, 1] >= 0)
        & (kp[:, 1] < h)
        & np.any(kp[:, :2] != 0, axis=1)
    )


# ==========================================
# 8. QUALITY GATE V1
# ==========================================

def evaluate_quality(
    box,
    score,
    kp,
    valid,
    w,
    h
):

    reasons = []

    x1, y1, x2, y2 = map(float, box)

    bw = x2 - x1
    bh = y2 - y1

    eye_distance = None
    roll_angle = None

    # Minimum head size

    if (
        bw < MIN_HEAD_WIDTH
        or bh < MIN_HEAD_HEIGHT
    ):

        reasons.append("HEAD TOO SMALL")

    # Bounding box edge check

    if (
        x1 <= EDGE_MARGIN
        or y1 <= EDGE_MARGIN
        or x2 >= w - EDGE_MARGIN
        or y2 >= h - EDGE_MARGIN
    ):

        reasons.append("HEAD AT EDGE")

    # Detection confidence

    if score < CONF:

        reasons.append("LOW DET CONF")

    # Core facial geometry

    if valid[:3].all():

        eye_r = kp[0, :2]
        eye_l = kp[1, :2]
        nose = kp[2, :2]

        vector = eye_l - eye_r

        eye_distance = float(
            np.linalg.norm(vector)
        )

        if eye_distance < MIN_EYE_DISTANCE:

            reasons.append("EYES TOO CLOSE")

        if eye_distance > 1e-6:

            dx, dy = vector

            roll_angle = abs(float(
                np.degrees(
                    np.arctan2(dy, dx)
                )
            ))

            if roll_angle > MAX_ROLL_ANGLE:

                reasons.append("HEAD TILTED")

            axis = vector / eye_distance

            perpendicular = np.array([
                -axis[1],
                axis[0]
            ])

            nose_vector = nose - eye_r

            projection = float(
                np.dot(nose_vector, axis)
                / eye_distance
            )

            depth = float(
                np.dot(
                    nose_vector,
                    perpendicular
                ) / eye_distance
            )

            if not (
                NOSE_PROJECTION_MIN
                <= projection
                <= NOSE_PROJECTION_MAX
                and
                NOSE_DEPTH_MIN
                <= depth
                <= NOSE_DEPTH_MAX
            ):

                reasons.append("POSE CHECK")

    else:

        reasons.append("CORE KP MISSING")

    # Evaluate each landmark group

    groups = {}

    for name, keys in GROUPS.items():

        count = int(valid[keys].sum())

        group_reasons = reasons.copy()

        if count != len(keys):

            group_reasons.append(
                "KP INCOMPLETE"
            )

        groups[name] = {
            "ready": len(group_reasons) == 0,
            "count": count,
            "total": len(keys),
            "reasons": group_reasons
        }

    return groups, eye_distance, roll_angle


# ==========================================
# 9. BOUNDING BOX IOU
# ==========================================

def calculate_iou(a, b):

    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        (a[2] - a[0])
        * (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0])
        * (b[3] - b[1])
    )

    return intersection / max(
        area_a + area_b - intersection,
        1e-9
    )


# ==========================================
# 10. TEMPORAL SMOOTHING EMA
# ==========================================

class LandmarkEMA:

    def __init__(self, alpha):

        self.alpha = alpha

        self.reset()

    def reset(self):

        self.xy = np.full(
            (11, 2), np.nan
        )

        self.previous_raw = np.full(
            (11, 2), np.nan
        )

        self.previous_box = None

        self.streak = {
            name: 0
            for name in GROUPS
        }

        self.motion = {
            name: deque(maxlen=30)
            for name in GROUPS
        }

    def update(self, kp, quality, box):

        # Reset if core landmarks fail

        if not quality["3KP"]["ready"]:

            self.reset()

            return self.xy.copy()

        # Reset on large bounding box changes

        if self.previous_box is not None:

            iou = calculate_iou(
                self.previous_box,
                box
            )

            if iou < MIN_TRACK_IOU:

                self.reset()

        previous_ema = self.xy.copy()

        previous_raw = (
            self.previous_raw.copy()
        )

        allowed = np.zeros(
            11, dtype=bool
        )

        for name, keys in GROUPS.items():

            if quality[name]["ready"]:

                allowed[keys] = True

        # Apply EMA to accepted landmarks

        for k in range(11):

            if not allowed[k]:

                self.xy[k] = np.nan

                self.previous_raw[k] = np.nan

                continue

            current = kp[k, :2].astype(float)

            if np.isfinite(self.xy[k]).all():

                self.xy[k] = (
                    self.alpha * current
                    + (1 - self.alpha)
                    * self.xy[k]
                )

            else:

                self.xy[k] = current

            self.previous_raw[k] = current

        # Compare RAW and EMA movement

        for name, keys in GROUPS.items():

            if not quality[name]["ready"]:

                self.motion[name].clear()

                self.streak[name] = 0

                continue

            if (
                np.isfinite(
                    previous_raw[keys]
                ).all()
                and
                np.isfinite(
                    previous_ema[keys]
                ).all()
            ):

                raw_motion = np.linalg.norm(
                    kp[keys, :2]
                    - previous_raw[keys],
                    axis=1
                ).mean()

                ema_motion = np.linalg.norm(
                    self.xy[keys]
                    - previous_ema[keys],
                    axis=1
                ).mean()

                self.motion[name].append(
                    (raw_motion, ema_motion)
                )

        self.previous_box = box.copy()

        return self.xy.copy()

    def motion_summary(self, name):

        values = self.motion[name]

        if not values:

            return None, None

        averages = np.mean(
            np.asarray(values),
            axis=0
        )

        return (
            float(averages[0]),
            float(averages[1])
        )


smoother = LandmarkEMA(EMA_ALPHA)


# ==========================================
# 11. MODEL INITIALIZATION
# ==========================================

assert MODEL_PATH.is_dir(), (
    f"Model not found: {MODEL_PATH}"
)

model = YOLO(
    str(MODEL_PATH),
    task="pose"
)

print("\n=== MODEL INITIALIZED ===")
print("Model: YOLO26n Pose 11KP")
print("Backend: OpenVINO GPU")
print("EMA Alpha:", EMA_ALPHA)
print("Confidence:", CONF)


# ==========================================
# 12. CONNECT TO DROIDCAM
# ==========================================

print("\nConnecting to DroidCam...")

cap = cv2.VideoCapture(
    CAMERA_URL,
    cv2.CAP_FFMPEG
)

if not cap.isOpened():

    cap.release()

    raise RuntimeError(
        "DroidCam gagal terhubung. "
        "Periksa IP, port, dan jaringan WiFi."
    )

fps_history = deque(maxlen=30)

print("\n=== DROIDCAM CONNECTED ===")

print(
    "Stream width:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
)

print(
    "Stream height:",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

print(
    "Reported stream FPS:",
    cap.get(cv2.CAP_PROP_FPS)
)

print("\nControls:")
print("1 : 3KP")
print("2 : 5KP")
print("3 : 11KP")
print("S : Toggle RAW / EMA")
print("R : Reset EMA")
print("Q / ESC : Exit")


# ==========================================
# 13. MAIN REALTIME LOOP
# ==========================================

try:

    while True:

        started = time.perf_counter()

        ok, frame = cap.read()

        if not ok or frame is None:

            smoother.reset()

            print(
                "DroidCam stream disconnected "
                "or frame unavailable."
            )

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

        display_height = max(
            h,
            PANEL_HEIGHT
        )

        canvas = cv2.copyMakeBorder(
            frame.copy(),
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
            f"DroidCam: {w}x{h}",
            (12, 68),
            CYAN
        )

        text(
            panel,
            f"FPS: {fps:.1f}",
            (12, 90),
            GREEN
        )

        text(
            panel,
            f"Inference: "
            f"{result.speed['inference']:.2f} ms",
            (12, 112)
        )

        view_name = (
            "EMA" if show_ema else "RAW"
        )

        text(
            panel,
            f"{mode} | {view_name} | A: {EMA_ALPHA}",
            (12, 134),
            CYAN
        )

        text(
            panel,
            f"Heads detected: {num_heads}",
            (12, 156)
        )

        separator(panel, 168)

        # ==================================
        # SINGLE HEAD DETECTION
        # ==================================

        if (
            num_heads == 1
            and keypoints.shape == (1, 11, 3)
        ):

            kp = keypoints[0]

            valid = validate_keypoints(
                kp, w, h
            )

            quality, eye_distance, roll_angle = (
                evaluate_quality(
                    boxes[0],
                    scores[0],
                    kp,
                    valid,
                    w,
                    h
                )
            )

            # Apply temporal smoothing

            smoothed_xy = smoother.update(
                kp,
                quality,
                boxes[0]
            )

            ema_kp = kp.copy()

            ema_kp[:, :2] = smoothed_xy

            ema_valid = validate_keypoints(
                ema_kp, w, h
            )

            # Validate EMA coordinates

            ema_quality, _, _ = (
                evaluate_quality(
                    boxes[0],
                    scores[0],
                    ema_kp,
                    ema_valid,
                    w,
                    h
                )
            )

            # ==================================
            # GROUP READINESS
            # ==================================

            statuses = {}

            for name, keys in GROUPS.items():

                usable = (
                    quality[name]["ready"]
                    and ema_quality[name]["ready"]
                )

                if usable:

                    smoother.streak[name] += 1

                else:

                    smoother.streak[name] = 0

                streak = smoother.streak[name]

                if not usable:

                    status = "WAIT"

                elif streak < REQUIRED_FRAMES:

                    status = "WARMUP"

                else:

                    status = "READY"

                statuses[name] = status

            active_status = statuses[mode]

            box_color = (
                GREEN
                if active_status == "READY"
                else ORANGE
            )

            draw_box(
                canvas,
                boxes[0],
                scores[0],
                box_color
            )

            # ==================================
            # RAW / EMA VISUALIZATION
            # ==================================

            if show_ema:

                draw_keypoints(
                    canvas,
                    ema_kp,
                    ema_valid,
                    mode
                )

            else:

                draw_keypoints(
                    canvas,
                    kp,
                    valid,
                    mode
                )

            # ==================================
            # KEYPOINT CONFIDENCE PANEL
            # ==================================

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
                    (12, 187 + k * 18),
                    color,
                    0.43
                )

            separator(panel, 380)

            # ==================================
            # GROUP STATUS PANEL
            # ==================================

            for i, (name, keys) in enumerate(
                GROUPS.items()
            ):

                status = statuses[name]

                count = quality[name]["count"]

                streak = min(
                    smoother.streak[name],
                    REQUIRED_FRAMES
                )

                text(
                    panel,
                    f"{name}: {count}/{len(keys)} "
                    f"{status} "
                    f"[{streak}/{REQUIRED_FRAMES}]",
                    (12, 401 + i * 22),
                    GREEN
                    if status == "READY"
                    else ORANGE,
                    0.43
                )

            separator(panel, 456)

            # ==================================
            # GEOMETRY INFORMATION
            # ==================================

            eye_msg = (
                f"{eye_distance:.1f} px"
                if eye_distance is not None
                else "N/A"
            )

            roll_msg = (
                f"{roll_angle:.1f} deg"
                if roll_angle is not None
                else "N/A"
            )

            text(
                panel,
                f"Eye distance: {eye_msg}",
                (12, 476)
            )

            text(
                panel,
                f"Head roll: {roll_msg}",
                (12, 496)
            )

            # ==================================
            # TEMPORAL MOVEMENT
            # ==================================

            raw_motion, ema_motion = (
                smoother.motion_summary(mode)
            )

            if raw_motion is not None:

                text(
                    panel,
                    f"RAW step: {raw_motion:.3f} px",
                    (12, 518),
                    ORANGE
                )

                text(
                    panel,
                    f"EMA step: {ema_motion:.3f} px",
                    (12, 538),
                    CYAN
                )

                reduction = (
                    (1 - ema_motion / raw_motion)
                    * 100
                    if raw_motion > 1e-6
                    else None
                )

                reduction_msg = (
                    f"{reduction:.1f}%"
                    if reduction is not None
                    else "N/A"
                )

                text(
                    panel,
                    f"Step reduction: {reduction_msg}",
                    (12, 558)
                )

            else:

                text(
                    panel,
                    "Collecting movement data...",
                    (12, 518),
                    GRAY,
                    0.43
                )

            # ==================================
            # FINAL QUALITY STATUS
            # ==================================

            if active_status == "READY":

                message = "Quality: READY"

                color = GREEN

            elif active_status == "WARMUP":

                message = (
                    "Collecting valid frames..."
                )

                color = ORANGE

            elif not quality[mode]["ready"]:

                message = (
                    quality[mode]["reasons"][0]
                )

                color = RED

            else:

                message = "EMA QUALITY CHECK"

                color = RED

            text(
                panel,
                message,
                (12, 587),
                color
            )

        # ==================================
        # MULTIPLE HEADS
        # ==================================

        elif num_heads > 1:

            smoother.reset()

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
                (12, 190),
                ORANGE
            )

            text(
                panel,
                "EMA history reset",
                (12, 212),
                GRAY
            )

        # ==================================
        # NO DETECTION
        # ==================================

        elif num_heads == 0:

            smoother.reset()

            text(
                panel,
                "No deer head detected",
                (12, 190),
                RED
            )

            text(
                panel,
                "EMA history reset",
                (12, 212),
                GRAY
            )

        # ==================================
        # INVALID KEYPOINT OUTPUT
        # ==================================

        else:

            smoother.reset()

            text(
                panel,
                "Invalid keypoint output",
                (12, 190),
                RED
            )

        # ==================================
        # FOOTER
        # ==================================

        separator(
            panel,
            display_height - 37
        )

        text(
            panel,
            "1:3KP  2:5KP  3:11KP",
            (12, display_height - 22),
            WHITE,
            0.42
        )

        text(
            panel,
            "S:RAW/EMA  R:Reset  Q:Exit",
            (12, display_height - 7),
            WHITE,
            0.42
        )

        # ==================================
        # COMBINE VIDEO AND PANEL
        # ==================================

        display = np.hstack([
            canvas,
            panel
        ])

        # Resize display only, not coordinates
        # used for geometric measurements.

        dh, dw = display.shape[:2]

        scale = min(
            MAX_DISPLAY_WIDTH / dw,
            MAX_DISPLAY_HEIGHT / dh,
            1.0
        )

        if scale < 1.0:

            display = cv2.resize(
                display,
                (
                    int(dw * scale),
                    int(dh * scale)
                ),
                interpolation=cv2.INTER_AREA
            )

        cv2.imshow(
            "DEER-CV DroidCam Realtime",
            display
        )

        # ==================================
        # KEYBOARD CONTROLS
        # ==================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):

            mode = "3KP"

        elif key == ord("2"):

            mode = "5KP"

        elif key == ord("3"):

            mode = "11KP"

        elif key in [
            ord("s"),
            ord("S")
        ]:

            show_ema = not show_ema

        elif key in [
            ord("r"),
            ord("R")
        ]:

            smoother.reset()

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
# 14. CLEANUP
# ==========================================

finally:

    cap.release()

    cv2.destroyAllWindows()

print("\n=== VIEWER STOPPED ===")
