
import os

os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2
import time
import numpy as np
import pandas as pd

from pathlib import Path
from ultralytics import YOLO


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "deployment/DEER_11KP_V1/models/"
    "deer_11kp_v1_openvino_model"
)

OUTPUT = ROOT / "testing/benchmark_ema"
OUTPUT.mkdir(parents=True, exist_ok=True)

CAMERA_ID = 1
FRAMES_PER_TEST = 300

CONF = 0.65
KP_CONF = 0.50
ALPHA = 0.35

REQUIRED_FRAMES = 10
MIN_TRACK_IOU = 0.50

GROUPS = {
    "3KP": list(range(3)),
    "5KP": list(range(5)),
    "11KP": list(range(11))
}

records = []


# ==========================================
# QUALITY GATE
# ==========================================

def quality_gate(kp, box, score, w, h):

    valid = (
        np.isfinite(kp).all(axis=1)
        & (kp[:, 2] >= KP_CONF)
        & (kp[:, 0] >= 0)
        & (kp[:, 0] < w)
        & (kp[:, 1] >= 0)
        & (kp[:, 1] < h)
        & np.any(kp[:, :2] != 0, axis=1)
    )

    x1, y1, x2, y2 = box

    common = (
        score >= CONF
        and x2 - x1 >= 100
        and y2 - y1 >= 100
        and x1 > 3
        and y1 > 3
        and x2 < w - 3
        and y2 < h - 3
        and valid[:3].all()
    )

    if common:

        eye_r = kp[0, :2]
        eye_l = kp[1, :2]
        nose = kp[2, :2]

        vector = eye_l - eye_r
        distance = np.linalg.norm(vector)

        if distance < 30:

            common = False

        else:

            roll = abs(np.degrees(
                np.arctan2(vector[1], vector[0])
            ))

            axis = vector / distance

            perpendicular = np.array([
                -axis[1], axis[0]
            ])

            nose_vector = nose - eye_r

            projection = (
                np.dot(nose_vector, axis) / distance
            )

            depth = (
                np.dot(nose_vector, perpendicular)
                / distance
            )

            common = (
                roll <= 20
                and 0.15 <= projection <= 0.85
                and 0.25 <= depth <= 2.50
            )

    return {
        name: bool(common and valid[keys].all())
        for name, keys in GROUPS.items()
    }


# ==========================================
# BOUNDING BOX IOU
# ==========================================

def iou(a, b):

    start = np.maximum(a[:2], b[:2])
    end = np.minimum(a[2:], b[2:])

    intersection = np.prod(
        np.maximum(end - start, 0)
    )

    area_a = np.prod(a[2:] - a[:2])
    area_b = np.prod(b[2:] - b[:2])

    return intersection / max(
        area_a + area_b - intersection, 1e-9
    )


# ==========================================
# EMA STATE
# ==========================================

class EMA:

    def __init__(self):
        self.reset()

    def reset(self):

        self.xy = np.full((11, 2), np.nan)
        self.box = None

        self.streak = {
            name: 0 for name in GROUPS
        }

        self.previous = {}

    def update(self, kp, box, quality):

        if not quality["3KP"]:

            self.reset()
            return self.xy.copy()

        if self.box is not None:

            if iou(self.box, box) < MIN_TRACK_IOU:
                self.reset()

        allowed = np.zeros(11, dtype=bool)

        for name, keys in GROUPS.items():

            if quality[name]:
                allowed[keys] = True

        for k in range(11):

            if not allowed[k]:

                self.xy[k] = np.nan
                continue

            current = kp[k, :2]

            if np.isfinite(self.xy[k]).all():

                self.xy[k] = (
                    ALPHA * current
                    + (1 - ALPHA) * self.xy[k]
                )

            else:

                self.xy[k] = current

        self.box = box.copy()

        return self.xy.copy()


# ==========================================
# MODEL AND CAMERA
# ==========================================

assert MODEL_PATH.is_dir(), "Model not found"

model = YOLO(str(MODEL_PATH), task="pose")

cap = cv2.VideoCapture(
    CAMERA_ID, cv2.CAP_MSMF
)

assert cap.isOpened(), "DroidCam unavailable"

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)


def predict(frame):

    return model.predict(
        source=frame,
        imgsz=640,
        conf=CONF,
        rect=False,
        device="xpu",
        verbose=False,
        save=False
    )[0]


# ==========================================
# BENCHMARK
# ==========================================

def run_test(scene):

    ema = EMA()

    print(f"\n=== {scene.upper()} TEST ===")
    print("Press SPACE to start")

    # Preview before recording

    while True:

        ok, frame = cap.read()

        if not ok:
            raise RuntimeError("Camera read failed")

        preview = frame.copy()

        cv2.putText(
            preview,
            f"{scene.upper()} - SPACE TO START",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 0),
            2
        )

        cv2.imshow("EMA Benchmark", preview)

        key = cv2.waitKey(1) & 0xFF

        if key == 32:
            break

        if key in [ord("q"), 27]:
            raise KeyboardInterrupt

    started = time.perf_counter()

    for frame_id in range(FRAMES_PER_TEST):

        ok, frame = cap.read()

        if not ok:
            raise RuntimeError("Camera read failed")

        timestamp = time.perf_counter() - started

        h, w = frame.shape[:2]

        result = predict(frame)

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        kps = (
            result.keypoints.data.cpu().numpy()
            if result.keypoints is not None
            else np.empty((0, 11, 3))
        )

        quality = {
            name: False for name in GROUPS
        }

        ema_quality = quality.copy()

        raw = np.full((11, 3), np.nan)
        smooth = np.full((11, 3), np.nan)

        single = (
            len(boxes) == 1
            and kps.shape == (1, 11, 3)
        )

        if single:

            raw = kps[0].copy()

            quality = quality_gate(
                raw, boxes[0], scores[0], w, h
            )

            smooth = raw.copy()

            smooth[:, :2] = ema.update(
                raw, boxes[0], quality
            )

            ema_quality = quality_gate(
                smooth, boxes[0], scores[0], w, h
            )

        else:

            ema.reset()

        # Evaluate all groups on the same frame

        for name, keys in GROUPS.items():

            usable = (
                quality[name]
                and ema_quality[name]
            )

            if usable:
                ema.streak[name] += 1
            else:
                ema.streak[name] = 0

            ready = (
                usable
                and ema.streak[name] >= REQUIRED_FRAMES
            )

            raw_step = np.nan
            ema_step = np.nan
            offset = np.nan

            if ready:

                raw_xy = raw[keys, :2].copy()
                ema_xy = smooth[keys, :2].copy()

                offset = np.linalg.norm(
                    raw_xy - ema_xy, axis=1
                ).mean()

                if name in ema.previous:

                    prev_raw, prev_ema = (
                        ema.previous[name]
                    )

                    raw_step = np.linalg.norm(
                        raw_xy - prev_raw, axis=1
                    ).mean()

                    ema_step = np.linalg.norm(
                        ema_xy - prev_ema, axis=1
                    ).mean()

                ema.previous[name] = (
                    raw_xy, ema_xy
                )

            else:

                ema.previous.pop(name, None)

            row = {
                "scene": scene,
                "frame_id": frame_id,
                "timestamp_s": timestamp,
                "group": name,
                "heads_detected": len(boxes),
                "raw_quality": quality[name],
                "ema_quality": ema_quality[name],
                "ready": ready,
                "raw_step_px": raw_step,
                "ema_step_px": ema_step,
                "raw_ema_offset_px": offset,
                "inference_ms": result.speed["inference"]
            }

            # Save coordinates for later analysis

            for k in keys:

                row[f"K{k}_raw_x"] = raw[k, 0]
                row[f"K{k}_raw_y"] = raw[k, 1]
                row[f"K{k}_confidence"] = raw[k, 2]

                row[f"K{k}_ema_x"] = smooth[k, 0]
                row[f"K{k}_ema_y"] = smooth[k, 1]

            records.append(row)

        # Preview during benchmark

        display = result.orig_img.copy()

        if single:

            color = (
                (0, 255, 0)
                if quality["11KP"]
                else (0, 180, 255)
            )

            x1, y1, x2, y2 = map(int, boxes[0])

            cv2.rectangle(
                display,
                (x1, y1), (x2, y2),
                color, 2
            )

            for k in range(11):

                if np.isfinite(smooth[k]).all():

                    x, y = map(
                        int, smooth[k, :2]
                    )

                    cv2.circle(
                        display, (x, y),
                        3, (0, 255, 0), -1
                    )

        cv2.putText(
            display,
            f"{scene.upper()} "
            f"{frame_id + 1}/{FRAMES_PER_TEST}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.imshow("EMA Benchmark", display)

        if cv2.waitKey(1) & 0xFF in [ord("q"), 27]:
            raise KeyboardInterrupt

    elapsed = time.perf_counter() - started

    print("Captured:", FRAMES_PER_TEST)
    print(f"Duration: {elapsed:.2f} s")
    print(f"Pipeline FPS: {FRAMES_PER_TEST / elapsed:.2f}")


# ==========================================
# RUN TESTS
# ==========================================

try:

    print("=== EMA BENCHMARK ===")
    print("Alpha:", ALPHA)
    print("Camera:", CAMERA_ID)

    print("\nWarming up model...")

    for _ in range(10):

        ok, frame = cap.read()

        if not ok:
            raise RuntimeError("Camera read failed")

        predict(frame)

    run_test("static")
    run_test("dynamic")

except KeyboardInterrupt:

    print("\nBenchmark interrupted")

finally:

    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# SAVE AND ANALYZE RESULTS
# ==========================================

if not records:
    raise SystemExit("No benchmark data recorded")

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "frame_measurements.csv",
    index=False
)

summary = []

for scene in ["static", "dynamic"]:

    for name in GROUPS:

        data = df[
            (df["scene"] == scene)
            & (df["group"] == name)
        ]

        if data.empty:
            continue

        paired = data.dropna(
            subset=[
                "raw_step_px",
                "ema_step_px"
            ]
        )

        raw_mean = paired["raw_step_px"].mean()
        ema_mean = paired["ema_step_px"].mean()

        reduction = (
            (1 - ema_mean / raw_mean) * 100
            if raw_mean > 1e-6
            else np.nan
        )

        summary.append({
            "scene": scene,
            "group": name,
            "total_frames": len(data),
            "ready_frames": int(data["ready"].sum()),
            "ready_pct": data["ready"].mean() * 100,
            "paired_steps": len(paired),
            "raw_mean_step_px": raw_mean,
            "ema_mean_step_px": ema_mean,
            "reduction_pct": reduction,
            "raw_std_step_px": paired["raw_step_px"].std(),
            "ema_std_step_px": paired["ema_step_px"].std(),
            "mean_offset_px": data["raw_ema_offset_px"].mean(),
            "p95_offset_px": data["raw_ema_offset_px"].quantile(0.95),
            "mean_inference_ms": data["inference_ms"].mean()
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "benchmark_summary.csv",
    index=False
)

print("\n=== FINAL EMA BENCHMARK ===")

print(
    summary_df.round(4).to_string(
        index=False
    )
)

print("\nOutput:", OUTPUT)

if len(df) == FRAMES_PER_TEST * 2 * len(GROUPS):
    print("=== BENCHMARK COMPLETED ===")
else:
    print("=== PARTIAL BENCHMARK ===")
