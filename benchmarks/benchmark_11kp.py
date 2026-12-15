
import cv2
import time
import numpy as np
import pandas as pd

from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "deployment/DEER_11KP_V1/models"

PT_MODEL = MODEL_DIR / "deer_11kp_v1.pt"
OV_MODEL = MODEL_DIR / "deer_11kp_v1_openvino_model"

OUTPUT = ROOT / "testing/benchmark_11kp"
OUTPUT.mkdir(parents=True, exist_ok=True)

CONF = 0.65
IMGSZ = 640
WARMUP = 10
FRAMES_PER_SCENE = 30
KP_CONF = 0.50

assert PT_MODEL.is_file()
assert OV_MODEL.is_dir()

# ==========================================
# 1. CAPTURE IDENTICAL TEST FRAMES
# ==========================================

cap = cv2.VideoCapture(0)
assert cap.isOpened(), "Webcam tidak tersedia"

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

samples = []

try:
    for scene in ["deer", "background"]:

        print(f"\nScene: {scene}")
        print("Tekan SPACE untuk mengambil 30 frame")

        while True:
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError("Camera read failed")

            preview = frame.copy()

            cv2.putText(
                preview, f"{scene} - Press SPACE",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.imshow("Capture Benchmark", preview)

            key = cv2.waitKey(1) & 0xFF

            if key == 32:
                break

            if key == 27:
                raise SystemExit("Capture cancelled")

        for i in range(FRAMES_PER_SCENE):
            ok, frame = cap.read()

            if not ok:
                raise RuntimeError("Camera read failed")

            samples.append({
                "scene": scene,
                "frame": frame.copy()
            })

            cv2.imshow("Capture Benchmark", frame)
            cv2.waitKey(1)

        print("Captured:", FRAMES_PER_SCENE)

finally:
    cap.release()
    cv2.destroyAllWindows()

assert len(samples) == 60

# ==========================================
# 2. BENCHMARK FUNCTION
# ==========================================

def benchmark(name, path, device):

    model = YOLO(str(path), task="pose")

    def predict(frame):
        return model.predict(
            source=frame,
            imgsz=IMGSZ,
            conf=CONF,
            rect=False,
            device=device,
            verbose=False,
            save=False
        )[0]

    print(f"\n=== {name} ===")
    print("Warm-up...")

    for _ in range(WARMUP):
        predict(samples[0]["frame"])

    records = []
    predictions = []

    for i, sample in enumerate(samples):

        start = time.perf_counter()

        result = predict(sample["frame"])

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        kp = (
            result.keypoints.data.cpu().numpy()
            if result.keypoints is not None
            else np.empty((0, 11, 3))
        )

        assert kp.shape == (len(boxes), 11, 3)

        records.append({
            "backend": name,
            "frame_id": i,
            "scene": sample["scene"],
            "detections": len(boxes),
            "inference_ms": result.speed["inference"],
            "pipeline_ms": elapsed
        })

        predictions.append({
            "boxes": boxes,
            "scores": scores,
            "keypoints": kp
        })

    df = pd.DataFrame(records)

    print("Frames:", len(df))
    print("Mean inference:", round(
        df["inference_ms"].mean(), 3
    ), "ms")

    print("Median inference:", round(
        df["inference_ms"].median(), 3
    ), "ms")

    print("P95 inference:", round(
        df["inference_ms"].quantile(0.95), 3
    ), "ms")

    print("Pipeline FPS:", round(
        1000 / df["pipeline_ms"].mean(), 2
    ))

    print("\nDetection distribution:")
    print(pd.crosstab(
        df["scene"], df["detections"]
    ))

    return df, predictions

# ==========================================
# 3. RUN BOTH BACKENDS
# ==========================================

cpu_df, cpu_predictions = benchmark(
    "PyTorch CPU", PT_MODEL, "cpu"
)

gpu_df, gpu_predictions = benchmark(
    "OpenVINO GPU", OV_MODEL, "xpu"
)

# ==========================================
# 4. PREDICTION CONSISTENCY
# ==========================================

def calculate_iou(a, b):

    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (
        (a[2] - a[0]) * (a[3] - a[1])
    )

    area_b = (
        (b[2] - b[0]) * (b[3] - b[1])
    )

    return intersection / max(
        area_a + area_b - intersection, 1e-9
    )

comparison = []
count_agreement = 0

for i, (cpu, gpu) in enumerate(
    zip(cpu_predictions, gpu_predictions)
):

    n_cpu = len(cpu["boxes"])
    n_gpu = len(gpu["boxes"])

    if n_cpu == n_gpu:
        count_agreement += 1

    # Compare unambiguous single-head frames
    if n_cpu != 1 or n_gpu != 1:
        continue

    iou = calculate_iou(
        cpu["boxes"][0],
        gpu["boxes"][0]
    )

    if iou < 0.50:
        continue

    a = cpu["keypoints"][0]
    b = gpu["keypoints"][0]

    valid = (
        (a[:, 2] >= KP_CONF) &
        (b[:, 2] >= KP_CONF) &
        np.isfinite(a).all(axis=1) &
        np.isfinite(b).all(axis=1)
    )

    errors = np.linalg.norm(
        a[valid, :2] - b[valid, :2],
        axis=1
    )

    comparison.append({
        "frame_id": i,
        "scene": samples[i]["scene"],
        "bbox_iou": iou,
        "confidence_difference": abs(
            cpu["scores"][0] - gpu["scores"][0]
        ),
        "compared_keypoints": int(valid.sum()),
        "keypoint_mean_difference_px": (
            errors.mean() if len(errors)
            else np.nan
        )
    })

comparison_df = pd.DataFrame(comparison)

# ==========================================
# 5. FINAL BENCHMARK REPORT
# ==========================================

speedup = (
    cpu_df["inference_ms"].median() /
    gpu_df["inference_ms"].median()
)

print("\n=== FINAL BENCHMARK ===")

print("Median speedup:", round(speedup, 2), "x")

print(
    "Detection count agreement:",
    f"{count_agreement}/{len(samples)}"
)

print("Matched single-head frames:", len(comparison_df))

if not comparison_df.empty:

    print("Mean bbox IoU:", round(
        comparison_df["bbox_iou"].mean(), 4
    ))

    print("Mean confidence difference:", round(
        comparison_df["confidence_difference"].mean(), 4
    ))

    print("Total compared keypoints:",
          comparison_df["compared_keypoints"].sum())

    print("Mean keypoint difference:", round(
        comparison_df[
            "keypoint_mean_difference_px"
        ].mean(), 4
    ), "px")

else:
    print("No comparable single-head predictions")

pd.concat(
    [cpu_df, gpu_df],
    ignore_index=True
).to_csv(
    OUTPUT / "latency_benchmark.csv",
    index=False
)

comparison_df.to_csv(
    OUTPUT / "prediction_consistency.csv",
    index=False
)

print("\nOutput:", OUTPUT)
print("=== BENCHMARK COMPLETED ===")
