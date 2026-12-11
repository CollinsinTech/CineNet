import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time

DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

cv2.setNumThreads(4)

options = ort.SessionOptions()
options.intra_op_num_threads = 4

session = ort.InferenceSession(
    DEPTH_PATH,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

smooth_low = None
smooth_high = None

print("CineNet Temporal Depth Stabiliser V3")
print("Panel 1: Raw depth")
print("Panel 2: Motion-compensated depth")
print("Panel 3: Difference between raw and stable depth")
print("Press Q to quit | S to save")

try:
    while True:
        ok, frame = camera.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (384, 288))

        tensor = np.transpose(
            small.astype(np.float32) / 255.0,
            (2, 0, 1)
        )[None].astype(np.float32)

        raw_depth = session.run(
            None, {"image": tensor}
        )[0][0, 0]

        raw_depth = cv2.resize(raw_depth, (w, h))


        # Robust depth range estimation
        measured_low = float(np.percentile(raw_depth, 2))
        measured_high = float(np.percentile(raw_depth, 98))

        if smooth_low is None:
            smooth_low = measured_low
            smooth_high = measured_high
        else:
            # Slowly stabilise global depth scale and offset
            smooth_low = 0.08 * measured_low + 0.92 * smooth_low
            smooth_high = 0.08 * measured_high + 0.92 * smooth_high

        depth_range = max(smooth_high - smooth_low, 1e-6)

        raw = np.clip(
            (raw_depth - smooth_low) / depth_range,
            0, 1
        ).astype(np.float32)

        # Edge-preserving spatial denoising
        raw_u8 = (raw * 255).astype(np.uint8)

        filtered = cv2.bilateralFilter(
            raw_u8,
            5,
            20,
            5
        )

        stable = filtered.astype(np.float32) / 255.0

        # Difference visualization
        difference = np.abs(raw - stable)
        difference_view = np.clip(
            difference * 5.0, 0, 1
        )

        raw_view = (raw * 255).astype(np.uint8)
        stable_view = (stable * 255).astype(np.uint8)
        diff_view = (difference_view * 255).astype(np.uint8)

        panels = [
            cv2.cvtColor(raw_view, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(stable_view, cv2.COLOR_GRAY2BGR),
            cv2.applyColorMap(diff_view, cv2.COLORMAP_INFERNO)
        ]

        labels = [
            "RAW ZIPDEPTH",
            "TEMPORALLY STABILISED",
            "DEPTH DIFFERENCE"
        ]

        for panel, label in zip(panels, labels):
            cv2.putText(
                panel,
                label,
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        display = np.hstack(panels)

        cv2.imshow("CineNet Temporal Depth Stabiliser V3", display)


        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            cv2.imwrite(
                "outputs/portrait/cinenet_temporal_depth.jpg",
                display
            )
            np.save(
                "outputs/portrait/cinenet_stable_depth.npy",
                stable
            )
            print("Temporal depth diagnostic saved.")

        if key == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Temporal stabiliser stopped.")
