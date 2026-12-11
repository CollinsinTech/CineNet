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

previous_gray = None
previous_depth = None
locked_low = None
locked_high = None

print("CineNet Temporal Depth Stabiliser")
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

        # Lock the display range on the first frame
        if locked_low is None:
            locked_low = float(np.percentile(raw_depth, 2))
            locked_high = float(np.percentile(raw_depth, 98))

        depth_range = max(locked_high - locked_low, 1e-6)

        raw = np.clip(
            (raw_depth - locked_low) / depth_range,
            0, 1
        ).astype(np.float32)

        if previous_gray is None:
            stable = raw.copy()
        else:
            # Backward optical flow:
            # Current-frame coordinates map into previous frame
            flow = cv2.calcOpticalFlowFarneback(
                gray,
                previous_gray,
                None,
                0.5,
                3,
                21,
                3,
                5,
                1.2,
                0
            )

            grid_x, grid_y = np.meshgrid(
                np.arange(w, dtype=np.float32),
                np.arange(h, dtype=np.float32)
            )

            map_x = grid_x + flow[:, :, 0]
            map_y = grid_y + flow[:, :, 1]

            warped_previous = cv2.remap(
                previous_depth,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            # Detect pixels where temporal estimates disagree
            difference = np.abs(raw - warped_previous)

            # Trust current depth more when estimates disagree
            current_weight = np.clip(
                0.25 + difference * 3.0,
                0.25,
                0.90
            )

            stable = (
                warped_previous * (1.0 - current_weight)
                + raw * current_weight
            )

            # Avoid using invalid warped pixels
            valid = (
                (map_x >= 0) & (map_x < w - 1)
                & (map_y >= 0) & (map_y < h - 1)
            )

            stable[~valid] = raw[~valid]

        stable = np.clip(stable, 0, 1).astype(np.float32)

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

        cv2.imshow("CineNet Temporal Depth Stabiliser", display)

        previous_gray = gray.copy()
        previous_depth = stable.copy()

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
