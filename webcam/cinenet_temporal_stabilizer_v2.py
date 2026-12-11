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

print("CineNet Temporal Depth Stabiliser V2")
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


        # Normalise each frame independently using robust percentiles
        low = float(np.percentile(raw_depth, 2))
        high = float(np.percentile(raw_depth, 98))
        depth_range = max(high - low, 1e-6)

        raw = np.clip(
            (raw_depth - low) / depth_range,
            0, 1
        ).astype(np.float32)

        if previous_gray is None:
            stable = raw.copy()
        else:
            # Current-frame coordinates -> previous-frame coordinates
            flow = cv2.calcOpticalFlowFarneback(
                gray,
                previous_gray,
                None,
                0.5, 3, 21, 3, 5, 1.2, 0
            )

            grid_x, grid_y = np.meshgrid(
                np.arange(w, dtype=np.float32),
                np.arange(h, dtype=np.float32)
            )

            map_x = grid_x + flow[:, :, 0]
            map_y = grid_y + flow[:, :, 1]

            valid = (
                (map_x >= 0) & (map_x < w - 1)
                & (map_y >= 0) & (map_y < h - 1)
            )

            warped_previous = cv2.remap(
                previous_depth,
                map_x, map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            warped_gray = cv2.remap(
                previous_gray,
                map_x, map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            # Keep only locations with reliable visual correspondence
            photometric_error = cv2.absdiff(gray, warped_gray)
            flow_magnitude = np.sqrt(
                flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2
            )

            reliable = (
                valid
                & (photometric_error < 25)
                & (flow_magnitude < 40)
            )

            # Fit current depth to the previous depth reference:
            # previous_depth ~= scale * raw + offset
            sample = reliable[::4, ::4]
            x = raw[::4, ::4][sample].astype(np.float64)
            y = warped_previous[::4, ::4][sample].astype(np.float64)

            scale = 1.0
            offset = 0.0

            if x.size >= 500 and np.std(x) > 1e-5:
                keep = np.ones(x.shape, dtype=bool)

                for _ in range(3):
                    if np.count_nonzero(keep) < 300:
                        break

                    matrix = np.column_stack([
                        x[keep], np.ones(np.count_nonzero(keep))
                    ])

                    scale, offset = np.linalg.lstsq(
                        matrix, y[keep], rcond=None
                    )[0]

                    residual = y - (scale * x + offset)
                    median_residual = np.median(residual[keep])
                    mad = np.median(
                        np.abs(residual[keep] - median_residual)
                    )

                    threshold = max(0.025, 2.5 * 1.4826 * mad)
                    keep = np.abs(
                        residual - median_residual
                    ) < threshold

                scale = float(np.clip(scale, 0.5, 2.0))
                offset = float(np.clip(offset, -0.5, 0.5))

            aligned = np.clip(
                scale * raw + offset, 0, 1
            ).astype(np.float32)

            # Adaptive blending: trust current depth more at disagreements
            difference = np.abs(aligned - warped_previous)

            current_weight = np.clip(
                0.15 + difference * 2.0,
                0.15,
                0.70
            ).astype(np.float32)

            # Do not reuse previous depth where correspondence is unreliable
            current_weight[~reliable] = 1.0

            stable = (
                warped_previous * (1.0 - current_weight)
                + aligned * current_weight
            )

            stable[~valid] = aligned[~valid]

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
