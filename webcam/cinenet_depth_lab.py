import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time

SEGMENTER_PATH = "models/portrait/selfie_segmenter.tflite"
DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

cv2.setNumThreads(4)

# Load ZipDepth
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 4

depth_session = ort.InferenceSession(
    DEPTH_PATH,
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

# Load MediaPipe segmentation
segmenter_options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=SEGMENTER_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_category_mask=False,
    output_confidence_masks=True
)

# Webcam
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

# Interface
cv2.namedWindow("CineNet Depth Lab", cv2.WINDOW_NORMAL)

def nothing(value):
    pass

cv2.createTrackbar("Black Level", "CineNet Depth Lab", 0, 254, nothing)
cv2.createTrackbar("White Level", "CineNet Depth Lab", 255, 255, nothing)
cv2.createTrackbar("Gamma x100", "CineNet Depth Lab", 100, 300, nothing)
cv2.createTrackbar("Focus Level", "CineNet Depth Lab", 128, 255, nothing)

previous_timestamp = -1
fps_start = time.perf_counter()
frame_count = 0
fps = 0

print("CineNet Depth Lab")
print("White = nearer | Black = farther")
print("Adjust Levels and focus using the trackbars.")
print("Press Q to quit | S to save diagnostic")

try:
    with mp.tasks.vision.ImageSegmenter.create_from_options(
        segmenter_options
    ) as segmenter:

        while True:
            ok, frame = camera.read()
            if not ok:
                break

            h, w = frame.shape[:2]

            # RGB input
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # MediaPipe segmentation
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.perf_counter() * 1000)
            timestamp = max(timestamp, previous_timestamp + 1)
            previous_timestamp = timestamp

            segmentation = segmenter.segment_for_video(
                mp_image, timestamp
            )

            mask = np.squeeze(
                segmentation.confidence_masks[0].numpy_view()
            )

            mask = cv2.resize(mask, (w, h))
            mask = np.clip(mask, 0, 1)

            # ZipDepth inference
            small = cv2.resize(rgb, (384, 288))

            tensor = np.transpose(
                small.astype(np.float32) / 255.0,
                (2, 0, 1)
            )[None].astype(np.float32)

            depth = depth_session.run(
                None, {"image": tensor}
            )[0][0, 0]

            depth = cv2.resize(depth, (w, h))

            # Raw depth visualisation
            low = float(np.percentile(depth, 2))
            high = float(np.percentile(depth, 98))

            depth_range = max(high - low, 1e-6)

            raw = np.clip(
                (depth - low) / depth_range,
                0, 1
            )

            raw_gray = (raw * 255).astype(np.uint8)

            # Levels controls
            black = cv2.getTrackbarPos(
                "Black Level", "CineNet Depth Lab"
            )

            white = cv2.getTrackbarPos(
                "White Level", "CineNet Depth Lab"
            )

            gamma_value = cv2.getTrackbarPos(
                "Gamma x100", "CineNet Depth Lab"
            )

            focus_level = cv2.getTrackbarPos(
                "Focus Level", "CineNet Depth Lab"
            )

            white = max(white, black + 1)
            gamma = max(gamma_value / 100.0, 0.01)

            # After Effects-style Levels adjustment
            calibrated = np.clip(
                (raw * 255.0 - black) / (white - black),
                0, 1
            )

            calibrated = np.power(
                calibrated, 1.0 / gamma
            )

            calibrated_gray = (
                calibrated * 255
            ).astype(np.uint8)

            # Subject-only depth map
            subject_depth = (
                calibrated * mask
            )

            subject_gray = (
                subject_depth * 255
            ).astype(np.uint8)

            # Highlight pixels around selected focus depth
            focus_difference = np.abs(
                calibrated_gray.astype(np.int16) - focus_level
            )

            focus_band = (
                focus_difference <= 5
            ).astype(np.uint8) * 255

            subject_view = cv2.cvtColor(
                subject_gray, cv2.COLOR_GRAY2BGR
            )

            subject_view[focus_band > 0] = (
                subject_view[focus_band > 0] * 0.5
                + np.array([0, 0, 255]) * 0.5
            ).astype(np.uint8)

            # Prepare four panels
            panels = [
                frame.copy(),
                cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(
                    calibrated_gray, cv2.COLOR_GRAY2BGR
                ),
                subject_view
            ]

            labels = [
                "1. ORIGINAL",
                "2. RAW ZIPDEPTH",
                "3. CALIBRATED LEVELS",
                "4. SUBJECT DEPTH / FOCUS"
            ]

            for panel, label in zip(panels, labels):
                cv2.putText(
                    panel, label, (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2
                )

            # FPS
            frame_count += 1
            elapsed = time.perf_counter() - fps_start

            if elapsed >= 1:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = time.perf_counter()

            top = np.hstack([
                cv2.resize(panels[0], (480, 360)),
                cv2.resize(panels[1], (480, 360))
            ])

            bottom = np.hstack([
                cv2.resize(panels[2], (480, 360)),
                cv2.resize(panels[3], (480, 360))
            ])

            display = np.vstack([top, bottom])

            cv2.putText(
                display,
                f"FPS: {fps:.1f} | BLACK: {black} | WHITE: {white} | GAMMA: {gamma:.2f} | FOCUS: {focus_level}",
                (12, 745),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2
            )

            cv2.imshow("CineNet Depth Lab", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                cv2.imwrite(
                    "outputs/portrait/cinenet_depth_lab.jpg",
                    display
                )

                cv2.imwrite(
                    "outputs/portrait/cinenet_raw_depth.png",
                    raw_gray
                )

                cv2.imwrite(
                    "outputs/portrait/cinenet_calibrated_depth.png",
                    calibrated_gray
                )

                cv2.imwrite(
                    "outputs/portrait/cinenet_subject_depth.png",
                    subject_gray
                )

                print("Depth Lab diagnostic saved.")

            if key == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("CineNet Depth Lab stopped.")
