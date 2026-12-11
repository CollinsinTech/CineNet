from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time

SEGMENTER_PATH = "models/portrait/selfie_segmenter.tflite"
DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

OUTPUT = Path("outputs/portrait")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Configure depth model
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 4

depth_session = ort.InferenceSession(
    DEPTH_PATH,
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

# Configure MediaPipe video segmentation
segmenter_options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=SEGMENTER_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_category_mask=False,
    output_confidence_masks=True
)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

previous_timestamp = -1
frame_count = 0
fps = 0
fps_start = time.perf_counter()
last_mask = None
last_depth = None

print("CineNet Real-Time Cinematic Engine")
print("Models: MediaPipe + ZipDepth")
print("Press Q to quit | Press S to save a diagnostic frame")

try:
    with mp.tasks.vision.ImageSegmenter.create_from_options(
        segmenter_options
    ) as segmenter:

        while True:
            success, frame = camera.read()
            if not success:
                break

            frame_start = time.perf_counter()
            h, w = frame.shape[:2]

            # 1. Person segmentation
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.perf_counter() * 1000)
            timestamp = max(timestamp, previous_timestamp + 1)
            previous_timestamp = timestamp

            seg_result = segmenter.segment_for_video(
                mp_image, timestamp
            )

            mask = np.squeeze(
                seg_result.confidence_masks[0].numpy_view()
            )
            mask = cv2.resize(mask, (w, h))
            mask = np.clip(mask, 0, 1)
            last_mask = mask

            # 2. Depth estimation at native 4:3 model dimensions
            depth_rgb = cv2.resize(rgb, (384, 288))
            tensor = np.transpose(
                depth_rgb.astype(np.float32) / 255.0,
                (2, 0, 1)
            )[None].astype(np.float32)

            depth = depth_session.run(
                None, {"image": tensor}
            )[0][0, 0]

            depth = cv2.resize(depth, (w, h))
            last_depth = depth

            # 3. Depth visualization
            low, high = np.percentile(depth, [2, 98])
            normalized = np.clip(
                (depth - low) / (high - low + 1e-8),
                0, 1
            )

            depth_visual = cv2.applyColorMap(
                (normalized * 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO
            )

            # 4. Combined diagnostic overlay
            green = np.zeros_like(frame)
            green[:, :, 1] = 255

            alpha = (mask * 0.45)[:, :, None]

            combined = (
                depth_visual.astype(np.float32) * (1 - alpha)
                + green.astype(np.float32) * alpha
            ).clip(0, 255).astype(np.uint8)

            # 5. Calculate complete pipeline performance
            frame_time = (time.perf_counter() - frame_start) * 1000
            frame_count += 1

            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = time.perf_counter()

            # Build four-panel display
            panels = [
                ("CAMERA", frame),
                ("PERSON MASK", cv2.cvtColor(
                    (mask * 255).astype(np.uint8),
                    cv2.COLOR_GRAY2BGR
                )),
                ("ZIPDEPTH", depth_visual),
                ("MASK + DEPTH", combined)
            ]

            resized = []
            for title, panel in panels:
                panel = cv2.resize(panel, (480, 360))
                cv2.putText(
                    panel, title, (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2
                )
                resized.append(panel)

            top = np.hstack(resized[:2])
            bottom = np.hstack(resized[2:])
            display = np.vstack([top, bottom])

            cv2.putText(
                display,
                f"PIPELINE: {fps:.1f} FPS | FRAME: {frame_time:.1f} ms",
                (15, 735),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.imshow("CineNet - Real-Time Cinematic Engine", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                cv2.imwrite(
                    str(OUTPUT / "realtime_diagnostic.jpg"),
                    display
                )
                cv2.imwrite(
                    str(OUTPUT / "realtime_mask.png"),
                    (mask * 255).astype(np.uint8)
                )
                np.save(
                    str(OUTPUT / "realtime_depth.npy"),
                    depth
                )
                print("Diagnostic frames saved.")

            if key == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Real-time test stopped.")
