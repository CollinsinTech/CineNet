import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time

SEGMENTER_PATH = "models/portrait/selfie_segmenter.tflite"
DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

options = ort.SessionOptions()
options.intra_op_num_threads = 4

depth_session = ort.InferenceSession(
    DEPTH_PATH,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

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

# Blur strength controls
MAX_BLUR = 35
FOCUS_THRESHOLD = 0.08

def depth_blur(frame, mask, depth):
    h, w = frame.shape[:2]

    # Normalize relative depth for this frame
    low, high = np.percentile(depth, [2, 98])
    d = np.clip((depth - low) / (high - low + 1e-8), 0, 1)

    # Use the median depth of the confidently segmented person
    subject_pixels = d[mask > 0.70]

    if len(subject_pixels) < 100:
        return frame.copy()

    focus_depth = float(np.median(subject_pixels))

    # Distance from selected focus plane
    distance = np.abs(d - focus_depth)

    # Keep the subject sharp; blur background according to depth
    strength = np.clip(
        (distance - FOCUS_THRESHOLD) / 0.40,
        0, 1
    )
    strength *= (1 - mask)

    # Multi-level Gaussian blur
    blur_levels = [
        frame,
        cv2.GaussianBlur(frame, (7, 7), 0),
        cv2.GaussianBlur(frame, (17, 17), 0),
        cv2.GaussianBlur(frame, (31, 31), 0),
        cv2.GaussianBlur(frame, (MAX_BLUR | 1, MAX_BLUR | 1), 0)
    ]

    result = frame.astype(np.float32)
    levels = len(blur_levels) - 1

    # Blend progressively stronger blur at greater depth differences
    for i in range(1, levels + 1):
        lower = (i - 1) / levels
        upper = i / levels

        weight = np.clip(
            (strength - lower) / (upper - lower),
            0, 1
        )

        result = (
            result * (1 - weight[:, :, None])
            + blur_levels[i].astype(np.float32) * weight[:, :, None]
        )

    return np.clip(result, 0, 255).astype(np.uint8)


previous_timestamp = -1
fps = 0
count = 0
fps_start = time.perf_counter()

print("CineNet Live Depth Blur")
print("Move closer/farther to test depth response.")
print("Press Q to quit | Press S to save a comparison.")

try:
    with mp.tasks.vision.ImageSegmenter.create_from_options(
        segmenter_options
    ) as segmenter:

        while True:
            ok, frame = camera.read()
            if not ok:
                break

            start = time.perf_counter()
            h, w = frame.shape[:2]

            # Person segmentation
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.perf_counter() * 1000)
            timestamp = max(timestamp, previous_timestamp + 1)
            previous_timestamp = timestamp

            seg = segmenter.segment_for_video(mp_image, timestamp)
            mask = np.squeeze(seg.confidence_masks[0].numpy_view())
            mask = cv2.resize(mask, (w, h))
            mask = np.clip(mask, 0, 1)

            # Depth estimation
            small = cv2.resize(rgb, (384, 288))
            tensor = np.transpose(
                small.astype(np.float32) / 255.0,
                (2, 0, 1)
            )[None].astype(np.float32)

            depth = depth_session.run(
                None, {"image": tensor}
            )[0][0, 0]

            depth = cv2.resize(depth, (w, h))

            # Depth-dependent background blur
            cinematic = depth_blur(frame, mask, depth)

            # Display
            count += 1
            elapsed = time.perf_counter() - fps_start
            if elapsed >= 1:
                fps = count / elapsed
                count = 0
                fps_start = time.perf_counter()

            original_panel = cv2.resize(frame, (480, 360))
            cinematic_panel = cv2.resize(cinematic, (480, 360))

            cv2.putText(
                original_panel, "ORIGINAL", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2
            )
            cv2.putText(
                cinematic_panel, "CINENET DEPTH BLUR", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2
            )

            display = np.hstack([
                original_panel, cinematic_panel
            ])

            cv2.putText(
                display, f"FPS: {fps:.1f}",
                (15, 390), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.imshow("CineNet - Live Cinematic Blur", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                cv2.imwrite(
                    "outputs/portrait/cinenet_live_blur.jpg",
                    display
                )
                print("Saved: outputs/portrait/cinenet_live_blur.jpg")

            if key == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("CineNet blur test stopped.")
