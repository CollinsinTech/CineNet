from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import time

MODEL = "models/portrait/selfie_segmenter.tflite"

BaseOptions = mp.tasks.BaseOptions
ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
RunningMode = mp.tasks.vision.RunningMode

options = ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path=MODEL),
    running_mode=RunningMode.VIDEO,
    output_category_mask=False,
    output_confidence_masks=True
)

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

with ImageSegmenter.create_from_options(options) as segmenter:
    start = time.perf_counter()
    previous_timestamp = -1
    frame_count = 0
    fps = 0

    print("CineNet Portrait Segmentation Test")
    print("Press Q to quit.")

    while True:
        success, frame = camera.read()
        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int((time.perf_counter() - start) * 1000)
        timestamp = max(timestamp, previous_timestamp + 1)
        previous_timestamp = timestamp

        result = segmenter.segment_for_video(mp_image, timestamp)

        mask = result.confidence_masks[0].numpy_view()
        mask = np.squeeze(mask)
        mask = np.clip(mask, 0, 1)

        mask_display = (mask * 255).astype(np.uint8)
        mask_display = cv2.resize(
            mask_display,
            (frame.shape[1], frame.shape[0])
        )

        mask_bgr = cv2.cvtColor(mask_display, cv2.COLOR_GRAY2BGR)

        frame_count += 1
        elapsed = time.perf_counter() - start
        if elapsed >= 1:
            fps = frame_count / elapsed
            frame_count = 0
            start = time.perf_counter()

        cv2.putText(
            mask_bgr,
            f"SEGMENTATION: {fps:.1f} FPS",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        combined = np.hstack((frame, mask_bgr))
        cv2.imshow("CineNet Portrait Engine - Original | Person Mask", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
