import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time

SEGMENTER_PATH = "models/portrait/selfie_segmenter.tflite"
DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

MAX_BLUR = 25
FOCUS_MASK_THRESHOLD = 0.70


_depth_ema = None
_focus_ema = None
_blur_ema = None

def render_cinematic(frame, mask, depth):
    global _depth_ema, _focus_ema, _blur_ema
    h, w = frame.shape[:2]

    depth_smooth = cv2.GaussianBlur(depth, (0, 0), 3.0)

    # Temporal depth stabilisation
    if _depth_ema is None or _depth_ema.shape != depth_smooth.shape:
        _depth_ema = depth_smooth.copy()
    else:
        cv2.accumulateWeighted(depth_smooth, _depth_ema, 0.20)

    depth_smooth = _depth_ema.copy()

    subject_depth = depth_smooth[mask > FOCUS_MASK_THRESHOLD]

    if subject_depth.size < 100:
        return frame.copy(), 0.0

    measured_focus = float(np.median(subject_depth))

    # Smooth focus changes between frames
    if _focus_ema is None:
        _focus_ema = measured_focus
    else:
        _focus_ema = 0.15 * measured_focus + 0.85 * _focus_ema

    focus_depth = _focus_ema
    farthest = float(np.percentile(depth_smooth, 2))
    depth_range = max(focus_depth - farthest, 1e-6)

    far_score = np.clip(
        (focus_depth - depth_smooth) / depth_range,
        0, 1
    ).astype(np.float32)

    far_score = cv2.GaussianBlur(far_score, (0, 0), 2.0)

    # Stabilise the actual depth-dependent blur map
    if _blur_ema is None or _blur_ema.shape != far_score.shape:
        _blur_ema = far_score.copy()
    else:
        cv2.accumulateWeighted(far_score, _blur_ema, 0.12)

    far_score = _blur_ema.copy()

    # Two background blur strengths
    medium_blur = cv2.GaussianBlur(frame, (15, 15), 0)
    strong_blur = cv2.GaussianBlur(frame, (51, 51), 0)

    # Blend medium and strong blur according to depth
    background = cv2.blendLinear(
        medium_blur,
        strong_blur,
        1.0 - far_score,
        far_score
    )

    # Restore the original sharp foreground subject
    alpha = np.clip(mask, 0, 1).astype(np.float32)

    final = cv2.blendLinear(
        background,
        frame,
        1.0 - alpha,
        alpha
    )

    return final, focus_depth


# Initialize depth model
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 4

depth_session = ort.InferenceSession(
    DEPTH_PATH,
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

# Initialize segmentation model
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
fps = 0
count = 0
fps_start = time.perf_counter()

print("CineNet Layered Depth Renderer")
print("Far background = strong blur")
print("Near background = weaker blur")
print("Subject = sharp foreground layer")
print("Press Q to quit | S to save")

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

            segmentation = segmenter.segment_for_video(
                mp_image, timestamp
            )

            mask = np.squeeze(
                segmentation.confidence_masks[0].numpy_view()
            )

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

            # Layered rendering
            cinematic, focus_depth = render_cinematic(
                frame, mask, depth
            )

            # Performance measurement
            count += 1
            elapsed = time.perf_counter() - fps_start

            if elapsed >= 1:
                fps = count / elapsed
                count = 0
                fps_start = time.perf_counter()

            # Display original and rendered result
            left = cv2.resize(frame, (480, 360))
            right = cv2.resize(cinematic, (480, 360))

            cv2.putText(
                left, "ORIGINAL", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2
            )

            cv2.putText(
                right, "CINENET LAYERED BLUR", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2
            )

            display = np.hstack([left, right])

            cv2.putText(
                display,
                f"FPS: {fps:.1f} | FOCUS DEPTH: {focus_depth:.4f}",
                (12, 390),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0, 255, 0), 2
            )

            cv2.imshow("CineNet - Layered Cinematic Renderer", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                cv2.imwrite(
                    "outputs/portrait/cinenet_layered_blur.jpg",
                    display
                )
                print("Saved layered blur comparison.")

            if key == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("CineNet renderer stopped.")
