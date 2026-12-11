import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time
import os

SEGMENTER_PATH = "models/portrait/selfie_segmenter.tflite"
DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

cv2.setNumThreads(2)

_depth_ema = None
_focus_ema = None
_blur_ema = None


def refine_mask(frame, mask):
    # Use image edges to refine the segmentation boundary.
    guide = frame.astype(np.float32) / 255.0
    source_mask = mask.astype(np.float32)

    refined = cv2.ximgproc.guidedFilter(
        guide, source_mask, radius=8, eps=1e-3
    )

    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def render_cinematic(frame, mask, depth, black, white, gamma, focus_value, aperture):
    global _depth_ema, _focus_ema, _blur_ema

    h, w = frame.shape[:2]

    # Calibrate raw depth using black and white levels
    black = black / 255.0
    white = max(white / 255.0, black + 0.01)

    calibrated = np.clip((depth - black) / (white - black), 0, 1)
    gamma_value = max(gamma / 100.0, 0.05)
    calibrated = np.power(calibrated, 1.0 / gamma_value).astype(np.float32)

    # Smooth depth spatially and temporally
    calibrated = cv2.GaussianBlur(calibrated, (0, 0), 1.5)

    if _depth_ema is None or _depth_ema.shape != calibrated.shape:
        _depth_ema = calibrated.copy()
    else:
        cv2.accumulateWeighted(calibrated, _depth_ema, 0.20)

    stable_depth = _depth_ema

    # Automatic focus uses the segmented subject's median depth.
    # Manual focus uses the Focus slider.
    subject_depth = stable_depth[mask > 0.70]

    if subject_depth.size < 100:
        return frame.copy(), 0.0, stable_depth

    measured_focus = float(np.median(subject_depth))

    if focus_value < 0:
        target_focus = measured_focus
    else:
        target_focus = focus_value / 255.0

    if _focus_ema is None:
        _focus_ema = target_focus
    else:
        _focus_ema = 0.18 * target_focus + 0.82 * _focus_ema

    focus = float(_focus_ema)

    # Only farther regions receive background blur.
    far_score = np.clip(
        (focus - stable_depth) / max(focus, 0.05),
        0, 1
    )

    far_score = cv2.GaussianBlur(
        far_score.astype(np.float32), (0, 0), 1.5
    )

    if _blur_ema is None or _blur_ema.shape != far_score.shape:
        _blur_ema = far_score.copy()
    else:
        cv2.accumulateWeighted(far_score, _blur_ema, 0.18)

    far_score = _blur_ema

    # Aperture controls blur intensity.
    strength = aperture / 100.0

    if strength <= 0.001:
        background = frame.copy()
    else:
        # Blur at reduced resolution to reduce CPU cost.
        scale = 0.5
        small_w = max(2, int(w * scale))
        small_h = max(2, int(h * scale))

        small_frame = cv2.resize(
            frame, (small_w, small_h),
            interpolation=cv2.INTER_AREA
        )

        medium_kernel = 5
        strong_kernel = 2 * int(3 + strength * 9) + 1

        medium_blur = cv2.GaussianBlur(
            small_frame, (medium_kernel, medium_kernel), 0
        )

        strong_blur = cv2.GaussianBlur(
            small_frame, (strong_kernel, strong_kernel), 0
        )

        # Upscale blur layers to original resolution.
        medium_blur = cv2.resize(
            medium_blur, (w, h), interpolation=cv2.INTER_LINEAR
        )

        strong_blur = cv2.resize(
            strong_blur, (w, h), interpolation=cv2.INTER_LINEAR
        )

        # Farther pixels receive progressively stronger blur.
        strong_weight = np.clip(far_score * strength, 0, 1)
        medium_weight = 1.0 - strong_weight

        background = cv2.blendLinear(
            medium_blur,
            strong_blur,
            medium_weight.astype(np.float32),
            strong_weight.astype(np.float32)
        )

    # Restore the sharp segmented subject.
    alpha = np.clip(mask, 0, 1).astype(np.float32)

    final = cv2.blendLinear(
        background,
        frame,
        1.0 - alpha,
        alpha
    )

    return final, focus, stable_depth


# ONNX Runtime
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1

depth_session = ort.InferenceSession(
    DEPTH_PATH,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

# MediaPipe segmentation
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

# Live controls
window = "CineNet Renderer V2"
cv2.namedWindow(window, cv2.WINDOW_NORMAL)

cv2.createTrackbar("Black", window, 0, 254, lambda x: None)
cv2.createTrackbar("White", window, 255, 255, lambda x: None)
cv2.createTrackbar("Gamma x100", window, 100, 300, lambda x: None)
cv2.createTrackbar("Focus (0=Auto)", window, 0, 255, lambda x: None)
cv2.createTrackbar("Aperture", window, 70, 100, lambda x: None)

previous_timestamp = -1
fps = 0.0
frame_count = 0
fps_start = time.perf_counter()

os.makedirs("outputs/portrait", exist_ok=True)

print("CineNet Cinematic Renderer V2")
print("Adjust Black, White, Gamma, Focus and Aperture.")
print("Focus = 0 means automatic subject focus.")
print("Press S to save | Q to quit")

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
            mask = np.clip(mask, 0, 1).astype(np.float32)
            mask = refine_mask(frame, mask)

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

            # Read controls
            black = cv2.getTrackbarPos("Black", window)
            white = cv2.getTrackbarPos("White", window)
            gamma = cv2.getTrackbarPos("Gamma x100", window)
            focus_value = cv2.getTrackbarPos("Focus (0=Auto)", window)
            aperture = cv2.getTrackbarPos("Aperture", window)

            if white <= black:
                white = min(255, black + 1)

            # Render
            cinematic, focus, calibrated_depth = render_cinematic(
                frame, mask, depth,
                black, white, gamma,
                -1 if focus_value == 0 else focus_value,
                aperture
            )

            frame_count += 1
            elapsed = time.perf_counter() - fps_start

            if elapsed >= 1:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = time.perf_counter()

            left = cv2.resize(frame, (480, 360))
            right = cv2.resize(cinematic, (480, 360))

            cv2.putText(
                left, "ORIGINAL", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2
            )

            cv2.putText(
                right, "CINENET V2", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2
            )

            display = np.hstack([left, right])

            cv2.putText(
                display,
                f"FPS: {fps:.1f} | FOCUS: {focus:.3f} | APERTURE: {aperture}",
                (12, 390),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                cv2.imwrite(
                    "outputs/portrait/cinenet_renderer_v2.jpg",
                    display
                )
                cv2.imwrite(
                    "outputs/portrait/cinenet_v2_depth.png",
                    (calibrated_depth * 255).astype(np.uint8)
                )
                print("Saved V2 render and depth map.")

            if key == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("CineNet Renderer V2 stopped.")
