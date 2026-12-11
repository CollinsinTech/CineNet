import cv2
cv2.setNumThreads(4)
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import time

SEGMENTER_PATH = "models/portrait/selfie_segmenter.tflite"
DEPTH_PATH = "checkpoints/zipdepth_base_npu_288x384.onnx"

MAX_BLUR = 25
FOCUS_MASK_THRESHOLD = 0.70

def render_cinematic(frame, mask, depth):
    h, w = frame.shape[:2]

    # Smooth depth slightly to reduce noisy blur boundaries
    depth_smooth = cv2.GaussianBlur(depth, (0, 0), 3.0)

    # Determine the automatic focus depth from the person
    subject_depth = depth_smooth[mask > FOCUS_MASK_THRESHOLD]

    if subject_depth.size < 100:
        return frame.copy(), 0.0

    focus_depth = float(np.median(subject_depth))

    # Only blur objects farther away than the focus plane
    farthest = float(np.percentile(depth_smooth, 2))
    depth_range = max(focus_depth - farthest, 1e-6)

    far_score = np.clip(
        (focus_depth - depth_smooth) / depth_range,
        0, 1
    )

    # Smooth depth-dependent blur transition
    far_score = cv2.GaussianBlur(far_score, (0, 0), 2.0)

    # Build progressively blurred background layers
    radii = [0, 3, 7, 13, MAX_BLUR]
    blur_layers = [frame]

    for radius in radii[1:]:
        k = radius * 2 + 1
        blur_layers.append(
            cv2.GaussianBlur(frame, (k, k), 0)
        )

    # Blend blur levels according to distance
    result = frame.astype(np.float32)
    levels = len(radii) - 1

    for i in range(1, levels + 1):
        lower = (i - 1) / levels
        upper = i / levels

        weight = np.clip(
            (far_score - lower) / (upper - lower),
            0, 1
        )

        result = (
            result * (1 - weight[:, :, None])
            + blur_layers[i].astype(np.float32)
              * weight[:, :, None]
        )

    background = np.clip(result, 0, 255).astype(np.uint8)

    # Preserve original subject as a separate sharp foreground layer
    alpha = np.clip(mask, 0, 1)[:, :, None]

    final = (
        frame.astype(np.float32) * alpha
        + background.astype(np.float32) * (1 - alpha)
    )

    return np.clip(final, 0, 255).astype(np.uint8), focus_depth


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
stage_times = {"segmentation": [], "depth": [], "render": [], "display": []}
profile_frames = 0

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
            stage_start = time.perf_counter()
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

            stage_times["segmentation"].append((time.perf_counter() - stage_start) * 1000)
            stage_start = time.perf_counter()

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

            stage_times["depth"].append((time.perf_counter() - stage_start) * 1000)
            stage_start = time.perf_counter()

            # Layered rendering
            cinematic, focus_depth = render_cinematic(
                frame, mask, depth
            )

            stage_times["render"].append((time.perf_counter() - stage_start) * 1000)
            stage_start = time.perf_counter()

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
            stage_times["display"].append((time.perf_counter() - stage_start) * 1000)
            profile_frames += 1

            if profile_frames >= 30:
                print("\n--- STAGE PROFILE (average ms) ---")
                for name, values in stage_times.items():
                    print(f"{name:15s}: {np.mean(values):.2f} ms")
                    values.clear()
                profile_frames = 0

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


