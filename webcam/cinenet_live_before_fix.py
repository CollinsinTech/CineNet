import cv2
import time
import numpy as np
import onnxruntime as ort

MODEL_PATH = "checkpoints/cinenet_v1.onnx"
CAMERA_INDEX = 0
MODEL_SIZE = 256
DETAIL_STRENGTH = 0.65

# Configure ONNX Runtime
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

print("CineNet ONNX loaded successfully.")

# Open webcam
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

fps_values = []
previous_time = time.perf_counter()

print("Starting CineNet live preview...")
print("Press Q to quit.")

while True:
    success, frame = cap.read()

    if not success:
        print("Could not read webcam frame.")
        break

    start = time.perf_counter()

    # BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize and normalize
    small = cv2.resize(
        rgb,
        (MODEL_SIZE, MODEL_SIZE * 3 // 4),
        interpolation=cv2.INTER_AREA
    )

    input_tensor = small.astype(np.float32) / 255.0
    input_tensor = np.transpose(input_tensor, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, axis=0)

    # Neural inference
    enhanced = session.run(
        ["output"],
        {"input": input_tensor}
    )[0]

    inference_ms = (time.perf_counter() - start) * 1000

    # Convert output to display image
    enhanced = np.clip(enhanced[0], 0, 1)
    enhanced = np.transpose(enhanced, (1, 2, 0))
    enhanced = (enhanced * 255).astype(np.uint8)

    enhanced = cv2.resize(
        enhanced,
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    enhanced_bgr = cv2.cvtColor(
        enhanced,
        cv2.COLOR_RGB2BGR
    )

    # Preserve original full-resolution details using
    # the neural network's low-resolution correction.

    original_rgb = rgb.astype(np.float32)
    enhanced_small = enhanced.astype(np.float32)

    # Calculate the neural correction at model resolution
    correction_small = enhanced_small - small.astype(np.float32)

    # Upscale only the correction, not the enhanced image
    correction_full = cv2.resize(
        correction_small,
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    # Apply the correction to the original full-resolution frame
    enhanced_rgb_full = np.clip(
        original_rgb + correction_full,
        0,
        255
    ).astype(np.uint8)

    enhanced_bgr = cv2.cvtColor(
        enhanced_rgb_full,
        cv2.COLOR_RGB2BGR
    )

    # FPS measurement
    current_time = time.perf_counter()
    fps = 1.0 / max(current_time - previous_time, 1e-9)
    previous_time = current_time

    fps_values.append(fps)
    if len(fps_values) > 30:
        fps_values.pop(0)

    average_fps = sum(fps_values) / len(fps_values)

    # Labels
    cv2.putText(
        frame, "ORIGINAL", (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (255, 255, 255), 2
    )

    cv2.putText(
        enhanced_bgr, "CINENET", (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        (0, 255, 0), 2
    )

    cv2.putText(
        enhanced_bgr,
        f"FPS: {average_fps:.1f} | Inference: {inference_ms:.1f} ms",
        (15, 460),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    # Side-by-side display
    comparison = np.hstack((frame, enhanced_bgr))

    cv2.imshow("CineNet Live Camera | Original vs Enhanced", comparison)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("CineNet webcam session ended.")
