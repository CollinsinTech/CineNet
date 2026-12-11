import cv2
import time
import numpy as np
import onnxruntime as ort

MODEL_PATH = "checkpoints/cinenet_v1.onnx"
MODEL_WIDTH = 256
MODEL_HEIGHT = 192
CAMERA_INDEX = 0

DETAIL_STRENGTH = 1.0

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

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

fps_values = []
previous_time = time.perf_counter()

print("Starting detail-preserving CineNet preview...")
print("Press Q to quit.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        frame_start = time.perf_counter()

        # Preserve original full-resolution RGB frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize while preserving the webcam's 4:3 aspect ratio
        small = cv2.resize(
            rgb,
            (MODEL_WIDTH, MODEL_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        input_tensor = small.astype(np.float32) / 255.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)

        # Neural inference: output remains at 256x192
        neural_output = session.run(
            ["output"],
            {"input": input_tensor}
        )[0][0]

        # Convert neural output to HWC format
        neural_output = np.transpose(neural_output, (1, 2, 0))
        neural_output = np.clip(neural_output, 0.0, 1.0) * 255.0

        # Calculate correction at neural resolution
        correction_small = (
            neural_output - small.astype(np.float32)
        )

        # Upscale correction, NOT the enhanced image
        correction_full = cv2.resize(
            correction_small,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )

        # Apply correction to original full-resolution pixels
        enhanced_rgb = np.clip(
            rgb.astype(np.float32) +
            DETAIL_STRENGTH * correction_full,
            0,
            255
        ).astype(np.uint8)

        enhanced_bgr = cv2.cvtColor(
            enhanced_rgb,
            cv2.COLOR_RGB2BGR
        )

        processing_ms = (time.perf_counter() - frame_start) * 1000

        current_time = time.perf_counter()
        fps = 1.0 / max(current_time - previous_time, 1e-9)
        previous_time = current_time

        fps_values.append(fps)
        if len(fps_values) > 30:
            fps_values.pop(0)

        average_fps = sum(fps_values) / len(fps_values)

        cv2.putText(
            frame, "ORIGINAL", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (255, 255, 255), 2
        )

        cv2.putText(
            enhanced_bgr, "CINENET DETAIL PRESERVED", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 255, 0), 2
        )

        cv2.putText(
            enhanced_bgr,
            f"FPS: {average_fps:.1f} | Processing: {processing_ms:.1f} ms",
            (15, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        comparison = np.hstack((frame, enhanced_bgr))

        cv2.imshow(
            "CineNet | Original vs Detail-Preserved",
            comparison
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("CineNet webcam session ended.")
