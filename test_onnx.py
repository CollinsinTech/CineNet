import torch
import onnxruntime as ort
import numpy as np
from models.cinenet import CineNet

CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"
ONNX_MODEL = "checkpoints/cinenet_v1.onnx"

torch.set_num_threads(4)

# Load PyTorch model
checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model = CineNet(channels=32, blocks=4)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Load ONNX Runtime
session = ort.InferenceSession(
    ONNX_MODEL,
    providers=["CPUExecutionProvider"]
)

print("ONNX providers:", session.get_providers())

for size in [128, 256]:
    print(f"\nTesting {size}x{size}")

    np.random.seed(42)
    input_np = np.random.rand(
        1, 3, size, size
    ).astype(np.float32)

    input_tensor = torch.from_numpy(input_np)

    # PyTorch inference
    with torch.inference_mode():
        pytorch_output = model(input_tensor).numpy()

    # ONNX inference
    onnx_output = session.run(
        ["output"],
        {"input": input_np}
    )[0]

    difference = np.abs(pytorch_output - onnx_output)

    print(f"PyTorch shape: {pytorch_output.shape}")
    print(f"ONNX shape: {onnx_output.shape}")
    print(f"Maximum difference: {difference.max():.10f}")
    print(f"Mean difference: {difference.mean():.10f}")

    print(
        "Result:",
        "PASS" if difference.max() < 1e-4 else "CHECK REQUIRED"
    )

print("\nVerification complete.")
