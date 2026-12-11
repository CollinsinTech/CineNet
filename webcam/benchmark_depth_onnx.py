from pathlib import Path
import torch
import onnxruntime as ort
import numpy as np
import time

torch.set_num_threads(4)

onnx_path = "checkpoints/depth_anything_v2_vits.onnx"

print("Loading PyTorch model...")
import sys
sys.path.insert(0, "third_party/Depth-Anything-V2")

from depth_anything_v2.dpt import DepthAnythingV2

model = DepthAnythingV2(
    encoder="vits",
    features=64,
    out_channels=[48, 96, 192, 384]
)

checkpoint = torch.load(
    "third_party/Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth",
    map_location="cpu",
    weights_only=True
)
model.load_state_dict(checkpoint)
model.eval()

print("Loading ONNX Runtime...")
session = ort.InferenceSession(
    onnx_path,
    providers=["CPUExecutionProvider"]
)

# Identical normalized input for both models
np.random.seed(42)
input_np = np.random.randn(1, 3, 252, 252).astype(np.float32)
input_tensor = torch.from_numpy(input_np)

print("Warming up both models...")

with torch.inference_mode():
    for _ in range(3):
        torch_output = model(input_tensor).numpy()

for _ in range(3):
    onnx_output = session.run(
        ["depth"], {"image": input_np}
    )[0]

print("Benchmarking PyTorch...")
torch_times = []

with torch.inference_mode():
    for _ in range(10):
        start = time.perf_counter()
        model(input_tensor)
        torch_times.append(time.perf_counter() - start)

print("Benchmarking ONNX...")
onnx_times = []

for _ in range(10):
    start = time.perf_counter()
    session.run(["depth"], {"image": input_np})
    onnx_times.append(time.perf_counter() - start)

torch_avg = np.mean(torch_times)
onnx_avg = np.mean(onnx_times)

difference = np.abs(torch_output - onnx_output)

print("\n========== RESULTS ==========")
print(f"PyTorch average: {torch_avg*1000:.2f} ms ({1/torch_avg:.2f} FPS)")
print(f"ONNX average:    {onnx_avg*1000:.2f} ms ({1/onnx_avg:.2f} FPS)")
print(f"Speed improvement: {torch_avg/onnx_avg:.2f}x")
print(f"Maximum output difference: {difference.max():.8f}")
print(f"Mean output difference:    {difference.mean():.8f}")
print("=============================")
