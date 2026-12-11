import time
import torch
import numpy as np
import onnxruntime as ort
from models.cinenet import CineNet

torch.set_num_threads(4)

CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"
ONNX_MODEL = "checkpoints/cinenet_v1.onnx"

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

def load_pytorch(memory_format):
    model = CineNet(channels=32, blocks=4)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(memory_format=memory_format)
    return model

nchw_model = load_pytorch(torch.contiguous_format)
channels_model = load_pytorch(torch.channels_last)

options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession(
    ONNX_MODEL,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

def measure(function, warmup=20, runs=100):
    for _ in range(warmup):
        function()

    timings = []

    for _ in range(runs):
        start = time.perf_counter()
        function()
        timings.append((time.perf_counter() - start) * 1000)

    return np.mean(timings), np.median(timings)

print("\nCineNet Runtime Comparison")
print("=" * 70)

for size in [128, 256]:
    print(f"\nResolution: {size}x{size}")

    np.random.seed(42)
    data = np.random.rand(
        1, 3, size, size
    ).astype(np.float32)

    x_nchw = torch.from_numpy(data)
    x_channels = x_nchw.to(
        memory_format=torch.channels_last
    )

    def pytorch_nchw():
        with torch.inference_mode():
            return nchw_model(x_nchw)

    def pytorch_channels():
        with torch.inference_mode():
            return channels_model(x_channels)

    def onnx_runtime():
        return session.run(
            ["output"],
            {"input": data}
        )[0]

    results = {}

    for name, function in [
        ("PyTorch NCHW", pytorch_nchw),
        ("PyTorch Channels Last", pytorch_channels),
        ("ONNX Runtime CPU", onnx_runtime)
    ]:
        average, median = measure(function)
        results[name] = average

        print(
            f"{name:<24} "
            f"Average: {average:8.3f} ms | "
            f"Median: {median:8.3f} ms | "
            f"FPS: {1000/average:6.2f}"
        )

    print("-" * 70)

    fastest = min(results, key=results.get)
    print("Fastest:", fastest)

print("\nBenchmark complete.")
