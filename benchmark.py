import time
import torch
import numpy as np
from models.cinenet import CineNet

CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"
HEIGHT = 256
WIDTH = 256
WARMUP_RUNS = 20
BENCHMARK_RUNS = 100

print("CineNet Inference Benchmark")
print("-" * 45)

# Use CPU for this first benchmark
device = torch.device("cpu")
torch.set_num_threads(4)

# Load model
start = time.perf_counter()

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)

model = CineNet(channels=32, blocks=4)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

load_time = time.perf_counter() - start

print(f"Checkpoint epoch: {checkpoint['epoch']}")
print(f"Model loading time: {load_time:.4f} seconds")
print(f"Input resolution: {WIDTH}x{HEIGHT}")
print(f"Device: {device}")

# Create a batch of one RGB image
input_tensor = torch.rand(1, 3, HEIGHT, WIDTH, device=device)

# Warm-up
print(f"\nWarming up ({WARMUP_RUNS} runs)...")

with torch.inference_mode():
    for _ in range(WARMUP_RUNS):
        model(input_tensor)

# Benchmark
print(f"Running benchmark ({BENCHMARK_RUNS} runs)...")

times = []

with torch.inference_mode():
    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        output = model(input_tensor)
        elapsed = time.perf_counter() - start
        times.append(elapsed * 1000)

times = np.array(times)

average_ms = np.mean(times)
median_ms = np.median(times)
min_ms = np.min(times)
max_ms = np.max(times)
fps = 1000 / average_ms

print("\nRESULTS")
print("-" * 45)
print(f"Average inference: {average_ms:.3f} ms")
print(f"Median inference:  {median_ms:.3f} ms")
print(f"Fastest inference: {min_ms:.3f} ms")
print(f"Slowest inference: {max_ms:.3f} ms")
print(f"Estimated FPS:     {fps:.2f}")
print(f"30 FPS target:     {'PASS' if average_ms <= 33.33 else 'NOT MET'}")
print(f"Output shape:      {tuple(output.shape)}")
print("-" * 45)
