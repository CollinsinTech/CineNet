import time
import torch
import numpy as np
from models.cinenet import CineNet

CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"
RESOLUTIONS = [128, 192, 256, 320]
WARMUP = 10
RUNS = 50

torch.set_num_threads(4)

device = torch.device("cpu")
checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)

model = CineNet(channels=32, blocks=4)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nCineNet Resolution Benchmark")
print("=" * 55)
print(f"{'Resolution':<15}{'Average (ms)':<18}{'FPS':<12}")
print("-" * 55)

for size in RESOLUTIONS:
    x = torch.rand(1, 3, size, size)

    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)

    timings = []

    with torch.inference_mode():
        for _ in range(RUNS):
            start = time.perf_counter()
            model(x)
            timings.append((time.perf_counter() - start) * 1000)

    avg = np.mean(timings)
    fps = 1000 / avg

    print(f"{size}x{size:<10}{avg:<18.3f}{fps:<12.2f}")

print("=" * 55)
