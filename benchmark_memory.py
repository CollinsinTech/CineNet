import time
import torch
import numpy as np
from models.cinenet import CineNet

torch.set_num_threads(4)

checkpoint = torch.load(
    "checkpoints/cinenet_exposure_v1_best.pth",
    map_location="cpu",
    weights_only=False
)

# Generate ONE input and reuse it for both formats
torch.manual_seed(42)

def benchmark(memory_format, size):
    model = CineNet(channels=32, blocks=4)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(memory_format=memory_format)

    x = torch.rand(1, 3, size, size)
    x = x.to(memory_format=memory_format)

    with torch.inference_mode():
        for _ in range(20):
            model(x)

    times = []

    with torch.inference_mode():
        for _ in range(100):
            start = time.perf_counter()
            output = model(x)
            times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), output

print("\nCineNet Corrected Memory Format Benchmark")
print("=" * 65)

for size in [128, 256]:
    print(f"\nResolution: {size}x{size}")

    torch.manual_seed(42)
    standard_time, standard_output = benchmark(
        torch.contiguous_format, size
    )

    torch.manual_seed(42)
    channels_time, channels_output = benchmark(
        torch.channels_last, size
    )

    difference = torch.max(
        torch.abs(standard_output - channels_output)
    ).item()

    print(f"Standard NCHW: {standard_time:.3f} ms")
    print(f"Channels Last: {channels_time:.3f} ms")
    print(f"Channels Last FPS: {1000/channels_time:.2f}")
    print(f"Speedup: {standard_time/channels_time:.2f}x")
    print(f"Maximum output difference: {difference:.10f}")

print("\nBenchmark complete.")
