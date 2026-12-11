import numpy as np
import time

frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
blur = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
weight = np.random.random((480, 640)).astype(np.float32)

times = []

for _ in range(30):
    start = time.perf_counter()

    result = (
        frame.astype(np.float32) * (1 - weight[:, :, None])
        + blur.astype(np.float32) * weight[:, :, None]
    )

    result = np.clip(result, 0, 255).astype(np.uint8)
    times.append((time.perf_counter() - start) * 1000)

print(f"NumPy blending average: {np.mean(times):.2f} ms")
print(f"NumPy blending maximum: {np.max(times):.2f} ms")
