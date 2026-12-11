import cv2
import numpy as np
import time

cv2.setNumThreads(4)

frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
radii = [3, 7, 13, 25]

print("CineNet Blur Benchmark")
print("Frame: 640x480")

for radius in radii:
    kernel = radius * 2 + 1
    times = []

    for _ in range(30):
        start = time.perf_counter()
        blurred = cv2.GaussianBlur(frame, (kernel, kernel), 0)
        times.append((time.perf_counter() - start) * 1000)

    print(f"Radius {radius:2d}: {np.mean(times):.2f} ms")

