import cv2
import numpy as np
import time

cv2.setNumThreads(4)

frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
blur = cv2.GaussianBlur(frame, (51, 51), 0)

weight1 = np.random.random((480, 640)).astype(np.float32)
weight2 = 1.0 - weight1

times = []

for _ in range(30):
    start = time.perf_counter()

    result = cv2.blendLinear(frame, blur, weight1, weight2)

    times.append((time.perf_counter() - start) * 1000)

print(f"OpenCV blendLinear average: {np.mean(times):.2f} ms")
print(f"Maximum: {np.max(times):.2f} ms")
