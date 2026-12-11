import cv2
import numpy as np
import time

cv2.setNumThreads(4)

frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
blur = cv2.GaussianBlur(frame, (51, 51), 0)

times = []

for _ in range(30):
    start = time.perf_counter()

    result = cv2.addWeighted(frame, 0.5, blur, 0.5, 0)

    times.append((time.perf_counter() - start) * 1000)

print(f"OpenCV blending average: {np.mean(times):.2f} ms")
print(f"OpenCV blending maximum: {np.max(times):.2f} ms")
