import cv2
import numpy as np
import time

cv2.setNumThreads(4)

frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
blur = cv2.GaussianBlur(frame, (51, 51), 0)

alpha = np.random.random((480, 640, 1)).astype(np.float32)
alpha = np.repeat(alpha, 3, axis=2)

a = frame.astype(np.float32)
b = blur.astype(np.float32)

times = []

for _ in range(30):
    start = time.perf_counter()

    inv = cv2.subtract(np.ones_like(alpha), alpha)
    part1 = cv2.multiply(a, inv)
    part2 = cv2.multiply(b, alpha)
    result = cv2.add(part1, part2)

    times.append((time.perf_counter() - start) * 1000)

print(f"OpenCV variable blending: {np.mean(times):.2f} ms")
print(f"Maximum: {np.max(times):.2f} ms")
