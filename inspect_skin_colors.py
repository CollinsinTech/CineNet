import cv2
import numpy as np

cap = cv2.VideoCapture(r"C:\Users\USER\Downloads\dance.mp4")
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read frame")

ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

# Approximate face sample centres in the original 576x1024 frame.
samples = {
    "Blue dancer face": (68, 160),
    "Red dancer face": (190, 188),
}

for name, (x, y) in samples.items():
    y0, y1 = max(0, y-8), min(frame.shape[0], y+8)
    x0, x1 = max(0, x-8), min(frame.shape[1], x+8)

    print("\n" + name)
    print("YCrCb median:", np.median(ycc[y0:y1, x0:x1], axis=(0, 1)))
    print("HSV median:", np.median(hsv[y0:y1, x0:x1], axis=(0, 1)))

