import cv2
import numpy as np

cap = cv2.VideoCapture(r"C:\Users\USER\Downloads\dance.mp4")
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read frame")

h, w = frame.shape[:2]
model = r"models/face/face_detection_yunet.onnx"

detector = cv2.FaceDetectorYN.create(
    model, "", (w, h), 0.55, 0.3, 5000
)

_, faces = detector.detect(frame)

if faces is None or len(faces) == 0:
    raise SystemExit("No faces detected")

ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
output = frame.copy()

for index, face in enumerate(faces):
    x, y, fw, fh = map(int, face[:4])

    # Central facial region, excluding most hair and outer boundaries.
    x1 = max(0, x + int(fw * 0.20))
    x2 = min(w, x + int(fw * 0.80))
    y1 = max(0, y + int(fh * 0.25))
    y2 = min(h, y + int(fh * 0.75))

    patch = ycc[y1:y2, x1:x2]
    median = np.median(patch.reshape(-1, 3), axis=0)

    print(f"Face {index + 1}:")
    print("  Bounding box:", (x, y, fw, fh))
    print("  YCrCb median:", median)
    cv2.rectangle(output, (x, y), (x+fw, y+fh), (0, 255, 0), 2)

cv2.imwrite("yunet_face_regions.jpg", output)
print("Saved:", r"C:\Users\USER\Documents\CineNet\yunet_face_regions.jpg")
