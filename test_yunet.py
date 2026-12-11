import cv2
from pathlib import Path

video = r"C:\Users\USER\Downloads\dance.mp4"
model = r"C:\Users\USER\Documents\CineNet\models\face\face_detection_yunet.onnx"

cap = cv2.VideoCapture(video)
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read video frame.")

h, w = frame.shape[:2]

detector = cv2.FaceDetectorYN.create(
    model, "", (w, h),
    0.55, 0.3, 5000
)

_, faces = detector.detect(frame)

if faces is not None:
    for face in faces:
        x, y, fw, fh = map(int, face[:4])
        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 255, 0), 2)

        for i in range(4, 14, 2):
            cv2.circle(
                frame,
                (int(face[i]), int(face[i+1])),
                3, (255, 0, 0), -1
            )

cv2.imwrite("yunet_face_test.jpg", frame)

print("Faces detected:", 0 if faces is None else len(faces))
print("Diagnostic:", Path("yunet_face_test.jpg").resolve())
