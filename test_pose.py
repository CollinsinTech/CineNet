import cv2
import mediapipe as mp
from pathlib import Path

model = r"models/pose/pose_landmarker_lite.task"

cap = cv2.VideoCapture(r"C:\Users\USER\Downloads\dance.mp4")
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read video frame.")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=model),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_poses=4,
    min_pose_detection_confidence=0.35,
    min_pose_presence_confidence=0.35
)

with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )
    result = detector.detect(image)

output = frame.copy()
selected = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

for person_index, landmarks in enumerate(result.pose_landmarks):
    print(f"\nPerson {person_index + 1}:")
    for index in selected:
        point = landmarks[index]
        x = int(point.x * frame.shape[1])
        y = int(point.y * frame.shape[0])
        if point.visibility > 0.3:
            cv2.circle(output, (x, y), 5, (0, 255, 0), -1)
            print(index, "visibility:", round(point.visibility, 2))

cv2.imwrite("pose_detection_test.jpg", output)

print("\nPeople detected:", len(result.pose_landmarks))
print("Diagnostic:", Path("pose_detection_test.jpg").resolve())
