import cv2
import numpy as np
import mediapipe as mp

cap = cv2.VideoCapture(r"C:\Users\USER\Downloads\dance.mp4")
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read video.")

h, w = frame.shape[:2]
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=r"models/pose/pose_landmarker_lite.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_poses=4,
    min_pose_detection_confidence=0.35
)

with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )

mask = np.zeros((h, w), dtype=np.uint8)

for person in result.pose_landmarks:
    points = {}
    for i, lm in enumerate(person):
        if lm.visibility > 0.35:
            points[i] = (int(lm.x*w), int(lm.y*h))

    # Arm corridors: shoulder -> elbow -> wrist.
    for a, b, c in [(11, 13, 15), (12, 14, 16)]:
        if all(i in points for i in (a, b, c)):
            shoulder, elbow, wrist = points[a], points[b], points[c]

            scale = max(5, int(np.linalg.norm(
                np.array(points[11]) - np.array(points[23])
            ) * 0.045))

            cv2.line(mask, shoulder, elbow, 255, scale * 2)
            cv2.line(mask, elbow, wrist, 255, scale * 2)
            cv2.circle(mask, wrist, scale * 2, 255, -1)

    # Face region.
    if 0 in points:
        x, y = points[0]
        cv2.ellipse(mask, (x, y), (int(w*.035), int(h*.035)),
                    0, 0, 360, 255, -1)

    # Hand landmark regions.
    for i in (15, 16):
        if i in points:
            cv2.circle(mask, points[i], max(10, int(w*.025)), 255, -1)

overlay = frame.copy()
overlay[mask > 0] = (
    0.4 * overlay[mask > 0] + 0.6 * np.array([0, 255, 0])
).astype(np.uint8)

cv2.imwrite("pose_skin_regions.jpg", np.hstack([frame, overlay]))
print("Saved:", r"C:\Users\USER\Documents\CineNet\pose_skin_regions.jpg")
