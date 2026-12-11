import cv2
import numpy as np
import mediapipe as mp

VIDEO = r"C:\Users\USER\Downloads\dance.mp4"
FACE_MODEL = r"models/face/face_detection_yunet.onnx"
POSE_MODEL = r"models/pose/pose_landmarker_lite.task"

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read video.")

h, w = frame.shape[:2]

# 1. Detect individual face reference regions.
face_detector = cv2.FaceDetectorYN.create(
    FACE_MODEL, "", (w, h), 0.55, 0.3, 5000
)
_, faces = face_detector.detect(frame)

if faces is None or len(faces) == 0:
    raise SystemExit("No faces detected.")

ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
references = []

for face in faces:
    x, y, fw, fh = face[:4]
    x1, x2 = max(0, int(x + fw*.20)), min(w, int(x + fw*.80))
    y1, y2 = max(0, int(y + fh*.25)), min(h, int(y + fh*.75))
    patch = ycc[y1:y2, x1:x2].reshape(-1, 3).astype(np.float32)

    valid = (patch[:, 0] >= 25) & (patch[:, 0] <= 225)
    if np.count_nonzero(valid) >= 20:
        references.append(np.median(patch[valid, 1:3], axis=0))

if not references:
    raise SystemExit("No reliable face colour references.")

# 2. Build pose-guided candidate regions.
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_poses=4,
    min_pose_detection_confidence=0.35
)

pose_mask = np.zeros((h, w), dtype=np.uint8)

with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )

for person in result.pose_landmarks:
    points = {
        i: (int(lm.x*w), int(lm.y*h))
        for i, lm in enumerate(person)
        if lm.visibility > 0.45
    }

    # Arm corridors, narrow enough to avoid selecting whole sleeves.
    for a, b, c in [(11, 13, 15), (12, 14, 16)]:
        if all(i in points for i in (a, b, c)):
            shoulder, elbow, wrist = points[a], points[b], points[c]
            torso = np.linalg.norm(
                np.array(points.get(11, shoulder))
                - np.array(points.get(23, shoulder))
            )
            thickness = max(7, int(torso * 0.12))
            cv2.line(pose_mask, shoulder, elbow, 255, thickness)
            cv2.line(pose_mask, elbow, wrist, 255, thickness)

            # Extend slightly beyond the wrist to cover the hand.
            direction = np.array(wrist, dtype=np.float32) - np.array(
                elbow, dtype=np.float32
            )
            length = np.linalg.norm(direction)

            if length > 1:
                direction /= length
                hand_end = tuple(
                    np.round(np.array(wrist) + direction * thickness * 1.5)
                    .astype(int)
                )
                cv2.line(
                    pose_mask, wrist, hand_end, 255, thickness
                )

            cv2.circle(
                pose_mask, wrist, int(thickness * 1.3), 255, -1
            )

    # Use face detector boxes rather than oversized nose-centred ellipses.
    for face in faces:
        x, y, fw, fh = map(int, face[:4])
        cv2.ellipse(
            pose_mask,
            (x + fw//2, y + fh//2),
            (max(3, int(fw*.32)), max(3, int(fh*.38))),
            0, 0, 360, 255, -1
        )

# 3. Adaptive face-colour matching.
chroma = ycc[:, :, 1:3].astype(np.float32)
skin_score = np.zeros((h, w), dtype=np.float32)

for reference in references:
    distance = np.sqrt(
        ((chroma[:, :, 0] - reference[0]) / 22.0)**2
        + ((chroma[:, :, 1] - reference[1]) / 22.0)**2
    )
    score = np.clip((2.2 - distance) / 0.7, 0, 1)
    skin_score = np.maximum(skin_score, score)

# 4. Load RVM subject matte.
from cinenet_studio.engine.video_processor import VideoProcessor

processor = VideoProcessor()
processor.reset_rvm_state()
subject = processor.estimate_matte(rgb).astype(np.float32)

if subject.max() > 1:
    subject /= 255.0

subject = np.clip(subject, 0, 1)

# Combine pose, colour and subject constraints.
pose = pose_mask.astype(np.float32) / 255.0
final_mask = skin_score * subject
final_mask = cv2.GaussianBlur(final_mask, (0, 0), 1.0)

# Green diagnostic overlay.
overlay = frame.copy()
green = np.zeros_like(frame)
green[:, :, 1] = 255

alpha = (final_mask * 0.75)[:, :, None]
overlay = (
    frame.astype(np.float32) * (1-alpha)
    + green.astype(np.float32) * alpha
).clip(0, 255).astype(np.uint8)

cv2.imwrite(
    "skin_pose_adaptive_test.jpg",
    np.hstack([frame, overlay])
)

print("Faces:", len(faces))
print("Pose subjects:", len(result.pose_landmarks))
print("Skin coverage:", round(float(final_mask.mean()*100), 2), "%")
print("Saved:", r"C:\Users\USER\Documents\CineNet\skin_pose_adaptive_test.jpg")
