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
    min_pose_detection_confidence=0.35,
    output_segmentation_masks=True
)

with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    )

if not result.segmentation_masks:
    raise SystemExit("No individual segmentation masks returned.")

colors = [(0, 255, 0), (255, 0, 255), (0, 255, 255), (255, 100, 0)]
overlay = frame.copy()

for i, segmentation in enumerate(result.segmentation_masks):
    mask = segmentation.numpy_view()
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.clip(mask, 0, 1)

    color = np.array(colors[i % len(colors)], dtype=np.float32)
    alpha = (mask * 0.55)[:, :, None]

    overlay = (
        overlay.astype(np.float32) * (1 - alpha)
        + color.reshape(1, 1, 3) * alpha
    ).clip(0, 255).astype(np.uint8)

    print(
        f"Person {i+1}: mask shape={mask.shape}, "
        f"coverage={mask.mean()*100:.2f}%"
    )

cv2.imwrite("individual_person_masks.jpg", np.hstack([frame, overlay]))

print("People:", len(result.pose_landmarks))
print("Masks:", len(result.segmentation_masks))
print("Saved:", r"C:\Users\USER\Documents\CineNet\individual_person_masks.jpg")
