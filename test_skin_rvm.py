import cv2
import numpy as np
from pathlib import Path
from cinenet_studio.engine.video_processor import VideoProcessor
from cinenet_studio.engine.skin_intelligence import SkinIntelligence

cap = cv2.VideoCapture(r"C:\Users\USER\Downloads\dance.mp4")
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Could not read video frame.")

processor = VideoProcessor()
processor.reset_rvm_state()

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
subject_mask = processor.estimate_matte(rgb)
skin_mask = SkinIntelligence().detect(frame, subject_mask)

overlay = frame.copy()
highlight = np.zeros_like(frame)
highlight[:, :, 1] = 255

alpha = (skin_mask * 0.7)[:, :, None]
overlay = (
    frame.astype(np.float32) * (1 - alpha)
    + highlight.astype(np.float32) * alpha
).clip(0, 255).astype(np.uint8)

comparison = np.hstack([
    cv2.resize(frame, (360, 640)),
    cv2.resize(overlay, (360, 640))
])

cv2.imwrite("skin_detection_rvm_test.jpg", comparison)

print("Saved:", Path("skin_detection_rvm_test.jpg").resolve())
print("Skin coverage:", round(float(skin_mask.mean() * 100), 2), "%")
