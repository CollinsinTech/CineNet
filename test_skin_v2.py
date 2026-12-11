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
    raise SystemExit("Could not read test video.")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

processor = VideoProcessor()
processor.reset_rvm_state()
rvm_mask = processor.estimate_matte(rgb)

skin_detector = SkinIntelligence(strength=1.0, feather=1.0)

try:
    skin_mask = skin_detector.detect(frame, rvm_mask)
finally:
    skin_detector.close()

green = np.zeros_like(frame)
green[:, :, 1] = 255

alpha = (skin_mask * 0.75)[:, :, None]
overlay = (
    frame.astype(np.float32) * (1-alpha)
    + green.astype(np.float32) * alpha
).clip(0, 255).astype(np.uint8)

output = Path("skin_intelligence_v2_test.jpg")
cv2.imwrite(str(output), np.hstack([frame, overlay]))

print("Production detector test: PASSED")
print("Skin coverage:", round(float(skin_mask.mean()*100), 2), "%")
print("Face references:", len(skin_detector.last_references))
print("Diagnostic:", output.resolve())
