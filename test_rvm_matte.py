import cv2
import numpy as np
from cinenet_studio.engine.video_processor import VideoProcessor

cap = cv2.VideoCapture(r"C:\Users\USER\Downloads\dance.mp4")
cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
ok, frame = cap.read()
cap.release()

if not ok:
    raise SystemExit("Video frame unavailable")

processor = VideoProcessor()
processor.reset_rvm_state()

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
matte = processor.estimate_matte(rgb)

visual = (np.clip(matte, 0, 1) * 255).astype(np.uint8)
cv2.imwrite("rvm_subject_matte_test.jpg", visual)

print("Saved:", r"C:\Users\USER\Documents\CineNet\rvm_subject_matte_test.jpg")
