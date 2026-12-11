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
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

face_detector = cv2.FaceDetectorYN.create(
    FACE_MODEL, "", (w, h), 0.55, 0.3, 5000
)
_, faces = face_detector.detect(frame)
if faces is None:
    raise SystemExit("No faces detected.")

options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL),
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
    raise SystemExit("No individual person masks.")

person_masks = []
for item in result.segmentation_masks:
    mask = cv2.resize(
        item.numpy_view(), (w, h), interpolation=cv2.INTER_LINEAR
    )
    person_masks.append(np.clip(mask, 0, 1))

# Match each detected face to the person mask covering its face centre.
references = []
assigned = set()

for face in faces:
    x, y, fw, fh = map(int, face[:4])
    cx, cy = x + fw // 2, y + fh // 2

    scores = [
        float(mask[max(0, cy-3):min(h, cy+4),
                   max(0, cx-3):min(w, cx+4)].mean())
        for mask in person_masks
    ]

    order = np.argsort(scores)[::-1]
    person_index = next(
        (int(i) for i in order if int(i) not in assigned and scores[i] > 0.15),
        None
    )
    if person_index is None:
        print("Face could not be matched to a unique person mask.")
        continue

    assigned.add(person_index)

    # Sample the central face region.
    x1, x2 = max(0, x + int(fw*.20)), min(w, x + int(fw*.80))
    y1, y2 = max(0, y + int(fh*.25)), min(h, y + int(fh*.75))
    patch = ycc[y1:y2, x1:x2].reshape(-1, 3).astype(np.float32)

    valid = (patch[:, 0] >= 25) & (patch[:, 0] <= 225)
    if np.count_nonzero(valid) < 20:
        continue

    reference = np.median(patch[valid, 1:3], axis=0)
    references.append((person_index, reference))
    print(
        f"Face assigned to person mask {person_index+1}: "
        f"Cr={reference[0]:.1f}, Cb={reference[1]:.1f}"
    )

if not references:
    raise SystemExit("No face references matched.")

# Obtain the combined RVM foreground matte.
from cinenet_studio.engine.video_processor import VideoProcessor

processor = VideoProcessor()
processor.reset_rvm_state()
rvm = processor.estimate_matte(rgb).astype(np.float32)
if rvm.max() > 1:
    rvm /= 255.0
rvm = np.clip(rvm, 0, 1)

chroma = ycc[:, :, 1:3].astype(np.float32)
final_mask = np.zeros((h, w), dtype=np.float32)

for person_index, reference in references:
    person = person_masks[person_index]

    distance = np.sqrt(
        ((chroma[:, :, 0] - reference[0]) / 18.0)**2
        + ((chroma[:, :, 1] - reference[1]) / 18.0)**2
    )

    # Conservative face-referenced skin confidence.
    # Face-calibrated chroma and luminance confidence.
    chroma_score = np.clip((1.35 - distance) / 0.45, 0, 1)

    face_y = float(ycc[
        max(0, y + int(fh*.25)):min(h, y + int(fh*.75)),
        max(0, x + int(fw*.20)):min(w, x + int(fw*.80)),
        0
    ].mean())

    pixel_y = ycc[:, :, 0].astype(np.float32)
    minimum_y = max(18.0, face_y * 0.48)
    luminance_score = np.clip(
        (pixel_y - minimum_y) / 18.0, 0, 1
    )

    score = chroma_score * luminance_score

    individual_skin = score * person * rvm
    final_mask = np.maximum(final_mask, individual_skin)

# Light feathering, strictly constrained to the subject cutout.
allowed_mask = np.maximum.reduce(person_masks) * rvm

feathered = cv2.GaussianBlur(
    final_mask, (0, 0), 1.0
)

final_mask = np.minimum(feathered, allowed_mask)
final_mask = np.clip(final_mask, 0.0, 1.0)


green = np.zeros_like(frame)
green[:, :, 1] = 255
alpha = (final_mask * 0.75)[:, :, None]

overlay = (
    frame.astype(np.float32) * (1-alpha)
    + green.astype(np.float32) * alpha
).clip(0, 255).astype(np.uint8)

cv2.imwrite(
    "skin_individual_prediction.jpg",
    np.hstack([frame, overlay])
)

print("Faces matched:", len(references))
print("Individual masks:", len(person_masks))
print("Skin coverage:", round(float(final_mask.mean()*100), 2), "%")
print("Saved:", r"C:\Users\USER\Documents\CineNet\skin_individual_prediction.jpg")
