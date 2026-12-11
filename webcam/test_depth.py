from pathlib import Path
import sys
import cv2
import torch
import time
import numpy as np

ROOT = Path("third_party/Depth-Anything-V2")
sys.path.insert(0, str(ROOT))

torch.set_num_threads(4)

from depth_anything_v2.dpt import DepthAnythingV2

config = {
    "encoder": "vits",
    "features": 64,
    "out_channels": [48, 96, 192, 384]
}

print("1. Loading model architecture...", flush=True)
model = DepthAnythingV2(**config)

print("2. Loading checkpoint...", flush=True)
checkpoint = torch.load(
    ROOT / "checkpoints/depth_anything_v2_vits.pth",
    map_location="cpu",
    weights_only=True
)
model.load_state_dict(checkpoint)
model.eval()

print("3. Capturing webcam frame...", flush=True)
camera = cv2.VideoCapture(0)
success, frame = camera.read()
camera.release()

if not success:
    raise RuntimeError("Webcam capture failed.")

rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

print("4. Running depth inference at 256 pixels...", flush=True)
start = time.perf_counter()

with torch.inference_mode():
    depth = model.infer_image(rgb, input_size=256)

elapsed = time.perf_counter() - start

print("5. Saving depth map...", flush=True)

depth = cv2.normalize(
    depth, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

colored = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)

output = Path("outputs/portrait")
output.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(output / "depth_map_256.png"), colored)

print(f"\nInference time: {elapsed:.2f} seconds")
print(f"Single-frame equivalent: {1 / elapsed:.2f} FPS")
print("Saved: outputs/portrait/depth_map_256.png")
