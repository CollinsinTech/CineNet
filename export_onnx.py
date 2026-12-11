import torch
import onnx
from models.cinenet import CineNet

CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"
OUTPUT = "checkpoints/cinenet_v1.onnx"

print("Loading CineNet checkpoint...")

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model = CineNet(channels=32, blocks=4)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

dummy_input = torch.rand(1, 3, 256, 256)

print("Exporting to ONNX...")

torch.onnx.export(
    model,
    dummy_input,
    OUTPUT,
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes={
        "input": {0: "batch", 2: "height", 3: "width"},
        "output": {0: "batch", 2: "height", 3: "width"}
    },
    dynamo=False
)

print("Checking exported model...")

onnx_model = onnx.load(OUTPUT)
onnx.checker.check_model(onnx_model)

print("Export successful!")
print("Checkpoint epoch:", checkpoint["epoch"])
print("ONNX file:", OUTPUT)
print("ONNX graph validated.")
