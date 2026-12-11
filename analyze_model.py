import torch
from models.cinenet import CineNet

model = CineNet(channels=32, blocks=4)
checkpoint = torch.load(
    "checkpoints/cinenet_exposure_v1_best.pth",
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

parameters = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("CineNet Model Analysis")
print("-" * 40)
print(f"Total parameters: {parameters:,}")
print(f"Trainable parameters: {trainable:,}")
print(f"FP32 weight size: {parameters * 4 / 1024:.2f} KB")

for size in [128, 192, 256, 320]:
    x = torch.rand(1, 3, size, size)
    with torch.inference_mode():
        y = model(x)
    print(f"Resolution {size}x{size}: {tuple(y.shape)}")

print("-" * 40)
