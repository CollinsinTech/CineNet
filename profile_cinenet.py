import torch
from torch.profiler import profile, ProfilerActivity
from models.cinenet import CineNet

torch.set_num_threads(4)

model = CineNet(channels=32, blocks=4)
checkpoint = torch.load(
    "checkpoints/cinenet_exposure_v1_best.pth",
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

for size in [128, 256]:
    print(f"\nPROFILE: {size}x{size}")
    print("=" * 75)

    x = torch.rand(1, 3, size, size)

    # Warm-up
    with torch.inference_mode():
        for _ in range(10):
            model(x)

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True
    ) as prof:
        with torch.inference_mode():
            for _ in range(20):
                model(x)

    print(
        prof.key_averages().table(
            sort_by="self_cpu_time_total",
            row_limit=15
        )
    )
