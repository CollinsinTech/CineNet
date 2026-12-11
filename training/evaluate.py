from pathlib import Path
import torch
from PIL import Image, ImageDraw
from models.cinenet import CineNet
from training.dataset import ExposureDataset, get_scene_split

INPUT = "datasets/exposure_v1/input"
TARGET = "datasets/exposure_v1/target"
CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"

OUTPUT = Path("outputs/evaluation")
OUTPUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")

_, validation_scenes = get_scene_split(INPUT)

dataset = ExposureDataset(
    INPUT, TARGET, validation_scenes,
    training=False, crop_size=256
)

model = CineNet().to(device)

checkpoint = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

def to_image(tensor):
    array = (
        tensor.detach().cpu().clamp(0, 1) * 255
    ).byte().permute(1, 2, 0).numpy()

    return Image.fromarray(array)

samples = min(8, len(dataset))
row_height = 290
canvas = Image.new("RGB", (768, samples * row_height), "white")
draw = ImageDraw.Draw(canvas)

with torch.no_grad():

    for i in range(samples):

        source, target = dataset[i]

        prediction = model(source.unsqueeze(0).to(device))[0]

        images = [
            to_image(source),
            to_image(prediction),
            to_image(target)
        ]

        labels = ["INPUT", "CINENET OUTPUT", "REFERENCE"]

        for column, (image, label) in enumerate(zip(images, labels)):

            x = column * 256
            y = i * row_height

            canvas.paste(image, (x, y + 25))
            draw.text((x + 5, y + 5), label, fill="black")

        draw.text(
            (5, i * row_height + 283),
            dataset.files[i],
            fill="black"
        )

canvas.save(OUTPUT / "cinenet_comparison.jpg", quality=95)

print("Evaluation complete.")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation loss:", checkpoint["val_loss"])
print("Comparison saved:", OUTPUT / "cinenet_comparison.jpg")
