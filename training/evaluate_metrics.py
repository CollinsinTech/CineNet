import csv
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from models.cinenet import CineNet
from training.dataset import ExposureDataset, get_scene_split
from training.train import ssim_loss


INPUT = "datasets/exposure_v1/input"
TARGET = "datasets/exposure_v1/target"
CHECKPOINT = "checkpoints/cinenet_exposure_v1_best.pth"

OUTPUT = Path("outputs/evaluation")
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")


def psnr(prediction, target):
    mse = F.mse_loss(prediction, target).item()
    return -10 * torch.log10(
        torch.tensor(max(mse, 1e-10))
    ).item()


def get_exposure(filename):
    name = Path(filename).stem

    for exposure in ("N1.5", "N1", "P1.5", "P1"):
        if name.endswith("_" + exposure):
            return exposure

    return "Unknown"


def main():

    _, validation_scenes = get_scene_split(INPUT)

    dataset = ExposureDataset(
        INPUT, TARGET, validation_scenes,
        training=False, crop_size=256
    )

    model = CineNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results = defaultdict(list)

    print("Evaluating CineNet...")
    print("Validation images:", len(dataset))

    with torch.no_grad():

        for index, (source, target) in enumerate(dataset):

            source = source.unsqueeze(0).to(DEVICE)
            target = target.unsqueeze(0).to(DEVICE)

            prediction = model(source)

            input_psnr = psnr(source, target)
            output_psnr = psnr(prediction, target)

            input_ssim = 1 - ssim_loss(source, target).item()
            output_ssim = 1 - ssim_loss(prediction, target).item()

            exposure = get_exposure(dataset.files[index])

            results[exposure].append({
                "filename": dataset.files[index],
                "input_psnr": input_psnr,
                "output_psnr": output_psnr,
                "input_ssim": input_ssim,
                "output_ssim": output_ssim
            })

            if (index + 1) % 40 == 0:
                print(f"Processed {index + 1}/{len(dataset)}")

    csv_path = OUTPUT / "exposure_metrics.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "exposure",
            "images",
            "input_psnr",
            "output_psnr",
            "psnr_improvement",
            "input_ssim",
            "output_ssim",
            "ssim_improvement"
        ])

        print("\nEXPOSURE PERFORMANCE")
        print("-" * 75)

        for exposure in ("N1.5", "N1", "P1", "P1.5"):

            samples = results[exposure]

            if not samples:
                continue

            count = len(samples)

            avg = lambda key: sum(
                item[key] for item in samples
            ) / count

            ip = avg("input_psnr")
            op = avg("output_psnr")
            ins = avg("input_ssim")
            outs = avg("output_ssim")

            writer.writerow([
                exposure, count,
                ip, op, op - ip,
                ins, outs, outs - ins
            ])

            print(f"\nExposure: {exposure}")
            print(f"Images: {count}")
            print(f"Input PSNR: {ip:.3f} dB")
            print(f"Output PSNR: {op:.3f} dB")
            print(f"PSNR improvement: {op-ip:+.3f} dB")
            print(f"Input SSIM: {ins:.4f}")
            print(f"Output SSIM: {outs:.4f}")
            print(f"SSIM improvement: {outs-ins:+.4f}")

    print("\nEvaluation complete.")
    print("Results saved:", csv_path)


if __name__ == "__main__":
    main()
