import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.cinenet import CineNet
from training.dataset import ExposureDataset, get_scene_split


DATA_INPUT = "datasets/exposure_v1/input"
DATA_TARGET = "datasets/exposure_v1/target"
CHECKPOINT_DIR = Path("checkpoints")

ADDITIONAL_EPOCHS = 5
BATCH_SIZE = 4
LEARNING_RATE = 0.001
PATIENCE = 8
CROP_SIZE = 256

BEST_PATH = CHECKPOINT_DIR / "cinenet_exposure_v1_best.pth"
LATEST_PATH = CHECKPOINT_DIR / "cinenet_exposure_v1_2_latest.pth"
HISTORY_PATH = CHECKPOINT_DIR / "training_history_v1_2.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ssim_loss(prediction, target):
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu_x = F.avg_pool2d(prediction, 7, stride=1)
    mu_y = F.avg_pool2d(target, 7, stride=1)

    sigma_x = F.avg_pool2d(prediction ** 2, 7, stride=1) - mu_x ** 2
    sigma_y = F.avg_pool2d(target ** 2, 7, stride=1) - mu_y ** 2
    sigma_xy = F.avg_pool2d(prediction * target, 7, stride=1) - mu_x * mu_y

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)

    return 1 - (numerator / (denominator + 1e-8)).mean()


def calculate_metrics(prediction, target):
    mse = F.mse_loss(prediction, target).item()
    psnr = -10 * torch.log10(torch.tensor(max(mse, 1e-10))).item()
    ssim = 1 - ssim_loss(prediction, target).item()
    return psnr, ssim


def main():
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    train_scenes, val_scenes = get_scene_split(DATA_INPUT)

    train_dataset = ExposureDataset(
        DATA_INPUT, DATA_TARGET, train_scenes,
        training=True, crop_size=CROP_SIZE
    )

    val_dataset = ExposureDataset(
        DATA_INPUT, DATA_TARGET, val_scenes,
        training=False, crop_size=CROP_SIZE
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )

    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    model = CineNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    start_epoch = 0

    # Resume from the latest checkpoint if available.
    # Otherwise resume from the best v1 checkpoint.
    resume_path = LATEST_PATH if LATEST_PATH.exists() else BEST_PATH

    if not resume_path.exists():
        raise FileNotFoundError("No checkpoint found to resume from.")

    checkpoint = torch.load(resume_path, map_location=DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"]
    best_val_loss = checkpoint.get("best_val_loss", checkpoint["val_loss"])

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    print("CineNet v1.2 Training")
    print("Device:", DEVICE)
    print("Resumed from:", resume_path)
    print("Starting after epoch:", start_epoch)
    print("Additional epochs:", ADDITIONAL_EPOCHS)
    print("Training pairs:", len(train_dataset))
    print("Validation pairs:", len(val_dataset))
    print("Best validation loss so far:", best_val_loss)

    epochs_without_improvement = 0

    if not HISTORY_PATH.exists():
        with open(HISTORY_PATH, "w", newline="") as file:
            csv.writer(file).writerow([
                "epoch", "train_loss", "val_loss",
                "val_psnr", "val_ssim", "seconds"
            ])

    final_epoch = start_epoch + ADDITIONAL_EPOCHS

    for epoch in range(start_epoch + 1, final_epoch + 1):
        start = time.time()
        model.train()
        train_total = 0.0

        for inputs, targets in train_loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs)

            loss = (
                0.8 * F.l1_loss(predictions, targets)
                + 0.2 * ssim_loss(predictions, targets)
            )

            loss.backward()
            optimizer.step()
            train_total += loss.item()

        train_loss = train_total / len(train_loader)

        model.eval()
        val_total = 0.0
        psnr_total = 0.0
        ssim_total = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)

                predictions = model(inputs)

                loss = (
                    0.8 * F.l1_loss(predictions, targets)
                    + 0.2 * ssim_loss(predictions, targets)
                )

                psnr, ssim = calculate_metrics(predictions, targets)

                val_total += loss.item()
                psnr_total += psnr
                ssim_total += ssim

        val_loss = val_total / len(val_loader)
        val_psnr = psnr_total / len(val_loader)
        val_ssim = ssim_total / len(val_loader)

        scheduler.step(val_loss)
        elapsed = time.time() - start

        print(
            f"Epoch {epoch} | Train: {train_loss:.5f} | "
            f"Val: {val_loss:.5f} | PSNR: {val_psnr:.2f} dB | "
            f"SSIM: {val_ssim:.4f} | Time: {elapsed:.1f}s"
        )

        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "val_psnr": val_psnr,
                "val_ssim": val_ssim
            }, BEST_PATH)

            print("  New best checkpoint saved.")
        else:
            epochs_without_improvement += 1

        # Save latest weights every epoch, even if validation did not improve.
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "val_psnr": val_psnr,
            "val_ssim": val_ssim
        }, LATEST_PATH)

        with open(HISTORY_PATH, "a", newline="") as file:
            csv.writer(file).writerow([
                epoch, train_loss, val_loss,
                val_psnr, val_ssim, elapsed
            ])

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping: validation did not improve.")
            break

    print("\nCineNet v1.2 training finished.")
    print("Best validation loss:", best_val_loss)
    print("Best checkpoint:", BEST_PATH)
    print("Latest checkpoint:", LATEST_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
