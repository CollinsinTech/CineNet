import random
import re
from pathlib import Path

from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset


def scene_id(filename):
    return re.sub(
        r"_(N1\.5|N1|P1\.5|P1)$",
        "",
        Path(filename).stem
    )


class ExposureDataset(Dataset):

    def __init__(self, input_dir, target_dir,
                 scenes, training=True, crop_size=256):

        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.training = training
        self.crop_size = crop_size

        scene_set = set(scenes)

        self.files = sorted(
            f.name for f in self.input_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() == ".jpg"
            and scene_id(f.name) in scene_set
            and (self.target_dir / f.name).is_file()
        )

        if not self.files:
            raise RuntimeError("No matching image pairs found.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        name = self.files[index]

        with Image.open(self.input_dir / name) as im:
            source = im.convert("RGB")

        with Image.open(self.target_dir / name) as im:
            target = im.convert("RGB")

        if source.size != target.size:
            raise ValueError(f"Image size mismatch: {name}")

        width, height = source.size
        size = self.crop_size

        if width < size or height < size:
            raise ValueError(f"{name} is smaller than {size}x{size}")

        if self.training:
            left = random.randint(0, width - size)
            top = random.randint(0, height - size)
        else:
            left = (width - size) // 2
            top = (height - size) // 2

        source = TF.crop(source, top, left, size, size)
        target = TF.crop(target, top, left, size, size)

        # Apply identical augmentation to input and reference.
        if self.training:
            if random.random() < 0.5:
                source = TF.hflip(source)
                target = TF.hflip(target)

            if random.random() < 0.5:
                source = TF.vflip(source)
                target = TF.vflip(target)

        return TF.to_tensor(source), TF.to_tensor(target)


def get_scene_split(input_dir, validation_fraction=0.2):

    input_dir = Path(input_dir)

    files = [
        f for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() == ".jpg"
    ]

    scenes = sorted(set(scene_id(f.name) for f in files))

    random.Random(42).shuffle(scenes)

    split = int(len(scenes) * (1 - validation_fraction))

    return scenes[:split], scenes[split:]
