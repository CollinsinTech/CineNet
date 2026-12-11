
import os
import re
import random
import shutil
from pathlib import Path

SOURCE = Path("datasets/fivek_raw")
OUTPUT = Path("datasets/exposure_v1")

INPUT_DIR = OUTPUT / "input"
TARGET_DIR = OUTPUT / "target"

# Exposure versions we want to use.
EXPOSURES = ["N1.5", "N1", "P1", "P1.5"]

# Start with a maximum of 500 original photographs.
MAX_IMAGES = 500

INPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_DIR.mkdir(parents=True, exist_ok=True)

# Find all original exposure images.
all_images = list(SOURCE.rglob("*_0.*"))

# Randomly select photographs.
random.seed(42)
random.shuffle(all_images)

selected = all_images[:MAX_IMAGES]

pairs_created = 0
missing = 0

for original in selected:

    # Remove the _0 suffix to obtain the image identifier.
    stem = re.sub(r"_0$", "", original.stem)

    for exposure in EXPOSURES:

        # Locate matching exposure version.
        pattern = f"{stem}_{exposure}.*"

        matches = list(original.parent.glob(pattern))

        if not matches:
            missing += 1
            continue

        source_image = matches[0]

        # Unique names for each training pair.
        pair_name = f"{stem}_{exposure}.jpg"

        shutil.copy2(
            source_image,
            INPUT_DIR / pair_name
        )

        shutil.copy2(
            original,
            TARGET_DIR / pair_name
        )

        pairs_created += 1

print("\nCineNet dataset preparation complete!")
print("Original photographs selected:", len(selected))
print("Training pairs created:", pairs_created)
print("Missing exposure versions:", missing)
print("Input folder:", INPUT_DIR)
print("Target folder:", TARGET_DIR)
