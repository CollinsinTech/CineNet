from pathlib import Path
import numpy as np
from PIL import Image

from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    CalibrationMethod
)

INPUT_MODEL = "checkpoints/cinenet_v1.onnx"
OUTPUT_MODEL = "checkpoints/cinenet_v1_int8.onnx"
DATASET = Path("datasets/exposure_v1/input")

IMAGE_SIZE = 256
SAMPLES_PER_EXPOSURE = 25

class CineNetCalibrationReader(CalibrationDataReader):

    def __init__(self):
        self.samples = []

        exposure_types = ["N1.5", "N1", "P1", "P1.5"]

        for exposure in exposure_types:
            files = sorted(DATASET.glob(f"*_{exposure}.jpg"))

            if len(files) < SAMPLES_PER_EXPOSURE:
                raise RuntimeError(
                    f"Not enough images for {exposure}: {len(files)}"
                )

            selected = files[:SAMPLES_PER_EXPOSURE]

            for file in selected:
                with Image.open(file) as image:
                    image = image.convert("RGB")
                    image = image.resize(
                        (IMAGE_SIZE, IMAGE_SIZE),
                        Image.Resampling.BILINEAR
                    )

                    array = np.asarray(
                        image,
                        dtype=np.float32
                    ) / 255.0

                    array = np.transpose(array, (2, 0, 1))
                    array = np.expand_dims(array, axis=0)

                    self.samples.append(array)

        self.index = 0

        print("Calibration images:", len(self.samples))
        print("Images per exposure:", SAMPLES_PER_EXPOSURE)

    def get_next(self):
        if self.index >= len(self.samples):
            return None

        sample = self.samples[self.index]
        self.index += 1

        return {"input": sample}

    def rewind(self):
        self.index = 0


print("Starting CineNet INT8 quantization...")

reader = CineNetCalibrationReader()

quantize_static(
    model_input=INPUT_MODEL,
    model_output=OUTPUT_MODEL,
    calibration_data_reader=reader,
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    calibrate_method=CalibrationMethod.MinMax,
    per_channel=True,
    op_types_to_quantize=["Conv"],
)

print("\nQuantization complete!")
print("FP32 model:", INPUT_MODEL)
print("INT8 model:", OUTPUT_MODEL)

size_fp32 = Path(INPUT_MODEL).stat().st_size / 1024
size_int8 = Path(OUTPUT_MODEL).stat().st_size / 1024

print(f"FP32 size: {size_fp32:.2f} KB")
print(f"INT8 size: {size_int8:.2f} KB")
print(f"Size reduction: {(1-size_int8/size_fp32)*100:.2f}%")
