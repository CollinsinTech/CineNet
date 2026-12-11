from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class RealESRGANUpscaler:
    """Tiled 4x Real-ESRGAN inference with optional 2x output."""

    def __init__(self, model_path=None, threads=4):
        root = Path(__file__).resolve().parents[2]
        self.model_path = Path(
            model_path or root / "models/upscaler/realesrgan_x4plus.onnx"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(self.model_path)

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.scale = 4

    @staticmethod
    def _tile_starts(length, tile_size, stride):
        if length <= tile_size:
            return [0]

        starts = list(range(0, length - tile_size + 1, stride))
        last = length - tile_size

        if starts[-1] != last:
            starts.append(last)

        return starts

    def upscale(self, frame, scale=4, tile_size=128, overlap=16):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a valid three-channel BGR image.")

        if scale not in (2, 4):
            raise ValueError("Scale must be either 2 or 4.")

        if tile_size < 32:
            raise ValueError("Tile size must be at least 32 pixels.")

        if overlap < 0 or overlap * 2 >= tile_size:
            raise ValueError("Invalid tile overlap.")

        height, width = frame.shape[:2]
        stride = tile_size - 2 * overlap

        # Add reflected context around the image.
        padded_h = max(tile_size, height + 2 * overlap)
        padded_w = max(tile_size, width + 2 * overlap)

        extra_h = (
            tile_size - ((padded_h - tile_size) % stride)
        ) % stride
        extra_w = (
            tile_size - ((padded_w - tile_size) % stride)
        ) % stride

        padded_h += extra_h
        padded_w += extra_w

        bottom = padded_h - height - overlap
        right = padded_w - width - overlap

        padded = cv2.copyMakeBorder(
            frame,
            overlap, bottom,
            overlap, right,
            cv2.BORDER_REFLECT_101
        )

        output = np.zeros(
            (padded_h * 4, padded_w * 4, 3),
            dtype=np.float32
        )

        ys = self._tile_starts(padded_h, tile_size, stride)
        xs = self._tile_starts(padded_w, tile_size, stride)

        for y in ys:
            for x in xs:
                tile = padded[
                    y:y + tile_size,
                    x:x + tile_size
                ]

                rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                tensor = rgb.astype(np.float32) / 255.0
                tensor = np.transpose(tensor, (2, 0, 1))[None]

                prediction = self.session.run(
                    [self.output_name],
                    {self.input_name: tensor}
                )[0]

                result = prediction[0].transpose(1, 2, 0)
                result = np.clip(result, 0.0, 1.0)

                crop_top = overlap * 4 if y > 0 else 0
                crop_left = overlap * 4 if x > 0 else 0
                crop_bottom = (
                    overlap * 4 if y + tile_size < padded_h else 0
                )
                crop_right = (
                    overlap * 4 if x + tile_size < padded_w else 0
                )

                y1 = crop_top
                x1 = crop_left
                y2 = result.shape[0] - crop_bottom
                x2 = result.shape[1] - crop_right

                target_y = y * 4 + crop_top
                target_x = x * 4 + crop_left

                output[
                    target_y:target_y + (y2 - y1),
                    target_x:target_x + (x2 - x1)
                ] = result[y1:y2, x1:x2]

        # Remove the reflected outer border.
        border = overlap * 4
        output = output[
            border:border + height * 4,
            border:border + width * 4
        ]

        rgb_output = np.clip(output * 255.0, 0, 255).astype(np.uint8)
        bgr_output = cv2.cvtColor(rgb_output, cv2.COLOR_RGB2BGR)

        if scale == 2:
            bgr_output = cv2.resize(
                bgr_output,
                (width * 2, height * 2),
                interpolation=cv2.INTER_AREA
            )

        return bgr_output
