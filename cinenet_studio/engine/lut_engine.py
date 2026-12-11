from pathlib import Path
import numpy as np


class CubeLUT:
    def __init__(self, path):
        self.path = Path(path)
        self.size = None
        self.domain_min = np.zeros(3, dtype=np.float32)
        self.domain_max = np.ones(3, dtype=np.float32)
        self.table = None
        self._load()

    def _load(self):
        values = []
        size = None

        with self.path.open("r", encoding="utf-8-sig") as file:
            for raw in file:
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue

                parts = line.split()
                command = parts[0].upper()

                if command in ("TITLE", "LUT_1D_SIZE"):
                    continue

                if command == "LUT_3D_SIZE":
                    size = int(parts[1])
                    continue

                if command == "DOMAIN_MIN":
                    self.domain_min = np.asarray(
                        [float(x) for x in parts[1:4]], dtype=np.float32
                    )
                    continue

                if command == "DOMAIN_MAX":
                    self.domain_max = np.asarray(
                        [float(x) for x in parts[1:4]], dtype=np.float32
                    )
                    continue

                if len(parts) == 3:
                    try:
                        values.append([float(x) for x in parts])
                    except ValueError:
                        continue

        if size is None or size < 2:
            raise ValueError(f"Invalid 3D LUT size: {self.path.name}")

        if len(values) != size ** 3:
            raise ValueError(
                f"{self.path.name}: expected {size ** 3} entries, "
                f"found {len(values)}."
            )

        if np.any(self.domain_max <= self.domain_min):
            raise ValueError("Invalid LUT domain.")

        self.size = size

        # .cube ordering: red changes fastest, then green, then blue.
        self.table = np.asarray(values, dtype=np.float32).reshape(
            size, size, size, 3
        )

    def apply(self, frame, intensity=1.0):
        amount = float(np.clip(intensity, 0.0, 1.0))
        if amount <= 0:
            return frame

        rgb = frame[:, :, ::-1].astype(np.float32) / 255.0

        domain = (
            (rgb - self.domain_min) /
            (self.domain_max - self.domain_min)
        )
        coordinates = np.clip(domain, 0.0, 1.0) * (self.size - 1)

        low = np.floor(coordinates).astype(np.int32)
        high = np.minimum(low + 1, self.size - 1)
        fraction = coordinates - low

        r0, g0, b0 = low[..., 0], low[..., 1], low[..., 2]
        r1, g1, b1 = high[..., 0], high[..., 1], high[..., 2]

        fr = fraction[..., 0:1]
        fg = fraction[..., 1:2]
        fb = fraction[..., 2:3]

        lut = self.table

        c000 = lut[b0, g0, r0]
        c100 = lut[b0, g0, r1]
        c010 = lut[b0, g1, r0]
        c110 = lut[b0, g1, r1]
        c001 = lut[b1, g0, r0]
        c101 = lut[b1, g0, r1]
        c011 = lut[b1, g1, r0]
        c111 = lut[b1, g1, r1]

        c00 = c000 * (1 - fr) + c100 * fr
        c10 = c010 * (1 - fr) + c110 * fr
        c01 = c001 * (1 - fr) + c101 * fr
        c11 = c011 * (1 - fr) + c111 * fr

        c0 = c00 * (1 - fg) + c10 * fg
        c1 = c01 * (1 - fg) + c11 * fg

        transformed = c0 * (1 - fb) + c1 * fb
        transformed = np.clip(transformed * 255.0, 0, 255)

        result = (
            rgb * 255.0 * (1.0 - amount) +
            transformed * amount
        )

        return np.clip(result, 0, 255).astype(np.uint8)[:, :, ::-1].copy()
