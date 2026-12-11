from __future__ import annotations

import cv2
import numpy as np


class CinematicColorGrader:
    """Lightweight, temporally stable cinematic color correction."""

    def __init__(self, intensity=0.65, auto_exposure=True,
                 auto_white_balance=True):
        self.intensity = float(np.clip(intensity, 0.0, 1.0))
        self.auto_exposure = auto_exposure
        self.auto_white_balance = auto_white_balance
        self.exposure_ema = None
        self.wb_ema = None

    def reset(self):
        self.exposure_ema = None
        self.wb_ema = None

    def _analyse(self, frame):
        sample = cv2.resize(frame, (160, 160), interpolation=cv2.INTER_AREA)
        sample = sample.astype(np.float32) / 255.0

        luminance = (
            0.0722 * sample[:, :, 0]
            + 0.7152 * sample[:, :, 1]
            + 0.2126 * sample[:, :, 2]
        )

        low, median, high = np.percentile(
            luminance, [5, 50, 95]
        )

        target_median = 0.42
        exposure = np.clip(
            target_median / max(float(median), 0.04),
            0.72, 1.35
        )

        # Conservative white balance using reliable neutral regions only.
        maximum = sample.max(axis=2)
        minimum = sample.min(axis=2)
        saturation = (maximum - minimum) / np.maximum(maximum, 1e-5)

        neutral = (
            (saturation < 0.12)
            & (luminance > 0.18)
            & (luminance < 0.85)
        )

        if np.count_nonzero(neutral) >= 100:
            channel_means = np.array([
                np.median(sample[:, :, channel][neutral])
                for channel in range(3)
            ], dtype=np.float32)

            channel_means = np.maximum(channel_means, 0.05)
            target = float(np.mean(channel_means))

            # Apply only a restrained correction; preserve scene lighting.
            gains = 1.0 + 0.5 * (target / channel_means - 1.0)
            gains = np.clip(gains, 0.94, 1.06)
        else:
            # No trustworthy neutral reference: do not guess.
            gains = np.ones(3, dtype=np.float32)

        return float(exposure), gains

    def grade(self, frame, intensity=None):
        if frame is None or frame.size == 0:
            return frame

        amount = self.intensity if intensity is None else float(intensity)
        amount = float(np.clip(amount, 0.0, 1.0))

        if amount <= 0.001:
            return frame.copy()

        exposure, gains = self._analyse(frame)

        if not self.auto_exposure:
            exposure = 1.0

        if not self.auto_white_balance:
            gains = np.ones(3, dtype=np.float32)

        if self.exposure_ema is None:
            self.exposure_ema = exposure
            self.wb_ema = gains.copy()
        else:
            self.exposure_ema = (
                0.12 * exposure + 0.88 * self.exposure_ema
            )
            self.wb_ema = (
                0.12 * gains + 0.88 * self.wb_ema
            )

        image = frame.astype(np.float32) / 255.0

        # Apply gentle automatic white balance and exposure.
        balanced = image * self.wb_ema.reshape(1, 1, 3)
        balanced *= self.exposure_ema
        balanced = np.clip(balanced, 0.0, 1.0)

        # Filmic contrast curve with soft highlight compression.
        contrast = 1.0 + 0.22 * amount
        curved = (balanced - 0.5) * contrast + 0.5
        curved = np.clip(curved, 0.0, 1.0)

        # Soft shoulder: retain detail in bright areas.
        shoulder = curved / (1.0 + 0.16 * curved)
        shoulder /= 1.0 / 1.16
        curved = np.clip(shoulder, 0.0, 1.0)

        # Controlled saturation without aggressive skin hue shifts.
        hsv = cv2.cvtColor(
            curved.astype(np.float32), cv2.COLOR_BGR2HSV
        )
        hsv[:, :, 1] *= 1.0 + 0.10 * amount
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0.0, 1.0)
        curved = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Subtle cool shadows and warm highlights.
        luminance = (
            0.0722 * curved[:, :, 0]
            + 0.7152 * curved[:, :, 1]
            + 0.2126 * curved[:, :, 2]
        )
        shadow_weight = np.clip(1.0 - luminance * 2.0, 0.0, 1.0)
        highlight_weight = np.clip(
            (luminance - 0.45) * 1.8, 0.0, 1.0
        )

        toned = curved.copy()
        toned[:, :, 0] += 0.018 * amount * shadow_weight
        toned[:, :, 1] += 0.006 * amount * highlight_weight
        toned[:, :, 2] += 0.014 * amount * highlight_weight
        toned = np.clip(toned, 0.0, 1.0)

        # Blend with the original to keep the look restrained.
        result = (
            image * (1.0 - amount) + toned * amount
        )

        return np.clip(
            result * 255.0, 0, 255
        ).astype(np.uint8)
