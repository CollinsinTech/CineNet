from pathlib import Path

source = Path("webcam/cinenet_temporal_stabilizer.py").read_text()

source = source.replace(
    "previous_gray = None\nprevious_depth = None\nlocked_low = None\nlocked_high = None",
    "smooth_low = None\nsmooth_high = None"
)

start = source.index("        # Lock the display range on the first frame")
end = source.index("        # Difference visualization", start)

replacement = '''
        # Robust depth range estimation
        measured_low = float(np.percentile(raw_depth, 2))
        measured_high = float(np.percentile(raw_depth, 98))

        if smooth_low is None:
            smooth_low = measured_low
            smooth_high = measured_high
        else:
            # Slowly stabilise global depth scale and offset
            smooth_low = 0.08 * measured_low + 0.92 * smooth_low
            smooth_high = 0.08 * measured_high + 0.92 * smooth_high

        depth_range = max(smooth_high - smooth_low, 1e-6)

        raw = np.clip(
            (raw_depth - smooth_low) / depth_range,
            0, 1
        ).astype(np.float32)

        # Edge-preserving spatial denoising
        raw_u8 = (raw * 255).astype(np.uint8)

        filtered = cv2.bilateralFilter(
            raw_u8,
            5,
            20,
            5
        )

        stable = filtered.astype(np.float32) / 255.0

'''

source = source[:start] + replacement + source[end:]

source = source.replace(
    "difference = np.abs(raw - stable)",
    "difference = np.abs(raw - stable)"
)

source = source.replace(
    "        previous_gray = gray.copy()\n        previous_depth = stable.copy()\n",
    ""
)

source = source.replace(
    "CineNet Temporal Depth Stabiliser",
    "CineNet Temporal Depth Stabiliser V3"
)

Path("webcam/cinenet_temporal_stabilizer_v3.py").write_text(source)

print("Created CineNet Temporal Stabiliser V3.")
print("Optical flow disabled; global depth range stabilisation enabled.")
