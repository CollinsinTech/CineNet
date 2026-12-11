from pathlib import Path

source = Path("webcam/cinenet_temporal_stabilizer.py").read_text()

source = source.replace(
    "locked_low = None\nlocked_high = None",
    "previous_gray = None\nprevious_depth = None",
    1
).replace(
    "previous_gray = None\nprevious_depth = None\nprevious_gray = None\nprevious_depth = None",
    "previous_gray = None\nprevious_depth = None",
    1
)

start = source.index("        # Lock the display range on the first frame")
end = source.index("        # Difference visualization", start)

replacement = '''
        # Normalise each frame independently using robust percentiles
        low = float(np.percentile(raw_depth, 2))
        high = float(np.percentile(raw_depth, 98))
        depth_range = max(high - low, 1e-6)

        raw = np.clip(
            (raw_depth - low) / depth_range,
            0, 1
        ).astype(np.float32)

        if previous_gray is None:
            stable = raw.copy()
        else:
            # Current-frame coordinates -> previous-frame coordinates
            flow = cv2.calcOpticalFlowFarneback(
                gray,
                previous_gray,
                None,
                0.5, 3, 21, 3, 5, 1.2, 0
            )

            grid_x, grid_y = np.meshgrid(
                np.arange(w, dtype=np.float32),
                np.arange(h, dtype=np.float32)
            )

            map_x = grid_x + flow[:, :, 0]
            map_y = grid_y + flow[:, :, 1]

            valid = (
                (map_x >= 0) & (map_x < w - 1)
                & (map_y >= 0) & (map_y < h - 1)
            )

            warped_previous = cv2.remap(
                previous_depth,
                map_x, map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            warped_gray = cv2.remap(
                previous_gray,
                map_x, map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            # Keep only locations with reliable visual correspondence
            photometric_error = cv2.absdiff(gray, warped_gray)
            flow_magnitude = np.sqrt(
                flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2
            )

            reliable = (
                valid
                & (photometric_error < 25)
                & (flow_magnitude < 40)
            )

            # Fit current depth to the previous depth reference:
            # previous_depth ~= scale * raw + offset
            sample = reliable[::4, ::4]
            x = raw[::4, ::4][sample].astype(np.float64)
            y = warped_previous[::4, ::4][sample].astype(np.float64)

            scale = 1.0
            offset = 0.0

            if x.size >= 500 and np.std(x) > 1e-5:
                keep = np.ones(x.shape, dtype=bool)

                for _ in range(3):
                    if np.count_nonzero(keep) < 300:
                        break

                    matrix = np.column_stack([
                        x[keep], np.ones(np.count_nonzero(keep))
                    ])

                    scale, offset = np.linalg.lstsq(
                        matrix, y[keep], rcond=None
                    )[0]

                    residual = y - (scale * x + offset)
                    median_residual = np.median(residual[keep])
                    mad = np.median(
                        np.abs(residual[keep] - median_residual)
                    )

                    threshold = max(0.025, 2.5 * 1.4826 * mad)
                    keep = np.abs(
                        residual - median_residual
                    ) < threshold

                scale = float(np.clip(scale, 0.5, 2.0))
                offset = float(np.clip(offset, -0.5, 0.5))

            aligned = np.clip(
                scale * raw + offset, 0, 1
            ).astype(np.float32)

            # Adaptive blending: trust current depth more at disagreements
            difference = np.abs(aligned - warped_previous)

            current_weight = np.clip(
                0.15 + difference * 2.0,
                0.15,
                0.70
            ).astype(np.float32)

            # Do not reuse previous depth where correspondence is unreliable
            current_weight[~reliable] = 1.0

            stable = (
                warped_previous * (1.0 - current_weight)
                + aligned * current_weight
            )

            stable[~valid] = aligned[~valid]

        stable = np.clip(stable, 0, 1).astype(np.float32)

'''

source = source[:start] + replacement + source[end:]

source = source.replace(
    'print("CineNet Temporal Depth Stabiliser")',
    'print("CineNet Temporal Depth Stabiliser V2")'
)

Path("webcam/cinenet_temporal_stabilizer_v2.py").write_text(source)
print("Created webcam/cinenet_temporal_stabilizer_v2.py")
