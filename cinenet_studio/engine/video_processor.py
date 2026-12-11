import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import imageio_ffmpeg
import subprocess
from pathlib import Path
import time
from .color_grader import CinematicColorGrader
from .lut_engine import CubeLUT


class VideoProcessor:
    def __init__(self, black=0, white=255, gamma=100, aperture=70,
                 focus_value=0, crf=17, preset="medium",
                 ):
        self.root = Path(__file__).resolve().parents[2]
        self.segmenter_path = self.root / "models/portrait/selfie_segmenter.tflite"
        self.rvm_path = self.root / "models/matting/rvm_mobilenetv3_fp32.onnx"
        self.depth_path = self.root / "checkpoints/zipdepth_base_npu_288x384.onnx"

        if not self.rvm_path.exists():
            raise FileNotFoundError(self.rvm_path)
        if not self.depth_path.exists():
            raise FileNotFoundError(self.depth_path)

        self.black = black
        self.white = white
        self.gamma = gamma
        self.aperture = aperture
        self.focus_value = focus_value
        self.crf = crf
        self.preset = preset
        self.effect_enabled = True
        self.matte_feather = 0.0
        self.matte_boundary = 0.0
        self.color_grader = CinematicColorGrader(intensity=0.65)
        self.lut_directory = self.root / 'luts'
        self.lut_directory.mkdir(parents=True, exist_ok=True)
        self.lut_name = 'None'
        self.lut_intensity = 1.0
        self._lut_cache = {}
        self.image_enhancer = None

        self.depth_ema = None
        self.focus_ema = None
        self.blur_ema = None

        cv2.setNumThreads(2)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1

        self.depth_session = ort.InferenceSession(
            str(self.depth_path),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )
        self.depth_input = self.depth_session.get_inputs()[0].name

        self.rvm_session = ort.InferenceSession(
            str(self.rvm_path),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )
        self.rvm_input_names = [item.name for item in self.rvm_session.get_inputs()]
        self.rvm_output_names = [item.name for item in self.rvm_session.get_outputs()]
        self.rvm_state_channels = (16, 20, 40, 64)
        self.rvm_downsample_ratio = 0.25
        self.reset_rvm_state()

        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    def reset_rvm_state(self):
        self.rvm_states = [
            np.zeros((1, channels, 1, 1), dtype=np.float32)
            for channels in self.rvm_state_channels
        ]

    def estimate_matte(self, rgb):
        h, w = rgb.shape[:2]
        src = np.transpose(
            rgb.astype(np.float32) / 255.0, (2, 0, 1)
        )[None].astype(np.float32)

        inputs = {
            "src": src,
            "r1i": self.rvm_states[0],
            "r2i": self.rvm_states[1],
            "r3i": self.rvm_states[2],
            "r4i": self.rvm_states[3],
            "downsample_ratio": np.array(
                [self.rvm_downsample_ratio], dtype=np.float32
            )
        }

        outputs = self.rvm_session.run(
            self.rvm_output_names, inputs
        )
        result = dict(zip(self.rvm_output_names, outputs))

        self.rvm_states = [
            result["r1o"], result["r2o"],
            result["r3o"], result["r4o"]
        ]

        alpha = np.clip(result["pha"][0, 0], 0.0, 1.0)
        if alpha.shape != (h, w):
            alpha = cv2.resize(
                alpha, (w, h), interpolation=cv2.INTER_LINEAR
            )

        return alpha.astype(np.float32)

    def refine_mask(self, frame, mask):
        guide = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        source_mask = np.clip(mask.astype(np.float32), 0.0, 1.0)

        refined = source_mask
        # Edge-aware refinement (OpenCV contrib). Falls back safely if unavailable.
        try:
            refined = cv2.ximgproc.guidedFilter(guide, refined, radius=8, eps=5e-4)
        except Exception:
            try:
                refined = cv2.bilateralFilter(refined, 9, 0.06, 9)
            except Exception:
                pass

        refined = np.clip(refined, 0.0, 1.0)

        # Soft edge contrast: cleans haze while preserving fine hair/detail better
        # than a hard global threshold.
        low, high = 0.06, 0.96
        refined = np.clip((refined - low) / max(high - low, 1e-5), 0.0, 1.0)
        refined = refined * refined * (3.0 - 2.0 * refined)  # smoothstep

        # Remove small holes/speckles, then keep edge detail.
        mask_u8 = np.clip(refined * 255.0, 0, 255).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
        refined = mask_u8.astype(np.float32) / 255.0

        # Re-apply edge-aware filter after morphology for cleaner contours.
        try:
            refined = cv2.ximgproc.guidedFilter(guide, refined, radius=4, eps=2e-4)
        except Exception:
            refined = cv2.GaussianBlur(refined, (0, 0), 0.4)

        return np.clip(refined, 0.0, 1.0).astype(np.float32)

    def prepare_matte(self, frame, matte, feather=0.0, boundary=0.0):
        matte = self.refine_mask(frame, matte)

        boundary = float(np.clip(boundary, -50.0, 50.0))
        if abs(boundary) > 0.01:
            amount = max(1, int(round(abs(boundary))))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (amount * 2 + 1, amount * 2 + 1)
            )
            matte_u8 = np.clip(matte * 255.0, 0, 255).astype(np.uint8)
            if boundary > 0:
                matte_u8 = cv2.dilate(matte_u8, kernel, iterations=1)
            else:
                matte_u8 = cv2.erode(matte_u8, kernel, iterations=1)
            matte = matte_u8.astype(np.float32) / 255.0

        feather = float(np.clip(feather, 0.0, 30.0))
        if feather > 0:
            # More powerful, perceptible feather range for the 0-30 UI slider.
            sigma = max(feather * 0.35, 0.15)
            soft = cv2.GaussianBlur(matte, (0, 0), sigma)

            # Keep core subject/background stable while softening the transition band.
            core_low = np.clip(0.10 + feather * 0.004, 0.10, 0.22)
            core_high = np.clip(0.90 - feather * 0.004, 0.78, 0.90)
            matte = np.clip((soft - core_low) / max(core_high - core_low, 1e-5), 0.0, 1.0)

            # Extra pass for high feather values so the control has real "power".
            if feather >= 12:
                sigma2 = max(feather * 0.18, 0.2)
                matte = cv2.GaussianBlur(matte, (0, 0), sigma2)

        return np.clip(matte, 0.0, 1.0).astype(np.float32)

    def estimate_depth(self, rgb, width, height):
        small = cv2.resize(rgb, (384, 288))
        tensor = np.transpose(
            small.astype(np.float32) / 255.0, (2, 0, 1)
        )[None].astype(np.float32)

        depth = self.depth_session.run(
            None, {self.depth_input: tensor}
        )[0][0, 0]

        return cv2.resize(depth, (width, height))

    def calibrate_depth(self, depth):
        black = self.black / 255.0
        white = max(self.white / 255.0, black + 0.01)

        calibrated = np.clip(
            (depth - black) / (white - black), 0, 1
        )
        gamma_value = max(self.gamma / 100.0, 0.05)
        calibrated = np.power(
            calibrated, 1.0 / gamma_value
        ).astype(np.float32)

        calibrated = cv2.GaussianBlur(
            calibrated, (0, 0), 1.5
        )
        return calibrated

    def render(self, frame, mask, depth):
        h, w = frame.shape[:2]

        calibrated = self.calibrate_depth(depth)

        if self.depth_ema is None or self.depth_ema.shape != calibrated.shape:
            self.depth_ema = calibrated.copy()
        else:
            cv2.accumulateWeighted(
                calibrated, self.depth_ema, 0.20
            )

        stable_depth = self.depth_ema
        subject_depth = stable_depth[mask > 0.70]

        if subject_depth.size < 100:
            return frame.copy(), 0.0

        measured_focus = float(np.median(subject_depth))

        if self.focus_value == 0:
            target_focus = measured_focus
        else:
            target_focus = self.focus_value / 255.0

        if self.focus_ema is None:
            self.focus_ema = target_focus
        else:
            self.focus_ema = (
                0.18 * target_focus + 0.82 * self.focus_ema
            )

        focus = float(self.focus_ema)

        far_score = np.clip(
            (focus - stable_depth) / max(focus, 0.05), 0, 1
        )
        far_score = cv2.GaussianBlur(
            far_score.astype(np.float32), (0, 0), 1.5
        )

        if self.blur_ema is None or self.blur_ema.shape != far_score.shape:
            self.blur_ema = far_score.copy()
        else:
            cv2.accumulateWeighted(
                far_score, self.blur_ema, 0.18
            )

        far_score = self.blur_ema
        strength = (self.aperture / 100.0) * 0.65

        if strength <= 0.001:
            background = frame.copy()
        else:
            # Work at half resolution for practical offline performance.
            small_w = max(2, int(w * 0.5))
            small_h = max(2, int(h * 0.5))

            small_frame = cv2.resize(
                frame, (small_w, small_h),
                interpolation=cv2.INTER_AREA
            )

            # Circular aperture kernels with softly feathered edges.
            if not hasattr(self, "_bokeh_kernels"):
                self._bokeh_kernels = {}

            def aperture_kernel(radius):
                if radius not in self._bokeh_kernels:
                    coords = np.arange(-radius, radius + 1, dtype=np.float32)
                    xx, yy = np.meshgrid(coords, coords)
                    distance = np.sqrt(xx * xx + yy * yy)

                    kernel = np.clip(
                        1.0 - (distance / (radius + 0.5)) ** 6,
                        0.0, 1.0
                    )
                    kernel /= max(float(kernel.sum()), 1e-8)
                    self._bokeh_kernels[radius] = kernel.astype(np.float32)

                return self._bokeh_kernels[radius]

            # Increasing aperture radii create progressively stronger bokeh.
            blur_light = cv2.filter2D(
                small_frame, -1, aperture_kernel(3),
                borderType=cv2.BORDER_REFLECT
            )
            blur_medium = cv2.filter2D(
                small_frame, -1, aperture_kernel(7),
                borderType=cv2.BORDER_REFLECT
            )
            blur_strong = cv2.filter2D(
                small_frame, -1, aperture_kernel(9),
                borderType=cv2.BORDER_REFLECT
            )

            # Map depth-dependent blur amount to four optical blur levels.
            amount = cv2.resize(
                np.clip(far_score * strength, 0, 1),
                (small_w, small_h),
                interpolation=cv2.INTER_AREA
            )
            level = amount * 3.0

            weights = [
                np.clip(1.0 - level, 0.0, 1.0),
                np.clip(1.0 - np.abs(level - 1.0), 0.0, 1.0),
                np.clip(1.0 - np.abs(level - 2.0), 0.0, 1.0),
                np.clip(level - 2.0, 0.0, 1.0)
            ]

            layers = [
                small_frame,
                blur_light,
                blur_medium,
                blur_strong
            ]

            combined = np.zeros(
                (small_h, small_w, 3), dtype=np.float32
            )

            for layer, weight in zip(layers, weights):
                combined += (
                    layer.astype(np.float32) *
                    weight[:, :, None]
                )

            small_background = np.clip(
                combined, 0, 255
            ).astype(np.uint8)

            background = cv2.resize(
                small_background, (w, h),
                interpolation=cv2.INTER_LINEAR
            )

        alpha = np.clip(mask, 0, 1).astype(np.float32)

        # Slight edge defocus on the matte boundary reduces bright/dark halos.
        edge = cv2.Laplacian(alpha, cv2.CV_32F, ksize=3)
        edge = np.clip(np.abs(edge) * 4.0, 0.0, 1.0)
        boundary = np.clip(edge * (1.0 - np.abs(alpha - 0.5) * 2.0) * 2.0, 0.0, 1.0)
        if np.any(boundary > 0.01):
            soft_subject = cv2.GaussianBlur(frame, (0, 0), 1.0)
            mix = (boundary * 0.45)[..., None]
            frame = (frame.astype(np.float32) * (1.0 - mix) + soft_subject.astype(np.float32) * mix).astype(np.uint8)

        # Suppress background color spill on semi-transparent edge pixels.
        edge_mix = np.clip((1.0 - np.abs(alpha - 0.5) * 2.0) * 0.65, 0.0, 1.0)[..., None]
        decontam = frame.astype(np.float32)
        bg = background.astype(np.float32)
        bg_luma = (0.114 * bg[..., 0] + 0.587 * bg[..., 1] + 0.299 * bg[..., 2])[..., None]
        decontam = decontam * (1.0 - edge_mix) + (decontam * 0.7 + bg_luma * 0.3) * edge_mix
        frame = np.clip(decontam, 0, 255).astype(np.uint8)

        final = cv2.blendLinear(
            background, frame, 1.0 - alpha, alpha
        )

        return final, focus

    def apply_selected_lut(self, frame):
        name = str(self.lut_name or 'None')
        if name == 'None' or self.lut_intensity <= 0:
            return frame

        path = (self.lut_directory / name).resolve()
        if path.parent != self.lut_directory.resolve() or path.suffix.lower() != '.cube':
            raise ValueError('Invalid LUT selection.')
        if not path.is_file():
            raise FileNotFoundError(f'LUT not found: {path.name}')

        lut = self._lut_cache.get(str(path))
        if lut is None:
            lut = CubeLUT(path)
            self._lut_cache[str(path)] = lut

        return lut.apply(frame, self.lut_intensity)

    def grade_frame(self, rendered):
        graded = self.color_grader.grade(rendered)
        return self.apply_selected_lut(graded)

    def process(self, input_path, output_path, progress_callback=None):
        input_path = Path(input_path).resolve()
        output_path = Path(output_path).resolve()

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        if input_path == output_path:
            raise ValueError("Input and output paths must be different.")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError("Could not open input video.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if not fps or fps <= 0:
            capture.release()
            raise RuntimeError("Could not determine source video FPS.")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError("Invalid source video dimensions.")

        ffmpeg_command = [
            self.ffmpeg,
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-i", str(input_path),
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:v", "libx264",
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            str(output_path)
        ]

        process = None
        processed = 0
        started = time.perf_counter()
        previous_timestamp = -1

        try:
            process = subprocess.Popen(
                ffmpeg_command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=10**7
            )

            self.reset_rvm_state()

            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                if not getattr(self, 'effect_enabled', True):
                    rendered = frame.copy()
                    if str(self.lut_name or 'None') != 'None' and self.lut_intensity > 0:
                        rendered = self.apply_selected_lut(rendered)
                    focus = 0.0
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mask = self.estimate_matte(rgb)
                    depth = self.estimate_depth(rgb, width, height)

                    mask = self.prepare_matte(
                        frame,
                        mask,
                        feather=float(getattr(self, 'matte_feather', 0.0)),
                        boundary=float(getattr(self, 'matte_boundary', 0.0)),
                    )
                    rendered, focus = self.render(frame, mask, depth)
                    rendered = self.grade_frame(rendered)
                process.stdin.write(
                    np.ascontiguousarray(rendered).tobytes()
                )

                processed += 1

                if progress_callback and (
                    processed % 5 == 0 or processed == total_frames
                ):
                    progress_callback(
                        processed,
                        total_frames,
                        processed / max(
                            time.perf_counter() - started, 0.001
                        ),
                        focus
                    )

            capture.release()
            process.stdin.close()
            return_code = process.wait()

            if return_code != 0:
                raise RuntimeError(
                    f"FFmpeg export failed with exit code {return_code}. "
                    "Check that the source audio/video codecs are supported."
                )

            if not output_path.exists() or output_path.stat().st_size == 0:
                raise RuntimeError("Export did not produce a valid video.")

            return {
                "output": str(output_path),
                "frames": processed,
                "fps": fps,
                "resolution": f"{width}x{height}",
                "duration": processed / fps,
                "elapsed": time.perf_counter() - started
            }

        except Exception:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
            raise

        finally:
            capture.release()

