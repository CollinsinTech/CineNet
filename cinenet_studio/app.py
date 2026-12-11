from pathlib import Path
from collections import deque
from threading import Lock
import sys
import shutil
import json
import zipfile
from datetime import datetime, timezone
import cv2
import numpy as np

from PySide6.QtCore import Qt, QThread, Signal, Slot, QTimer, QRectF, QSize, QPointF, QUrl
from PySide6.QtGui import QImage, QPixmap, QAction, QPainter, QPen, QColor, QIcon, QFont, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QSlider, QFileDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QTabWidget, QStatusBar, QProgressDialog, QMessageBox,
    QComboBox, QToolButton, QScrollArea, QStyle, QSplitter, QSizePolicy
)

from cinenet_studio.engine.video_processor import VideoProcessor
from cinenet_studio.timeline import TimelineClip, TimelineModel, TimelineWidget

from cinenet_studio.licensing import license_status
from cinenet_studio.licensing_ui import ActivationDialog, LicenseInfoDialog



class PreviewWorker(QThread):
    preview_ready = Signal(object)
    status = Signal(str)

    def __init__(self):
        super().__init__()
        self.processor = None
        self._lock = Lock()
        self._pending = None
        self._running = True

    def preview(self, frame, settings):
        with self._lock:
            self._pending = (frame.copy(), settings.copy())
        if not self.isRunning():
            self.start()

    def stop(self):
        self._running = False

    def run(self):
        try:
            self.processor = VideoProcessor()
        except Exception as exc:
            self.status.emit(f"Preview error: {exc}")
            return

        while self._running:
            with self._lock:
                request = self._pending
                self._pending = None

            if request is None:
                self.msleep(20)
                continue

            frame, settings = request
            try:
                payload = self._render_preview(frame, settings)

                # If a newer request arrived while rendering, skip stale output.
                with self._lock:
                    if self._pending is not None:
                        continue

                self.preview_ready.emit(payload)
                self.status.emit("Preview updated")
            except Exception as exc:
                self.status.emit(f"Preview error: {exc}")

    def _render_preview(self, frame, settings):
        p = self.processor
        p.black = settings["black"]
        p.white = settings["white"]
        p.gamma = settings["focal"]
        p.aperture = settings["aperture"]
        p.focus_value = settings["focus"]
        p.lut_name = settings.get("lut_name", "None")
        p.lut_intensity = settings.get("lut_intensity", 1.0)

        if int(settings.get("effect_enabled", 1)) == 0:
            result = frame.copy()
            # Keep LUT grading available as a simple look toggle path.
            if p.lut_name != "None" and p.lut_intensity > 0:
                result = p.apply_selected_lut(result)
            empty = np.zeros(frame.shape[:2], dtype=np.uint8)
            return {
                "rendered": result,
                "matte": empty,
                "cutout": frame.copy(),
            }

        p.reset_rvm_state()
        p.depth_ema = None
        p.focus_ema = None
        p.blur_ema = None

        source = frame
        max_dim = int(settings.get("preview_max_dim", 960))
        height, width = source.shape[:2]
        scale = min(1.0, max_dim / max(height, width, 1))
        if scale < 1.0:
            proc_width = max(2, int(width * scale))
            proc_height = max(2, int(height * scale))
            working = cv2.resize(
                source, (proc_width, proc_height), interpolation=cv2.INTER_AREA
            )
        else:
            working = source
            proc_width, proc_height = width, height

        rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
        matte = p.estimate_matte(rgb)
        depth = p.estimate_depth(rgb, proc_width, proc_height)

        # Composite at full resolution for cleaner subject edges.
        if working.shape[:2] != source.shape[:2]:
            matte = cv2.resize(matte, (width, height), interpolation=cv2.INTER_LINEAR)
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
            composite_frame = source
            feather_amount = float(settings["feather"])  # UI units
        else:
            composite_frame = working
            feather_amount = float(settings["feather"])  # UI units

        matte = p.prepare_matte(
            composite_frame,
            matte,
            feather=feather_amount,
            boundary=float(settings.get("matte_boundary", 0)),
        )
        rendered, _ = p.render(composite_frame, matte, depth)
        rendered = p.grade_frame(rendered)

        matte_vis = np.clip(matte * 255.0, 0, 255).astype(np.uint8)
        matte_vis = cv2.cvtColor(matte_vis, cv2.COLOR_GRAY2BGR)

        cutout = (composite_frame.astype(np.float32) * matte[..., None]).astype(np.uint8)
        checker = np.full_like(composite_frame, 28)
        block = 24
        yy, xx = np.indices(composite_frame.shape[:2])
        checker[((yy // block + xx // block) % 2) == 0] = 52
        cutout = (
            composite_frame.astype(np.float32) * matte[..., None]
            + checker.astype(np.float32) * (1.0 - matte[..., None])
        ).astype(np.uint8)

        depth_vis = p.calibrate_depth(depth)
        depth_vis = np.clip(depth_vis * 255.0, 0, 255).astype(np.uint8)
        depth_vis = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)

        return {
            "rendered": rendered,
            "matte": matte_vis,
            "cutout": cutout,
            "depth": depth_vis,
        }

        return rendered


class ExportWorker(QThread):
    progress = Signal(int, int)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, input_path, output_path, settings):
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.settings = settings

    def run(self):
        try:
            p = VideoProcessor(
                black=self.settings["black"],
                white=self.settings["white"],
                gamma=self.settings["focal"],
                aperture=self.settings["aperture"],
                focus_value=self.settings["focus"],
            )
            p.lut_name = self.settings.get("lut_name", "None")
            p.lut_intensity = self.settings.get("lut_intensity", 1.0)
            p.effect_enabled = bool(int(self.settings.get("effect_enabled", 1)))
            p.matte_feather = float(self.settings.get("feather", 0))
            p.matte_boundary = float(self.settings.get("matte_boundary", 0))
            result = p.process(
                self.input_path,
                self.output_path,
                progress_callback=lambda done, total, speed, focus:
                    self.progress.emit(done, total)
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class PlaybackDecoder(QThread):
    def __init__(self, path, start_frame, capacity=24):
        super().__init__()
        self.path = path
        self.start_frame = start_frame
        self.capacity = capacity
        self.frames = deque()
        self.lock = Lock()
        self.stop_requested = False
        self.finished_decoding = False

    def pop_frame(self):
        with self.lock:
            return self.frames.popleft() if self.frames else None

    def run(self):
        capture = cv2.VideoCapture(self.path)
        try:
            if not capture.isOpened():
                return

            capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            index = self.start_frame

            while not self.stop_requested:
                with self.lock:
                    full = len(self.frames) >= self.capacity

                if full:
                    self.msleep(2)
                    continue

                ok, frame = capture.read()
                if not ok:
                    break

                with self.lock:
                    self.frames.append((index, frame))

                index += 1
        finally:
            capture.release()
            self.finished_decoding = True

    def request_stop(self):
        self.stop_requested = True


class CinematicPlaybackWorker(QThread):
    frame_ready = Signal(int, object, object)
    status = Signal(str)

    def __init__(self, decoder, settings, scale=0.5):
        super().__init__()
        self.decoder = decoder
        self.settings = settings.copy()
        self.scale = scale
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def run(self):
        try:
            s = self.settings
            processor = VideoProcessor(
                black=s["black"],
                white=s["white"],
                gamma=s["focal"],
                aperture=s["aperture"],
                focus_value=s["focus"]
            )

            processor.lut_name = s.get("lut_name", "None")
            processor.lut_intensity = s.get("lut_intensity", 1.0)
            processor.reset_rvm_state()
            processor.depth_ema = None
            processor.focus_ema = None
            processor.blur_ema = None

            self.status.emit("Cinematic playback processing active")

            while not self.stop_requested:
                item = self.decoder.pop_frame()

                if item is None:
                    if self.decoder.finished_decoding:
                        break
                    self.msleep(2)
                    continue

                index, original = item
                height, width = original.shape[:2]

                preview_width = max(2, int(width * self.scale))
                preview_height = max(2, int(height * self.scale))

                frame = cv2.resize(
                    original,
                    (preview_width, preview_height),
                    interpolation=cv2.INTER_AREA
                )

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                matte = processor.estimate_matte(rgb)
                depth = processor.estimate_depth(
                    rgb, preview_width, preview_height
                )

                feather = s["feather"]
                if feather > 0:
                    matte = cv2.GaussianBlur(
                        matte, (0, 0), feather / 10.0
                    )

                rendered, _ = processor.render(frame, matte, depth)
                rendered = processor.grade_frame(rendered)

                self.frame_ready.emit(index, rendered, original)

            self.status.emit("Cinematic playback processing stopped")

        except Exception as exc:
            self.status.emit(f"Cinematic playback error: {exc}")




class NoWheelSlider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class ComparisonPreview(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.original = None
        self.processed = None
        self.matte = None
        self.cutout = None
        self.depth = None
        self.mode = "processed"
        self.zoom = 1.0
        self.split_position = 0.5
        self.dragging_split = False
        self.dragging_pan = False
        self.last_mouse_pos = None
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.setMinimumSize(640, 500)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_frames(self, original=None, processed=None, matte=None, cutout=None, depth=None):
        if original is not None:
            rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.original = QImage(
                rgb.data, w, h, 3*w, QImage.Format_RGB888
            ).copy()

        if processed is not None:
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.processed = QImage(
                rgb.data, w, h, 3*w, QImage.Format_RGB888
            ).copy()

        if matte is not None:
            if len(matte.shape) == 2:
                matte = cv2.cvtColor(matte, cv2.COLOR_GRAY2RGB)
            else:
                matte = cv2.cvtColor(matte, cv2.COLOR_BGR2RGB)
            h, w = matte.shape[:2]
            self.matte = QImage(
                matte.data, w, h, 3*w, QImage.Format_RGB888
            ).copy()

        if cutout is not None:
            cut = cv2.cvtColor(cutout, cv2.COLOR_BGR2RGB)
            h, w = cut.shape[:2]
            self.cutout = QImage(
                cut.data, w, h, 3*w, QImage.Format_RGB888
            ).copy()

        if depth is not None:
            dep = cv2.cvtColor(depth, cv2.COLOR_BGR2RGB)
            h, w = dep.shape[:2]
            self.depth = QImage(
                dep.data, w, h, 3*w, QImage.Format_RGB888
            ).copy()

        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self.update()

    def set_zoom(self, value, anchor=None):
        new_zoom = max(0.05, min(20.0, float(value)))

        if anchor is None:
            anchor = QPointF(self.rect().center())

        center = QPointF(self.rect().center())
        ratio = new_zoom / self.zoom

        # Keep the image point beneath the anchor stationary.
        self.pan_x = (
            anchor.x() - center.x()
            - (anchor.x() - center.x() - self.pan_x) * ratio
        )
        self.pan_y = (
            anchor.y() - center.y()
            - (anchor.y() - center.y() - self.pan_y) * ratio
        )

        self.zoom = new_zoom
        self.update()

    def zoom_in(self):
        self.set_zoom(self.zoom * 1.2)

    def zoom_out(self):
        self.set_zoom(self.zoom / 1.2)

    def reset_view(self):
        # Fit the complete footage inside the preview without cropping.
        self.zoom = 1.0
        self.split_position = 0.5
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def draw_image(self, painter, image, rect):
        if image is None or image.isNull():
            return

        source_ratio = image.width() / max(1, image.height())
        target_ratio = rect.width() / max(1, rect.height())

        if source_ratio > target_ratio:
            width = rect.width()
            height = width / source_ratio
        else:
            height = rect.height()
            width = height * source_ratio

        painter.save()

        # Scale around the centre of the preview and apply free positioning.
        painter.translate(
            rect.center().x() + self.pan_x,
            rect.center().y() + self.pan_y
        )
        painter.scale(self.zoom, self.zoom)

        target = QRectF(-width / 2, -height / 2, width, height)
        painter.drawImage(target, image)

        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#0b0e12"))

        bounds = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        original = self.original
        processed = self.processed or original

        if original is None and processed is None and self.matte is None and self.cutout is None:
            painter.setPen(QPen(QColor("#2f3742"), 1))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
            painter.setPen(QColor("#d7dee8"))
            painter.setFont(QFont("Segoe UI", 14, QFont.DemiBold))
            painter.drawText(self.rect().adjusted(0, -18, 0, -18), Qt.AlignCenter, "No media loaded")
            painter.setPen(QColor("#8a96a5"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(self.rect().adjusted(0, 20, 0, 20), Qt.AlignCenter, "Open a video or project to begin editing")
            painter.end()
            return

        # subtle branded watermark
        if hasattr(self.window(), "app_icon") and not self.window().app_icon.isNull():
            wm = self.window().app_icon.pixmap(28, 28)
            if not wm.isNull():
                painter.setOpacity(0.18)
                painter.drawPixmap(self.width() - wm.width() - 12, 10, wm)
                painter.setOpacity(1.0)

        if self.mode == "side":
            left = QRectF(bounds.left(), bounds.top(),
                          bounds.width() / 2, bounds.height())
            right = QRectF(bounds.center().x(), bounds.top(),
                           bounds.width() / 2, bounds.height())

            painter.save()
            painter.setClipRect(left)
            self.draw_image(painter, original, left)
            painter.restore()

            painter.save()
            painter.setClipRect(right)
            self.draw_image(painter, processed, right)
            painter.restore()

            painter.setPen(QPen(QColor("#55aaff"), 2))
            painter.drawLine(bounds.center().x(), bounds.top(),
                             bounds.center().x(), bounds.bottom())

            painter.setPen(QColor("#ffffff"))
            painter.drawText(16, 28, "ORIGINAL")
            painter.drawText(int(bounds.center().x()) + 16, 28, "CINENET")

        elif self.mode == "split":
            self.draw_image(painter, original, bounds)

            split_x = bounds.left() + bounds.width() * self.split_position
            right_clip = QRectF(
                split_x, bounds.top(),
                bounds.right() - split_x, bounds.height()
            )

            painter.save()
            painter.setClipRect(right_clip)
            self.draw_image(painter, processed, bounds)
            painter.restore()

            painter.setPen(QPen(QColor("#55aaff"), 3))
            painter.drawLine(split_x, bounds.top(), split_x, bounds.bottom())
            painter.setBrush(QColor("#55aaff"))
            painter.drawEllipse(QRectF(split_x - 7, bounds.center().y() - 18, 14, 36))

            painter.setPen(QColor("#ffffff"))
            painter.drawText(16, 28, "ORIGINAL")
            painter.drawText(int(split_x) + 12, 28, "CINENET")

        elif self.mode == "matte":
            matte = self.matte or processed or original
            self.draw_image(painter, matte, bounds)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(16, 28, "MATTE")

        elif self.mode == "cutout":
            cutout = self.cutout or processed or original
            self.draw_image(painter, cutout, bounds)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(16, 28, "SUBJECT CUTOUT")

        elif self.mode == "depth":
            depth = self.depth or processed or original
            self.draw_image(painter, depth, bounds)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(16, 28, "DEPTH MAP")

        else:
            self.draw_image(painter, processed, bounds)

        painter.setPen(QPen(QColor("#343943"), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        painter.setPen(QColor("#b9c5d3"))
        painter.drawText(
            12, self.height() - 12,
            f"{self.zoom:.1f}x"
        )

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            factor = 1.15 if delta > 0 else 1 / 1.15
            self.set_zoom(self.zoom * factor, event.position())
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.mode == "split":
                split_x = self.width() * self.split_position
                if abs(event.position().x() - split_x) < 24:
                    self.dragging_split = True
                    event.accept()
                    return

            # Allow repositioning at every zoom level.
            self.dragging_pan = True
            self.last_mouse_pos = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.dragging_split:
            self.split_position = max(
                0.02, min(0.98, event.position().x() / max(1, self.width()))
            )
            self.update()
            event.accept()
            return

        if self.dragging_pan and self.last_mouse_pos is not None:
            delta = event.position() - self.last_mouse_pos
            self.pan_x += delta.x()
            self.pan_y += delta.y()
            self.last_mouse_pos = event.position()
            self.update()
            event.accept()
            return

        if self.mode == "split" and abs(
            event.position().x() - self.width() * self.split_position
        ) < 24:
            self.setCursor(Qt.SplitHCursor)
        else:
            self.setCursor(Qt.OpenHandCursor)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.dragging_split = False
        self.dragging_pan = False
        self.last_mouse_pos = None
        self.setCursor(Qt.OpenHandCursor)
        super().mouseReleaseEvent(event)


class CineNetStudio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.logo_path = Path(__file__).resolve().parent / "assets" / "cinenet_logo.png"
        self.app_icon = QIcon(str(self.logo_path)) if self.logo_path.exists() else QIcon()
        if not self.app_icon.isNull():
            self.setWindowIcon(self.app_icon)
        self.setWindowTitle("CineNet Studio")
        self.project_path = None
        self.project_created_at = datetime.now(timezone.utc).isoformat()
        self.resize(1280, 800)
        self.capture = None
        self.current_frame = None
        self.is_playing = False
        self.playback_decoder = None
        self.cinematic_worker = None
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.playback_tick)
        self.total_frames = 0
        self.fps = 30
        self.timeline_model = TimelineModel()
        self.timeline_widget = None
        self.worker = PreviewWorker()
        self.worker.preview_ready.connect(self.show_preview)
        self.worker.status.connect(self.statusBar().showMessage)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.request_preview)
        self.preview_delay_ms = 180
        self.preview_max_dim = 960
        self.cinematic_worker = None

        self.setStyleSheet("""
            QMainWindow {
                background: #0f1216;
            }
            QWidget {
                background: transparent;
                color: #e6ebf2;
                font-family: "Segoe UI";
                font-size: 10pt;
            }
            QMenuBar {
                background: #11151a;
                color: #d9e2ec;
                border-bottom: 1px solid #252b34;
                padding: 4px 8px;
            }
            QMenuBar::item {
                background: transparent;
                padding: 6px 10px;
                border-radius: 4px;
                margin: 2px;
            }
            QMenuBar::item:selected {
                background: #232a33;
            }
            QMenu {
                background: #171c23;
                color: #e6ebf2;
                border: 1px solid #2f3742;
                padding: 6px;
            }
            QMenu::item {
                padding: 7px 28px 7px 12px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background: #2a3441;
            }
            QMenu::separator {
                height: 1px;
                background: #2b3340;
                margin: 6px 4px;
            }
            QStatusBar {
                background: #11151a;
                color: #98a6b5;
                border-top: 1px solid #252b34;
                padding: 2px 8px;
            }
            QStatusBar::item {
                border: none;
            }
            QToolTip {
                background: #1d2430;
                color: #eef3f8;
                border: 1px solid #3a4655;
                padding: 5px 7px;
            }
            QPushButton {
                background: #2a313b;
                border: 1px solid #3a4350;
                border-radius: 6px;
                padding: 8px 14px;
                color: #eef3f8;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #343d4a;
                border-color: #4a596c;
            }
            QPushButton:pressed {
                background: #1f2630;
            }
            QPushButton:disabled {
                background: #23282f;
                color: #6f7a87;
                border-color: #2e353f;
            }
            QPushButton#primaryButton {
                background: #1a73c9;
                border: 1px solid #2a86df;
                color: #ffffff;
                padding: 9px 18px;
            }
            QPushButton#primaryButton:hover {
                background: #2584dc;
            }
            QPushButton#primaryButton:pressed {
                background: #155fA8;
            }
            QPushButton#ghostButton {
                background: transparent;
                border: 1px solid #3a4350;
                color: #d7e1ec;
            }
            QPushButton#ghostButton:hover {
                background: #232a33;
            }
            QPushButton[segmented="true"] {
                background: #20262f;
                border: 1px solid #353e4a;
                padding: 7px 12px;
                border-radius: 5px;
                color: #c8d3df;
                font-weight: 600;
            }
            QPushButton[segmented="true"]:hover {
                background: #2a3340;
                color: #f0f5fa;
            }
            QPushButton[segmented="true"]:checked {
                background: #18324a;
                border-color: #3f8fd8;
                color: #f4f9ff;
            }
            QPushButton#iconButton {
                padding: 0px;
                min-width: 32px;
                min-height: 30px;
                background: #232a33;
                border: 1px solid #363f4b;
            }
            QPushButton#iconButton:hover {
                background: #2f3945;
                border-color: #4c5b70;
            }
            QPushButton#zoomButton {
                min-width: 34px;
                padding: 6px 10px;
                font-size: 11pt;
            }
            QTabWidget::pane {
                border: 1px solid #2f3742;
                border-radius: 8px;
                background: #171c23;
                top: -1px;
            }
            QTabBar::tab {
                background: #1a2028;
                color: #aeb9c7;
                border: 1px solid #2f3742;
                border-bottom: none;
                padding: 9px 14px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #171c23;
                color: #f2f7fc;
                border-color: #3d7fbf;
            }
            QTabBar::tab:hover:!selected {
                background: #232b35;
                color: #e3eaf2;
            }
            QScrollArea {
                border: 1px solid #2f3742;
                border-radius: 8px;
                background: #14181d;
            }
            QSplitter::handle {
                background: #1a1f27;
            }
            QSplitter::handle:hover {
                background: #2f6ea8;
            }
            QWidget#previewPanel {
                background: #0f1216;
            }
            QWidget#inspectorPanel {
                background: #151a20;
                border-left: 1px solid #262d37;
            }
            QWidget#headerBar {
                background: #141920;
                border: 1px solid #252c36;
                border-radius: 10px;
            }
            QWidget#previewToolbar {
                background: #141920;
                border: 1px solid #252c36;
                border-radius: 8px;
            }
            QWidget#timelineToolbar {
                background: #141920;
                border: 1px solid #252c36;
                border-radius: 8px;
            }
            QLabel#appTitle {
                font-size: 20px;
                font-weight: 700;
                letter-spacing: 2px;
                color: #f5f8fc;
            }
            QLabel#appSubtitle {
                font-size: 9pt;
                color: #8ea1b5;
                letter-spacing: 0.5px;
            }
            QLabel#brandLogo {
                min-width: 44px;
                min-height: 44px;
                max-width: 44px;
                max-height: 44px;
            }
            QLabel#panelTitle {
                font-size: 11pt;
                font-weight: 700;
                color: #f1f5f9;
                letter-spacing: 0.8px;
            }
            QLabel#sectionHint {
                color: #93a2b3;
                font-size: 9pt;
            }
            QLabel#frameInfoLabel {
                color: #9aa8b8;
                font-size: 9pt;
                padding: 4px 2px;
            }
            QLabel#value {
                color: #7ec0ff;
                font-weight: 600;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background: #3a424d;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #3f8fd8;
                border-radius: 2px;
            }
            QSlider::add-page:horizontal {
                background: #2f3741;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #dcefff;
                border: 2px solid #3f8fd8;
                width: 12px;
                height: 12px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::handle:horizontal:hover {
                background: #ffffff;
            }
            QScrollBar:vertical {
                width: 11px;
                background: #15191f;
                margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #4f5b6a;
                border-radius: 5px;
                min-height: 30px;
            }
            QScrollBar::handle:vertical:hover {
                background: #6f90b4;
            }
            QScrollBar:horizontal {
                height: 11px;
                background: #15191f;
                margin: 2px;
            }
            QScrollBar::handle:horizontal {
                background: #4f5b6a;
                border-radius: 5px;
                min-width: 35px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #6f90b4;
            }
            QScrollBar::add-line, QScrollBar::sub-line {
                width: 0px;
                height: 0px;
            }
            QScrollBar::add-page, QScrollBar::sub-page {
                background: none;
            }
        """)

        self.create_file_menu()

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 8)
        layout.setSpacing(10)

        header = QWidget()
        header.setObjectName("headerBar")
        top = QHBoxLayout(header)
        top.setContentsMargins(16, 10, 16, 10)
        top.setSpacing(12)

        self.brand_logo = QLabel()
        self.brand_logo.setObjectName("brandLogo")
        self.brand_logo.setAlignment(Qt.AlignCenter)
        if hasattr(self, "logo_path") and self.logo_path.exists():
            pix = QPixmap(str(self.logo_path))
            if not pix.isNull():
                self.brand_logo.setPixmap(
                    pix.scaled(44, 44, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
        else:
            self.brand_logo.hide()
        top.addWidget(self.brand_logo)

        title_block = QVBoxLayout()
        title_block.setSpacing(2)
        title = QLabel("CINENET STUDIO")
        title.setObjectName("appTitle")
        subtitle = QLabel("Cinematic video finishing workspace")
        subtitle.setObjectName("appSubtitle")
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        top.addLayout(title_block)
        top.addStretch()

        social_links = [
            ("YouTube", "https://www.youtube.com/@collinstech.online"),
            ("TikTok", "https://www.tiktok.com/@collinstech.online"),
            ("Instagram", "https://www.instagram.com/collinstech.online/"),
            ("GitHub", "https://github.com/CollinsinTech"),
        ]

        for label, url in social_links:
            social_button = QPushButton(label)
            social_button.setObjectName("ghostButton")
            social_button.setToolTip(f"Visit us on {label}")
            social_button.setCursor(Qt.PointingHandCursor)
            social_button.clicked.connect(
                lambda checked=False, link=url:
                    QDesktopServices.openUrl(QUrl(link))
            )
            top.addWidget(social_button)

        open_button = QPushButton("Open Video")
        open_button.setObjectName("ghostButton")
        open_button.setIcon(self.style().standardIcon(QStyle.SP_DialogOpenButton))
        open_button.clicked.connect(self.open_video)
        top.addWidget(open_button)

        self.export_button = QPushButton("Export Video")
        self.export_button.setObjectName("primaryButton")
        self.export_button.setIcon(self.style().standardIcon(QStyle.SP_DialogSaveButton))
        self.export_button.clicked.connect(self.export_video)
        top.addWidget(self.export_button)
        layout.addWidget(header)

        workspace = QSplitter(Qt.Horizontal)
        workspace.setChildrenCollapsible(False)
        workspace.setHandleWidth(5)
        layout.addWidget(workspace, 1)

        preview_column = QVBoxLayout()
        preview_column.setContentsMargins(0, 0, 0, 0)
        preview_column.setSpacing(8)

        preview_toolbar_widget = QWidget()
        preview_toolbar_widget.setObjectName("previewToolbar")
        preview_toolbar = QHBoxLayout(preview_toolbar_widget)
        preview_toolbar.setContentsMargins(10, 8, 10, 8)
        preview_toolbar.setSpacing(6)

        mode_label = QLabel("VIEW")
        mode_label.setObjectName("sectionHint")
        preview_toolbar.addWidget(mode_label)
        preview_toolbar.addSpacing(6)

        self.side_button = QPushButton("Side by Side")
        self.split_button = QPushButton("Split Compare")
        self.processed_button = QPushButton("Processed")
        self.matte_button = QPushButton("Matte")
        self.cutout_button = QPushButton("Cutout")
        self.depth_button = QPushButton("Depth")
        self.zoom_out_button = QPushButton("−")
        self.zoom_in_button = QPushButton("+")
        self.zoom_reset_button = QPushButton("Fit")
        self.preview_quality = QComboBox()
        self.preview_quality.addItem("Fast", 720)
        self.preview_quality.addItem("Balanced", 960)
        self.preview_quality.addItem("Full", 10000)
        self.preview_quality.setCurrentIndex(1)
        self.preview_quality.setToolTip("Preview processing resolution (lower is faster)")

        for button in (
            self.side_button, self.split_button, self.processed_button,
            self.matte_button, self.cutout_button, self.depth_button
        ):
            button.setCheckable(True)
            button.setProperty("segmented", True)
            preview_toolbar.addWidget(button)

        self.processed_button.setChecked(True)

        preview_toolbar.addStretch()
        zoom_label = QLabel("ZOOM")
        zoom_label.setObjectName("sectionHint")
        preview_toolbar.addWidget(zoom_label)
        preview_toolbar.addSpacing(6)
        preview_toolbar.addWidget(self.zoom_out_button)
        preview_toolbar.addWidget(self.zoom_in_button)
        preview_toolbar.addWidget(self.zoom_reset_button)
        preview_toolbar.addSpacing(10)
        quality_label = QLabel("QUALITY")
        quality_label.setObjectName("sectionHint")
        preview_toolbar.addWidget(quality_label)
        preview_toolbar.addSpacing(6)
        preview_toolbar.addWidget(self.preview_quality)
        preview_column.addWidget(preview_toolbar_widget)

        self.preview_canvas = ComparisonPreview()
        preview_column.addWidget(self.preview_canvas, 1)

        self.side_button.clicked.connect(lambda: self.set_preview_mode("side"))
        self.split_button.clicked.connect(lambda: self.set_preview_mode("split"))
        self.processed_button.clicked.connect(lambda: self.set_preview_mode("processed"))
        self.matte_button.clicked.connect(lambda: self.set_preview_mode("matte"))
        self.cutout_button.clicked.connect(lambda: self.set_preview_mode("cutout"))
        self.depth_button.clicked.connect(lambda: self.set_preview_mode("depth"))
        self.zoom_in_button.setToolTip("Zoom in")
        self.zoom_out_button.setToolTip("Zoom out")
        self.zoom_reset_button.setToolTip("Fit entire footage to preview")
        self.zoom_in_button.setObjectName("zoomButton")
        self.zoom_out_button.setObjectName("zoomButton")
        self.zoom_reset_button.setObjectName("ghostButton")

        self.zoom_in_button.clicked.connect(self.preview_canvas.zoom_in)
        self.zoom_out_button.clicked.connect(self.preview_canvas.zoom_out)
        self.zoom_reset_button.clicked.connect(self.preview_canvas.reset_view)
        self.preview_quality.currentIndexChanged.connect(self.on_preview_quality_changed)
        self.set_preview_mode("processed")

        self.frame_info = QLabel("No video loaded")
        self.frame_info.setObjectName("frameInfoLabel")
        preview_column.addWidget(self.frame_info)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self.seek_frame)
        self.frame_slider.hide()  # Internal playback compatibility only

        # Compact playback controls - displayed in the timeline toolbar.
        self.first_frame_button = QPushButton()
        self.prev_button = QPushButton()
        self.play_button = QPushButton()
        self.next_button = QPushButton()
        self.last_frame_button = QPushButton()

        self.play_button.clicked.connect(self.toggle_playback)
        self.prev_button.clicked.connect(
            lambda: self.frame_slider.setValue(
                max(0, self.frame_slider.value() - 1)
            )
        )
        self.next_button.clicked.connect(
            lambda: self.frame_slider.setValue(
                min(max(0, self.total_frames - 1), self.frame_slider.value() + 1)
            )
        )
        self.first_frame_button.clicked.connect(
            lambda: self.seek_source_frame(0)
        )
        self.last_frame_button.clicked.connect(
            lambda: self.seek_source_frame(max(0, self.total_frames - 1))
        )
        preview_panel = QWidget()
        preview_panel.setObjectName("previewPanel")
        preview_panel.setLayout(preview_column)
        preview_panel.setMinimumWidth(320)
        workspace.addWidget(preview_panel)

        controls = QVBoxLayout()
        controls.setSpacing(12)
        controls.setContentsMargins(12, 12, 12, 12)

        controls_title = QLabel("INSPECTOR")
        controls_title.setObjectName("panelTitle")
        controls.addWidget(controls_title)
        controls_hint = QLabel("Adjust depth, subject matte, and cinematic look.")
        controls_hint.setObjectName("sectionHint")
        controls_hint.setWordWrap(True)
        controls.addWidget(controls_hint)

        self.sliders = {}
        self.values = {}
        self.lut_directory = Path(__file__).resolve().parents[1] / 'luts'
        self.lut_directory.mkdir(parents=True, exist_ok=True)
        self.lut_buttons = {}
        self.lut_preview_cache = {}

        groups = [
            ("Depth & Focus", [
                ("focal", "Focal response", 5, 300, 100),
                ("focus", "Focus distance", 0, 255, 0),
                ("black", "Depth black point", 0, 254, 0),
                ("white", "Depth white point", 1, 255, 255),
            ]),
            ("Subject", [
                ("feather", "Matte feather", 0, 30, 0),
                ("matte_boundary", "Matte boundary", -20, 20, 0),
            ]),
            ("Cinematic", [
                ("effect_enabled", "Cinematic effect", 0, 1, 1),
                ("aperture", "Aperture / blur", 0, 100, 70),
                ("lut_intensity", "LUT intensity (%)", 0, 100, 100),
            ]),
        ]

        self.control_tabs = QTabWidget()
        self.control_tabs.setDocumentMode(True)
        self.control_tabs.setMinimumWidth(240)

        for group_name, items in groups:
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(12, 18, 12, 12)
            page_layout.setSpacing(18)

            for key, label, minimum, maximum, initial in items:
                section = QVBoxLayout()
                row = QHBoxLayout()

                name = QLabel(label)
                name.setWordWrap(True)
                value = QLabel(str(initial))
                value.setObjectName("value")
                value.setMinimumWidth(42)
                value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

                slider = NoWheelSlider(Qt.Horizontal)
                slider.setRange(minimum, maximum)
                slider.setValue(initial)
                slider.setMinimumHeight(28)
                slider.valueChanged.connect(
                    lambda v, k=key, val=value: self.control_changed(k, v, val)
                )

                row.addWidget(name, 1)
                row.addWidget(value)

                section.addLayout(row)
                section.addWidget(slider)
                page_layout.addLayout(section)

                self.sliders[key] = slider
                self.values[key] = value

            if group_name == 'Cinematic':
                lut_label = QLabel('Cinematic LUT Library')
                page_layout.addWidget(lut_label)
                self.lut_scroll = QScrollArea()
                self.lut_scroll.setWidgetResizable(True)
                self.lut_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                self.lut_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                self.lut_scroll.setMinimumHeight(180)
                self.lut_scroll.setFrameShape(QScrollArea.NoFrame)
                self.lut_grid_widget = QWidget()
                self.lut_grid = QGridLayout(self.lut_grid_widget)
                self.lut_grid.setContentsMargins(2, 2, 2, 2)
                self.lut_grid.setSpacing(8)
                self.lut_scroll.setWidget(self.lut_grid_widget)
                page_layout.addWidget(self.lut_scroll, 1)
                self.reload_luts()

                import_button = QPushButton('Import .cube LUT')
                import_button.clicked.connect(self.import_lut)
                page_layout.addWidget(import_button)

            page_layout.addStretch()
            self.control_tabs.addTab(page, group_name)

        controls.addWidget(self.control_tabs, 1)

        reset = QPushButton("Reset Adjustments")
        reset.clicked.connect(self.reset_controls)
        controls.addWidget(reset)

        controls_content = QWidget()
        controls_content.setLayout(controls)

        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(QScrollArea.NoFrame)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        controls_scroll.setWidget(controls_content)

        controls_panel = QWidget()
        controls_panel.setObjectName("inspectorPanel")
        controls_panel_layout = QVBoxLayout(controls_panel)
        controls_panel_layout.setContentsMargins(0, 0, 0, 0)
        controls_panel_layout.addWidget(controls_scroll)
        controls_panel.setMinimumWidth(280)
        workspace.addWidget(controls_panel)

        workspace.setStretchFactor(0, 4)
        workspace.setStretchFactor(1, 2)
        workspace.setSizes([1100, 420])


        self.preview_canvas.setMinimumWidth(360)
        self.preview_canvas.setMinimumHeight(320)

        # Timeline editing panel
        timeline_toolbar_widget = QWidget()
        timeline_toolbar_widget.setObjectName("timelineToolbar")
        timeline_toolbar = QHBoxLayout(timeline_toolbar_widget)
        timeline_toolbar.setContentsMargins(10, 6, 10, 6)
        timeline_toolbar.setSpacing(6)
        timeline_badge = QLabel()
        timeline_badge.setObjectName("timelineLogo")
        if hasattr(self, "logo_path") and self.logo_path.exists():
            pix = QPixmap(str(self.logo_path))
            if not pix.isNull():
                timeline_badge.setPixmap(
                    pix.scaled(20, 20, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
        else:
            timeline_badge.hide()
        timeline_toolbar.addWidget(timeline_badge)
        timeline_label = QLabel("TIMELINE")
        timeline_label.setObjectName("panelTitle")
        timeline_toolbar.addWidget(timeline_label)
        timeline_toolbar.addStretch(1)

        # Centered playback transport
        playback_icons = (
            (self.first_frame_button, QStyle.SP_MediaSkipBackward, "First frame"),
            (self.prev_button, QStyle.SP_MediaSeekBackward, "Previous frame"),
            (self.play_button, QStyle.SP_MediaPlay, "Play / Pause"),
            (self.next_button, QStyle.SP_MediaSeekForward, "Next frame"),
            (self.last_frame_button, QStyle.SP_MediaSkipForward, "Last frame"),
        )
        for button, icon_type, tooltip in playback_icons:
            button.setText("")
            button.setIcon(self.style().standardIcon(icon_type))
            button.setIconSize(QSize(16, 16))
            button.setFixedSize(34, 30)
            button.setToolTip(tooltip)
            button.setObjectName("iconButton")
            timeline_toolbar.addWidget(button)

        timeline_toolbar.addSpacing(10)

        # Timeline editing tools
        self.split_clip_button = QPushButton()
        self.delete_clip_button = QPushButton()
        self.duplicate_clip_button = QPushButton()
        self.move_clip_left_button = QPushButton()
        self.move_clip_right_button = QPushButton()
        self.undo_edit_button = QPushButton()
        self.redo_edit_button = QPushButton()

        tool_icons = (
            (self.split_clip_button, QStyle.SP_ToolBarHorizontalExtensionButton, "Split clip at playhead"),
            (self.delete_clip_button, QStyle.SP_TrashIcon, "Delete selected clip"),
            (self.duplicate_clip_button, QStyle.SP_FileDialogNewFolder, "Duplicate selected clip"),
            (self.move_clip_left_button, QStyle.SP_ArrowBack, "Move clip left"),
            (self.move_clip_right_button, QStyle.SP_ArrowForward, "Move clip right"),
            (self.undo_edit_button, QStyle.SP_ArrowBack, "Undo"),
            (self.redo_edit_button, QStyle.SP_ArrowForward, "Redo"),
        )

        for button, icon_type, tooltip in tool_icons:
            button.setText("")
            button.setIcon(self.style().standardIcon(icon_type))
            button.setIconSize(QSize(15, 15))
            button.setFixedSize(34, 30)
            button.setToolTip(tooltip)
            button.setObjectName("iconButton")

            if button in (
                self.move_clip_left_button,
                self.move_clip_right_button,
                self.undo_edit_button,
                self.redo_edit_button,
            ):
                button.hide()
            else:
                timeline_toolbar.addWidget(button)

        timeline_toolbar.addStretch(1)
        timeline_zoom_label = QLabel("Zoom")
        timeline_zoom_label.setObjectName("sectionHint")
        timeline_toolbar.addWidget(timeline_zoom_label)

        self.timeline_zoom = NoWheelSlider(Qt.Horizontal)
        self.timeline_zoom.setRange(15, 200)
        self.timeline_zoom.setValue(80)
        self.timeline_zoom.setFixedWidth(130)
        timeline_toolbar.addWidget(self.timeline_zoom)

        layout.addWidget(timeline_toolbar_widget)

        self.timeline_scroll = QScrollArea()
        self.timeline_scroll.setWidgetResizable(False)
        self.timeline_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.timeline_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.timeline_scroll.setFrameShape(QScrollArea.NoFrame)
        self.timeline_scroll.setFixedHeight(155)

        self.timeline_widget = TimelineWidget(self.timeline_model)
        self.timeline_widget.set_fps(self.fps)
        self.timeline_widget.setFixedHeight(140)
        self.timeline_scroll.setWidget(self.timeline_widget)
        layout.addWidget(self.timeline_scroll)

        self.split_clip_button.clicked.connect(self.split_timeline_clip)
        self.delete_clip_button.clicked.connect(self.delete_timeline_clip)
        self.duplicate_clip_button.clicked.connect(self.duplicate_timeline_clip)
        self.move_clip_left_button.clicked.connect(
            lambda: self.move_timeline_clip(-1)
        )
        self.move_clip_right_button.clicked.connect(
            lambda: self.move_timeline_clip(1)
        )
        self.undo_edit_button.clicked.connect(self.undo_timeline_edit)
        self.redo_edit_button.clicked.connect(self.redo_timeline_edit)
        self.timeline_zoom.valueChanged.connect(self.timeline_widget.set_zoom)
        self.timeline_widget.seekRequested.connect(self.seek_timeline_frame)


        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")
        self.showMaximized()

    def refresh_timeline(self):
        if self.timeline_widget is not None:
            self.timeline_widget.update()

    def split_timeline_clip(self):
        if self.timeline_model.split_at_playhead():
            self.refresh_timeline()
            self.statusBar().showMessage("Clip split at playhead")
        else:
            self.statusBar().showMessage("Move the playhead inside a clip to split")

    def delete_timeline_clip(self):
        if self.timeline_model.delete_selected():
            self.refresh_timeline()
            self.statusBar().showMessage("Selected clip deleted")
        else:
            self.statusBar().showMessage("Select a clip to delete")

    def duplicate_timeline_clip(self):
        if self.timeline_model.duplicate_selected():
            self.refresh_timeline()
            self.statusBar().showMessage("Clip duplicated")

    def move_timeline_clip(self, offset):
        if self.timeline_model.move_selected(offset):
            self.refresh_timeline()
            self.statusBar().showMessage("Clip order changed")

    def undo_timeline_edit(self):
        if self.timeline_model.undo():
            self.refresh_timeline()
            self.statusBar().showMessage("Timeline edit undone")

    def redo_timeline_edit(self):
        if self.timeline_model.redo():
            self.refresh_timeline()
            self.statusBar().showMessage("Timeline edit redone")

    def seek_timeline_frame(self, timeline_frame):
        found = self.timeline_model.clip_at(timeline_frame)
        if found is None:
            return

        _, clip, timeline_start = found
        if not hasattr(self, "video_path"):
            return

        if Path(clip.path).resolve() != Path(self.video_path).resolve():
            self.statusBar().showMessage(
                "This timeline currently supports the loaded source video only"
            )
            return

        source_frame = clip.start_frame + timeline_frame - timeline_start
        self.frame_slider.setValue(source_frame)

    def settings(self):
        values = {key: slider.value() for key, slider in self.sliders.items()}
        values['lut_name'] = getattr(self, 'selected_lut', 'None')
        values['lut_intensity'] = values['lut_intensity'] / 100.0
        values['preview_max_dim'] = getattr(self, 'preview_max_dim', 960)
        values['effect_enabled'] = int(values.get('effect_enabled', 1))
        return values

    def lut_thumbnail_dimensions(self):
        if self.current_frame is None:
            return 96, 58
        height, width = self.current_frame.shape[:2]
        scale = min(96 / width, 160 / height)
        return max(1, round(width * scale)), max(1, round(height * scale))

    def reload_luts(self, selected=None):
        while self.lut_grid.count():
            item = self.lut_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.lut_buttons.clear()
        names = ['None'] + [p.name for p in sorted(self.lut_directory.glob('*.cube'))]
        if selected is not None:
            self.selected_lut = selected
        elif not hasattr(self, 'selected_lut'):
            self.selected_lut = 'None'
        elif self.selected_lut not in names:
            self.selected_lut = 'None'
        for index, name in enumerate(names):
            button = QToolButton()
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setText('Original' if name == 'None' else Path(name).stem)
            thumb_width, thumb_height = self.lut_thumbnail_dimensions()
            button.setIconSize(QSize(thumb_width, thumb_height))
            button.setMinimumHeight(thumb_height + 40)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, n=name: self.select_lut(n))
            self.lut_grid.addWidget(button, index // 2, index % 2)
            self.lut_buttons[name] = button
        self.refresh_lut_thumbnails()
        self.update_lut_selection()

    def update_lut_selection(self):
        for name, button in self.lut_buttons.items():
            button.setChecked(name == self.selected_lut)
            button.setStyleSheet(
                'QToolButton { border: 2px solid #3984d6; border-radius: 7px; padding: 3px; }'
                if name == self.selected_lut else
                'QToolButton { border: 1px solid #444850; border-radius: 7px; padding: 3px; }'
            )

    def select_lut(self, name):
        self.selected_lut = name
        self.update_lut_selection()
        self.request_preview()

    def refresh_lut_thumbnails(self, force=True):
        if self.current_frame is None:
            return

        frame_key = (
            int(self.frame_slider.value()) if hasattr(self, "frame_slider") else None,
            self.current_frame.shape[1],
            self.current_frame.shape[0],
        )
        if not force and getattr(self, "_lut_thumbnail_key", None) == frame_key:
            return
        self._lut_thumbnail_key = frame_key

        from cinenet_studio.engine.lut_engine import CubeLUT
        thumb_width, thumb_height = self.lut_thumbnail_dimensions()
        frame = cv2.resize(
            self.current_frame, (thumb_width, thumb_height),
            interpolation=cv2.INTER_AREA
        )
        for name, button in self.lut_buttons.items():
            try:
                if name == 'None':
                    preview = frame
                else:
                    path = self.lut_directory / name
                    lut = self.lut_preview_cache.get(name)
                    if lut is None:
                        lut = CubeLUT(path)
                        self.lut_preview_cache[name] = lut
                    preview = lut.apply(frame, 1.0)
                rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                image = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                               rgb.strides[0], QImage.Format_RGB888).copy()
                button.setIcon(QIcon(QPixmap.fromImage(image)))
            except Exception as exc:
                button.setToolTip(f'Could not preview {name}: {exc}')

    def import_lut(self):
        source, _ = QFileDialog.getOpenFileName(
            self, 'Import 3D LUT', '', '3D LUT files (*.cube)'
        )
        if not source:
            return
        source_path = Path(source)
        destination = self.lut_directory / source_path.name
        if destination.exists():
            stem = source_path.stem
            suffix = source_path.suffix
            number = 2
            while destination.exists():
                destination = self.lut_directory / f'{stem}_{number}{suffix}'
                number += 1
        try:
            shutil.copy2(source_path, destination)
            self.lut_preview_cache.pop(destination.name, None)
            self.reload_luts(destination.name)
            self.request_preview()
            self.statusBar().showMessage(f'Imported LUT: {destination.name}')
        except Exception as exc:
            QMessageBox.critical(self, 'LUT import failed', str(exc))

    def set_preview_mode(self, mode):
        self.preview_canvas.set_mode(mode)
        self.side_button.setChecked(mode == "side")
        self.split_button.setChecked(mode == "split")
        self.processed_button.setChecked(mode == "processed")
        self.matte_button.setChecked(mode == "matte")
        self.cutout_button.setChecked(mode == "cutout")
        self.depth_button.setChecked(mode == "depth")

    def control_changed(self, key, value, label):
        if key == "effect_enabled":
            label.setText("On" if int(value) == 1 else "Off")
        else:
            label.setText(str(value))
        self.schedule_preview()

    def reset_controls(self):
        defaults = {
            "focal": 100, "focus": 0, "black": 0,
            "white": 255, "feather": 0, "matte_boundary": 0, "aperture": 70,
            "effect_enabled": 1,
            "lut_intensity": 100,
        }
        for key, value in defaults.items():
            self.sliders[key].setValue(value)

    def export_video(self):
        if not self.capture or not hasattr(self, "video_path"):
            QMessageBox.warning(self, "No video", "Open a video before exporting.")
            return

        output, _ = QFileDialog.getSaveFileName(
            self, "Export cinematic video",
            str(Path(self.video_path).with_name(
                Path(self.video_path).stem + "_cinenet.mp4"
            )),
            "MP4 video (*.mp4)"
        )
        if not output:
            return
        if not output.lower().endswith(".mp4"):
            output += ".mp4"

        if Path(output).resolve() == Path(self.video_path).resolve():
            QMessageBox.warning(self, "Invalid output", "Choose a different output file.")
            return

        self.export_button.setEnabled(False)
        self.statusBar().showMessage("Starting rendering...")

        self.render_dialog = QProgressDialog(
            "Initializing CineNet rendering...",
            "",
            0,
            100,
            self
        )
        self.render_dialog.setWindowTitle("Rendering Video")
        self.render_dialog.setWindowModality(Qt.WindowModal)
        self.render_dialog.setCancelButton(None)
        self.render_dialog.setMinimumDuration(0)
        self.render_dialog.setAutoClose(False)
        self.render_dialog.setAutoReset(False)
        self.render_dialog.setValue(0)
        self.render_dialog.show()

        self.export_worker = ExportWorker(
            self.video_path, output, self.settings()
        )
        self.export_worker.progress.connect(self.export_progress)
        self.export_worker.completed.connect(self.export_completed)
        self.export_worker.failed.connect(self.export_failed)
        self.export_worker.start()

    def export_progress(self, done, total):
        percent = int(done / max(total, 1) * 100)
        self.render_dialog.setValue(percent)
        self.render_dialog.setLabelText(
            f"Rendering cinematic video...\n"
            f"{percent}% complete\n"
            f"Frames: {done:,} / {total:,}"
        )
        self.statusBar().showMessage(
            f"Rendering: {percent}% ({done:,}/{total:,} frames)"
        )

    def export_completed(self, result):
        self.render_dialog.setValue(100)
        self.render_dialog.close()
        self.export_button.setEnabled(True)
        message = (
            f"Export completed successfully.\n\n"
            f"File: {result['output']}\n"
            f"Frames: {result['frames']:,}\n"
            f"Resolution: {result['resolution']}\n"
            f"Duration: {result['duration']:.2f}s\n"
            f"Rendering time: {result['elapsed']:.1f}s"
        )
        self.statusBar().showMessage("Export completed successfully")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Export Complete")
        box.setText("Export completed successfully.")
        box.setInformativeText(message)
        open_video_button = box.addButton("Open Video", QMessageBox.ActionRole)
        open_folder_button = box.addButton("Open Folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()

        clicked = box.clickedButton()
        output_path = Path(result.get("output", ""))
        if clicked == open_video_button and output_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(output_path)))
        elif clicked == open_folder_button and output_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(output_path.parent)))

    def export_failed(self, error):
        self.render_dialog.close()
        self.export_button.setEnabled(True)
        self.statusBar().showMessage("Export failed")
        QMessageBox.critical(
            self,
            "Rendering Failed",
            f"CineNet could not complete the export.\n\n{error}"
        )


    def show_license_information(self):
        QMessageBox.about(
            self,
            "About CineNet Studio",
            "CineNet Studio\\n\\n"
            "Cinematic video processing and color grading."
        )

    def _require_activation_or_close(self):
        """Compatibility method: activation is not required in this build."""
        return True

    def create_file_menu(self):
        file_menu = self.menuBar().addMenu("&File")

        new_action = QAction("New Project", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self.new_project)
        file_menu.addAction(new_action)

        open_action = QAction("Open Project...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_project)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        save_action = QAction("Save Project", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_project)
        file_menu.addAction(save_action)

        save_as_action = QAction("Save Project As...", self)
        save_as_action.setShortcut("Ctrl+Shift+S")
        save_as_action.triggered.connect(self.save_project_as)
        file_menu.addAction(save_as_action)

        file_menu.addSeparator()

        video_action = QAction("Open Video...", self)
        video_action.triggered.connect(self.open_video)
        file_menu.addAction(video_action)

        close_action = QAction("Close Project", self)
        close_action.triggered.connect(self.new_project)
        file_menu.addAction(close_action)

        help_menu = self.menuBar().addMenu("&Help")
        license_action = QAction("About CineNet Studio...", self)
        license_action.triggered.connect(self.show_license_information)
        help_menu.addAction(license_action)

    def update_project_title(self):
        name = Path(self.project_path).stem if self.project_path else "Untitled"
        self.setWindowTitle(f"{name} - CineNet Studio")

    def project_data(self):
        clips = []
        for clip in self.timeline_model.clips:
            clips.append({
                "path": str(Path(clip.path).resolve()),
                "start_frame": clip.start_frame,
                "end_frame": clip.end_frame,
                "fps": clip.fps,
                "clip_id": clip.clip_id,
            })

        return {
            "format": "CineNetProject",
            "version": 1,
            "project": {
                "name": Path(self.project_path).stem if self.project_path else "Untitled",
                "created_at": self.project_created_at,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            },
            "source": {
                "path": str(Path(self.video_path).resolve()) if hasattr(self, "video_path") else None,
                "total_frames": self.total_frames,
                "fps": self.fps,
            },
            "timeline": {
                "clips": clips,
                "selected_id": self.timeline_model.selected_id,
                "playhead": self.timeline_model.playhead,
            },
            "settings": {
                key: slider.value()
                for key, slider in self.sliders.items()
            },
            "selected_lut": getattr(self, "selected_lut", "None"),
            "preview": {
                "mode": self.preview_canvas.mode,
                "zoom": self.preview_canvas.zoom,
                "pan_x": self.preview_canvas.pan_x,
                "pan_y": self.preview_canvas.pan_y,
                "split_position": self.preview_canvas.split_position,
            },
        }

    def save_project(self):
        if not self.project_path:
            self.save_project_as()
            return

        try:
            data = self.project_data()
            with zipfile.ZipFile(
                self.project_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.writestr(
                    "project.json",
                    json.dumps(data, indent=2, ensure_ascii=False)
                )

            self.update_project_title()
            self.statusBar().showMessage(
                f"Project saved: {Path(self.project_path).name}", 5000
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Save failed", f"Could not save project:\n{exc}"
            )

    def save_project_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save CineNet Project",
            str(Path.home() / "Untitled.cnet"),
            "CineNet Project (*.cnet)"
        )
        if not path:
            return

        if not path.lower().endswith(".cnet"):
            path += ".cnet"

        previous_path = self.project_path
        self.project_path = path
        self.save_project()

        if not Path(path).exists():
            self.project_path = previous_path

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open CineNet Project",
            str(Path.home()),
            "CineNet Project (*.cnet)"
        )
        if not path:
            return

        try:
            with zipfile.ZipFile(path, "r") as archive:
                data = json.loads(archive.read("project.json").decode("utf-8"))

            if data.get("format") != "CineNetProject":
                raise ValueError("This is not a valid CineNet project.")

            if data.get("version") != 1:
                raise ValueError("Unsupported CineNet project version.")

            source_info = data.get("source", {})
            source_path = source_info.get("path")

            if not source_path:
                raise ValueError("The project has no source video.")

            source_path = Path(source_path)

            # Allow the user to relink a video if its original location changed.
            if not source_path.exists():
                relink, _ = QFileDialog.getOpenFileName(
                    self,
                    "Locate Missing Source Video",
                    str(Path(path).parent),
                    "Video files (*.mp4 *.mov *.mkv *.avi)"
                )
                if not relink:
                    return
                source_path = Path(relink)

            new_capture = cv2.VideoCapture(str(source_path))
            if not new_capture.isOpened():
                raise ValueError("CineNet could not open the selected video.")

            if self.is_playing:
                self.stop_playback()

            if self.capture:
                self.capture.release()

            self.capture = new_capture
            self.video_path = str(source_path)
            self.total_frames = int(
                self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30

            timeline = data.get("timeline", {})
            restored_clips = []

            for item in timeline.get("clips", []):
                clip_path = Path(item["path"])
                if not clip_path.exists():
                    clip_path = source_path

                restored_clips.append(TimelineClip(
                    path=str(clip_path),
                    start_frame=int(item["start_frame"]),
                    end_frame=int(item["end_frame"]),
                    fps=float(item["fps"]),
                    clip_id=item.get("clip_id"),
                ))

            self.timeline_model.clips = restored_clips
            self.timeline_model.selected_id = timeline.get("selected_id")
            self.timeline_model.playhead = max(
                0,
                min(
                    int(timeline.get("playhead", 0)),
                    max(0, self.timeline_model.total_frames - 1)
                )
            )
            self.timeline_model.undo_stack.clear()
            self.timeline_model.redo_stack.clear()

            self.timeline_widget.set_fps(self.fps)
            self.timeline_widget.update_content_width()
            self.timeline_widget.update()

            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(
                0, max(0, self.total_frames - 1)
            )

            # Restore editing controls.
            for key, value in data.get("settings", {}).items():
                if key in self.sliders:
                    self.sliders[key].setValue(int(value))

            self.frame_slider.blockSignals(False)

            self.selected_lut = data.get("selected_lut", "None")
            self.reload_luts(selected=self.selected_lut)

            # Restore preview layout and positioning.
            preview = data.get("preview", {})
            self.preview_canvas.mode = preview.get("mode", "processed")
            self.preview_canvas.zoom = max(
                0.05, min(20.0, float(preview.get("zoom", 1.0)))
            )
            self.preview_canvas.pan_x = float(preview.get("pan_x", 0))
            self.preview_canvas.pan_y = float(preview.get("pan_y", 0))
            self.preview_canvas.split_position = max(
                0.02, min(0.98, float(preview.get("split_position", 0.5)))
            )

            self.project_path = path
            self.project_created_at = data.get(
                "project", {}
            ).get("created_at", datetime.now(timezone.utc).isoformat())

            found = self.timeline_model.clip_at(
                self.timeline_model.playhead
            )
            source_frame = (
                found[1].start_frame + self.timeline_model.playhead - found[2]
                if found else 0
            )
            source_frame = max(
                0, min(source_frame, max(0, self.total_frames - 1))
            )

            self.frame_slider.setValue(source_frame)
            self.load_frame(source_frame)
            self.preview_canvas.update()
            self.update_project_title()

            self.statusBar().showMessage(
                f"Project opened: {Path(path).name}", 5000
            )

        except Exception as exc:
            QMessageBox.critical(
                self, "Could not open project", str(exc)
            )

    def new_project(self):
        if self.is_playing:
            self.stop_playback()

        if self.capture:
            self.capture.release()
            self.capture = None

        self.stop_decoder()

        self.current_frame = None
        self.total_frames = 0
        self.fps = 30
        self.project_path = None
        self.project_created_at = datetime.now(timezone.utc).isoformat()

        if hasattr(self, "video_path"):
            del self.video_path

        self.timeline_model.clips = []
        self.timeline_model.selected_id = None
        self.timeline_model.playhead = 0
        self.timeline_model.undo_stack.clear()
        self.timeline_model.redo_stack.clear()

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)

        self.frame_info.setText("No video loaded")
        self.preview_canvas.original = None
        self.preview_canvas.processed = None
        self.preview_canvas.matte = None
        self.preview_canvas.cutout = None
        self.preview_canvas.depth = None
        self.preview_canvas.reset_view()
        self.timeline_widget.update_content_width()
        self.timeline_widget.update()

        self.update_project_title()
        self.statusBar().showMessage("New project created", 4000)

    def open_video(self):
        if self.is_playing:
            self.stop_playback()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", str(Path.home()),
            "Video files (*.mp4 *.mov *.mkv *.avi)"
        )
        if not path:
            return
        if self.capture:
            self.capture.release()
        self.video_path = path
        self.project_path = None
        self.project_created_at = datetime.now(timezone.utc).isoformat()
        self.update_project_title()
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            self.statusBar().showMessage("Could not open video")
            return
        self.total_frames = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30

        # Create the initial non-destructive timeline clip.
        self.timeline_model.load_source(
            path, self.total_frames, self.fps
        )
        self.timeline_widget.set_fps(self.fps)
        self.timeline_widget.update()

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, self.total_frames - 1))
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.load_frame(0)
        self.statusBar().showMessage(f"Loaded: {Path(path).name}")

    def stop_decoder(self):
        decoder = self.playback_decoder
        self.playback_decoder = None
        if decoder is not None:
            decoder.request_stop()
            if decoder.isRunning():
                decoder.wait(1500)

    def toggle_playback(self):
        if not self.capture:
            self.statusBar().showMessage("Open a video before playback")
            return

        if self.is_playing:
            self.stop_playback()
            return

        if self.frame_slider.value() >= self.total_frames - 1:
            self.frame_slider.setValue(0)

        self.stop_decoder()

        self.playback_decoder = PlaybackDecoder(
            self.video_path,
            self.frame_slider.value(),
            capacity=24
        )

        self.cinematic_worker = CinematicPlaybackWorker(
            self.playback_decoder,
            self.settings(),
            scale=0.5
        )
        self.cinematic_worker.frame_ready.connect(
            self.show_cinematic_frame
        )
        self.cinematic_worker.status.connect(
            self.statusBar().showMessage
        )
        self.cinematic_worker.finished.connect(
            self.cinematic_playback_finished
        )

        self.is_playing = True
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

        self.playback_decoder.start()
        self.cinematic_worker.start()

        self.statusBar().showMessage("Starting cinematic playback...")

    def stop_playback(self):
        self.is_playing = False

        worker = self.cinematic_worker
        self.cinematic_worker = None

        if worker is not None:
            worker.request_stop()
            if worker.isRunning():
                worker.wait()

        self.stop_decoder()
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

        if self.current_frame is not None:
            self.request_preview()

        self.statusBar().showMessage("Playback paused")

    def cinematic_playback_finished(self):
        if not self.is_playing:
            return

        self.is_playing = False
        self.stop_decoder()
        self.play_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

        if self.current_frame is not None:
            self.request_preview()

        self.statusBar().showMessage("Cinematic playback finished")

    def show_cinematic_frame(self, index, rendered, original):
        self.current_frame = original
        self.sync_timeline_playhead_from_source(index)

        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(index)
        self.frame_slider.blockSignals(False)

        seconds = index / max(self.fps, 0.001)
        self.frame_info.setText(
            f"Frame {index + 1:,} / {self.total_frames:,}  ·  "
            f"{seconds:.2f}s  ·  {original.shape[1]} × {original.shape[0]}"
        )

        self.preview_canvas.set_frames(original, rendered)

    def playback_tick(self):
        # CinematicPlaybackWorker now owns frame consumption and display.
        return

    def sync_timeline_playhead_from_source(self, source_frame):
        if not hasattr(self, "video_path"):
            return

        source_path = Path(self.video_path).resolve()
        matches = []
        timeline_start = 0

        for clip in self.timeline_model.clips:
            if (
                Path(clip.path).resolve() == source_path
                and clip.start_frame <= source_frame < clip.end_frame
            ):
                timeline_frame = (
                    timeline_start + source_frame - clip.start_frame
                )
                matches.append((clip, timeline_frame))

            timeline_start += clip.duration

        if not matches:
            return

        # Prefer the currently selected clip if the source appears more
        # than once in the timeline.
        selected = next(
            (
                item for item in matches
                if item[0].clip_id == self.timeline_model.selected_id
            ),
            matches[0]
        )

        self.timeline_model.playhead = selected[1]

        if self.timeline_widget is not None:
            self.timeline_widget.update()

    def seek_source_frame(self, index):
        if self.total_frames <= 0:
            return

        index = max(0, min(int(index), self.total_frames - 1))

        if self.frame_slider.value() == index:
            self.load_frame(index)
        else:
            self.frame_slider.setValue(index)

    def seek_frame(self, index):
        self.load_frame(index)

    def load_frame(self, index):
        if not self.capture:
            return

        self.sync_timeline_playhead_from_source(index)

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if not ok:
            return
        self.current_frame = frame
        self.refresh_lut_thumbnails(force=False)
        seconds = index / self.fps
        self.frame_info.setText(
            f"Frame {index + 1:,} / {self.total_frames:,}     "
            f"{seconds:0.2f}s     {frame.shape[1]} Ã— {frame.shape[0]}"
        )
        if self.is_playing:
            self.show_raw_frame(frame)
        else:
            self.schedule_preview(120)

    def show_raw_frame(self, frame):
        self.preview_canvas.set_frames(frame, frame)

    def on_preview_quality_changed(self):
        value = self.preview_quality.currentData()
        if value is not None:
            self.preview_max_dim = int(value)
        self.schedule_preview(50)

    def schedule_preview(self, delay=None):
        if self.current_frame is None:
            return
        self.preview_timer.start(self.preview_delay_ms if delay is None else int(delay))

    def request_preview(self):
        if self.current_frame is not None:
            self.preview_timer.stop()
            self.worker.preview(self.current_frame, self.settings())

    @Slot(object)
    def show_preview(self, result):
        if isinstance(result, dict):
            self.preview_canvas.set_frames(
                self.current_frame,
                result.get("rendered"),
                result.get("matte"),
                result.get("cutout"),
                result.get("depth"),
            )
        else:
            self.preview_canvas.set_frames(self.current_frame, result)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.preview_canvas.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.toggle_playback()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        self.play_timer.stop()
        self.is_playing = False
        self.stop_decoder()
        self.play_timer.stop()
        if self.capture:
            self.capture.release()
        if hasattr(self, "preview_timer"):
            self.preview_timer.stop()
        if hasattr(self, "worker") and self.worker.isRunning():
            self.worker.stop()
            self.worker.quit()
            self.worker.wait(2000)
        event.accept()


if __name__ == "__main__":
    import ctypes

    # Give Windows a consistent application identity for taskbar grouping.
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "CineNet.Studio.Desktop.1"
        )
    except Exception:
        pass

    app = QApplication(sys.argv)

    assets_dir = Path(__file__).resolve().parent / "assets"
    icon_path = assets_dir / "cinenet.ico"

    if icon_path.exists():
        app_icon = QIcon(str(icon_path))
        app.setWindowIcon(app_icon)

    window = CineNetStudio()

    if icon_path.exists():
        window.setWindowIcon(app_icon)

    window.show()
    sys.exit(app.exec())

