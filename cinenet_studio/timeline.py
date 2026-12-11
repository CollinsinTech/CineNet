from dataclasses import dataclass, replace
from uuid import uuid4

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QFont
from PySide6.QtWidgets import QWidget


@dataclass
class TimelineClip:
    path: str
    start_frame: int
    end_frame: int
    fps: float
    clip_id: str = None

    def __post_init__(self):
        if self.clip_id is None:
            self.clip_id = str(uuid4())

    @property
    def duration(self):
        return max(0, self.end_frame - self.start_frame)

    def copy(self):
        return replace(self, clip_id=str(uuid4()))


class TimelineModel:
    def __init__(self):
        self.clips = []
        self.selected_id = None
        self.playhead = 0
        self.undo_stack = []
        self.redo_stack = []

    @property
    def total_frames(self):
        return sum(clip.duration for clip in self.clips)

    def snapshot(self):
        return (
            [replace(c) for c in self.clips],
            self.selected_id,
            self.playhead
        )

    def save_history(self):
        self.undo_stack.append(self.snapshot())
        if len(self.undo_stack) > 100:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def restore(self, state):
        clips, selected_id, playhead = state
        self.clips = [replace(c) for c in clips]
        self.selected_id = selected_id
        self.playhead = min(playhead, max(0, self.total_frames))

    def undo(self):
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.snapshot())
        self.restore(self.undo_stack.pop())
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.snapshot())
        self.restore(self.redo_stack.pop())
        return True

    def load_source(self, path, total_frames, fps):
        self.save_history()
        self.clips = [
            TimelineClip(path, 0, int(total_frames), float(fps))
        ]
        self.selected_id = self.clips[0].clip_id
        self.playhead = 0

    def selected_clip(self):
        return next(
            (c for c in self.clips if c.clip_id == self.selected_id),
            None
        )

    def clip_at(self, timeline_frame):
        position = 0
        for index, clip in enumerate(self.clips):
            end = position + clip.duration
            if position <= timeline_frame < end:
                return index, clip, position
            position = end
        return None

    def select_at(self, timeline_frame):
        found = self.clip_at(timeline_frame)
        self.selected_id = found[1].clip_id if found else None
        return found

    def split_at_playhead(self):
        found = self.clip_at(self.playhead)
        if not found:
            return False

        index, clip, timeline_start = found
        source_split = clip.start_frame + self.playhead - timeline_start

        if source_split <= clip.start_frame or source_split >= clip.end_frame:
            return False

        self.save_history()
        left = replace(clip, end_frame=source_split)
        right = replace(
            clip,
            start_frame=source_split,
            clip_id=str(uuid4())
        )
        self.clips[index:index + 1] = [left, right]
        self.selected_id = right.clip_id
        return True

    def delete_selected(self):
        index = next(
            (i for i, c in enumerate(self.clips)
             if c.clip_id == self.selected_id),
            None
        )
        if index is None:
            return False

        self.save_history()
        self.clips.pop(index)

        if self.clips:
            self.selected_id = self.clips[min(index, len(self.clips)-1)].clip_id
        else:
            self.selected_id = None

        self.playhead = min(self.playhead, max(0, self.total_frames - 1))
        return True

    def duplicate_selected(self):
        index = next(
            (i for i, c in enumerate(self.clips)
             if c.clip_id == self.selected_id),
            None
        )
        if index is None:
            return False

        self.save_history()
        duplicate = self.clips[index].copy()
        self.clips.insert(index + 1, duplicate)
        self.selected_id = duplicate.clip_id
        return True

    def move_selected(self, offset):
        index = next(
            (i for i, c in enumerate(self.clips)
             if c.clip_id == self.selected_id),
            None
        )
        if index is None:
            return False

        target = max(0, min(len(self.clips) - 1, index + offset))
        if target == index:
            return False

        self.save_history()
        clip = self.clips.pop(index)
        self.clips.insert(target, clip)
        return True

    def trim_selected(self, new_start=None, new_end=None):
        clip = self.selected_clip()
        if clip is None:
            return False

        start = clip.start_frame if new_start is None else int(new_start)
        end = clip.end_frame if new_end is None else int(new_end)

        if start < clip.start_frame or end > clip.end_frame:
            return False

        if end <= start:
            return False

        if start == clip.start_frame and end == clip.end_frame:
            return False

        self.save_history()
        clip.start_frame = start
        clip.end_frame = end
        self.playhead = min(self.playhead, max(0, self.total_frames - 1))
        return True


class TimelineWidget(QWidget):
    seekRequested = Signal(int)
    selectionChanged = Signal(str)

    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.model = model
        self.pixels_per_second = 80.0
        self.fps = 30.0
        self.setMinimumHeight(150)
        self.setMouseTracking(True)

    def update_content_width(self):
        left = 112
        duration = self.model.total_frames / max(0.001, self.fps)
        content_width = left + int(duration * self.pixels_per_second) + 100
        self.setMinimumWidth(max(900, content_width))
        self.setMinimumHeight(140)

    def set_fps(self, fps):
        self.fps = max(0.001, float(fps))
        self.update_content_width()
        self.update()

    def set_zoom(self, value):
        self.pixels_per_second = max(15.0, min(400.0, float(value)))
        self.update_content_width()
        self.update()

    def frame_from_x(self, x):
        seconds = max(0, x - 112) / self.pixels_per_second
        return int(seconds * self.fps)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        width = self.width()
        height = self.height()
        left = 112
        ruler_height = 34
        scale = self.pixels_per_second
        fps = max(0.001, self.fps)
        total_seconds = self.model.total_frames / fps

        painter.fillRect(self.rect(), QColor("#101419"))
        painter.fillRect(0, 0, width, ruler_height, QColor("#171d25"))
        painter.fillRect(0, 0, left, height, QColor("#141a22"))

        painter.setPen(QPen(QColor("#2c3440"), 1))
        painter.drawLine(left, 0, left, height)
        painter.drawLine(0, ruler_height, width, ruler_height)

        visible_seconds = max(1, (width - left) / scale)
        interval = 1
        if visible_seconds > 45:
            interval = 5
        if visible_seconds > 150:
            interval = 10
        if visible_seconds > 360:
            interval = 30
        if visible_seconds > 900:
            interval = 60

        painter.setFont(QFont("Segoe UI", 8))
        for second in range(0, int(total_seconds) + interval + 1, interval):
            x = int(left + second * scale)
            if x > width:
                break
            painter.setPen(QPen(QColor("#303946"), 1))
            painter.drawLine(x, ruler_height, x, height)
            painter.drawLine(x, 0, x, 9)
            painter.setPen(QColor("#aab5c4"))
            painter.drawText(x + 5, 24, f"{second // 60:02d}:{second % 60:02d}")

        video_y, video_h = 42, 82

        painter.fillRect(left, video_y, width - left, video_h, QColor("#171e28"))
        painter.setPen(QPen(QColor("#293341"), 1))
        painter.drawLine(0, 132, width, 132)

        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.setPen(QColor("#d7e0ec"))
        painter.drawText(14, 77, "V1")
        painter.setPen(QColor("#73b9ff"))
        painter.drawText(42, 77, "VIDEO")

        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(QColor("#7f8b9b"))
        painter.drawText(14, 94, "TRACK 01")

        position = 0
        for clip in self.model.clips:
            duration = clip.duration
            x = int(left + position / fps * scale)
            clip_width = max(5, int(duration / fps * scale))
            selected = clip.clip_id == self.model.selected_id

            fill = QColor("#174d70") if selected else QColor("#263b50")
            border = QColor("#58c7ff") if selected else QColor("#3b607d")

            painter.setPen(QPen(border, 2 if selected else 1))
            painter.setBrush(fill)
            painter.drawRoundedRect(x, video_y + 4, clip_width, video_h - 8, 6, 6)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#45b8ef") if selected else QColor("#477da4"))
            painter.drawRoundedRect(x + 2, video_y + 6, max(2, clip_width - 4), 4, 2, 2)

            if clip_width > 48:
                name = clip.path.replace("\\", "/").split("/")[-1]
                painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                painter.setPen(QColor("#f1f6fc"))
                painter.drawText(
                    x + 9, video_y + 31, max(0, clip_width - 18), 18,
                    Qt.AlignLeft | Qt.AlignVCenter, name
                )

                painter.setFont(QFont("Segoe UI", 7))
                painter.setPen(QColor("#c0d5e7"))
                painter.drawText(
                    x + 9, video_y + 51, max(0, clip_width - 18), 13,
                    Qt.AlignLeft | Qt.AlignVCenter,
                    f"{duration / fps:.2f} sec"
                )

            position += duration

        playhead_x = int(left + self.model.playhead / fps * scale)
        painter.setPen(QPen(QColor("#ff626d"), 2))
        painter.drawLine(playhead_x, 7, playhead_x, height)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#ff626d"))
        painter.drawRoundedRect(playhead_x - 6, 3, 12, 13, 3, 3)

        painter.end()

    def _seek_from_position(self, x):
        frame = min(
            self.frame_from_x(x),
            max(0, self.model.total_frames - 1)
        )
        self.model.playhead = frame
        self.model.select_at(frame)
        self.selectionChanged.emit(self.model.selected_id or "")
        self.seekRequested.emit(frame)
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.scrubbing = True
        self._seek_from_position(event.position().x())

    def mouseMoveEvent(self, event):
        if getattr(self, "scrubbing", False) and (event.buttons() & Qt.LeftButton):
            self._seek_from_position(event.position().x())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.scrubbing = False

