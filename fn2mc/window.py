"""PySide6 desktop editor and cancellable background processing."""

from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import warnings

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QFont, QFontDatabase, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)
from scipy.spatial.transform import Rotation

from .bootstrap import BASE
from .capture import Cancelled, CaptureSettings
from .editor import TimelineEditor
from .formats import export, import_clip
from .pipeline import process
from .preview import PlayerViewport, VideoViewport, qimage
from .retarget import MotionSettings
from .rig import BEND_PIVOT, BONES, neutral_clip
from .video import VIDEO_EXTENSIONS, FrameViewer, video_info

THEME = """
QWidget { background:#151618; color:#ecedf0; font-size:13px; }
QLabel[role="title"] { font-size:25px; font-weight:700; }
QLabel[role="heading"] { color:#e9ecee; font-size:14px; font-weight:600; }
QLabel[role="muted"] { color:#afb3be; }
QFrame#toolbar, QFrame#timeline, QTabWidget::pane { background:#1b1c1f; border:1px solid #34363c; border-radius:7px; }
QFrame#toolbar QLabel, QFrame#timeline QLabel { background:transparent; }
QPushButton, QComboBox, QDoubleSpinBox { border:1px solid #454951; background:#24262a; border-radius:5px; min-height:29px; padding:0 9px; }
QPushButton:hover, QComboBox:hover, QDoubleSpinBox:hover { border-color:#828895; background:#2c2f35; }
QPushButton:focus, QComboBox:focus, QDoubleSpinBox:focus, QCheckBox:focus { border:1px solid #80e5aa; }
QPushButton:pressed { background:#353941; }
QPushButton[primary="true"] { background:#8ce8af; color:#12221a; border-color:#8ce8af; font-weight:700; padding:0 15px; }
QPushButton[primary="true"]:hover { background:#a4f0bf; color:#132318; border-color:#a4f0bf; }
QPushButton:disabled, QPushButton[primary="true"]:disabled, QComboBox:disabled, QDoubleSpinBox:disabled { color:#9499a3; background:#24262a; border-color:#383b42; }
QTabBar::tab { background:#202226; color:#b7bcc5; border:1px solid #34363c; padding:9px 16px; margin-right:2px; border-top-left-radius:5px; border-top-right-radius:5px; }
QTabBar::tab:selected { background:#26292d; color:#9bf0b9; border-bottom:2px solid #86e5ab; }
QCheckBox { spacing:8px; min-height:27px; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid #787e87; border-radius:3px; background:#202227; }
QCheckBox::indicator:checked { background:#86e5ab; border:1px solid #86e5ab; image:url(:/qt-project.org/styles/commonstyle/images/standardbutton-apply-16.png); }
QProgressBar { background:#292c31; border:0; border-radius:3px; max-height:5px; }
QProgressBar::chunk { background:#8ce8af; border-radius:3px; }
QSlider::groove:horizontal { height:4px; background:#424650; }
QSlider::handle:horizontal { background:#8ce8af; border:1px solid #1c241e; width:12px; margin:-5px 0; border-radius:5px; }
QSlider::handle:horizontal:disabled { background:#777b86; }
QListWidget { background:#17181b; border:1px solid #3b3e45; border-radius:5px; padding:3px; }
QListWidget::item { padding:5px; }
QListWidget::item:selected { background:#284337; }
QScrollArea { border:0; }
QSplitter::handle { background:#151618; }
QStatusBar { border-top:1px solid #34363c; }
"""

NAMES = ("Body and root", "Torso", "Head", "Left arm", "Right arm", "Left leg", "Right leg")


def label(text, role=None):
    result = QLabel(text)
    if role:
        result.setProperty("role", role)
    return result


def button(text, slot, primary=False):
    result = QPushButton(text)
    result.setProperty("primary", primary)
    result.setCursor(Qt.CursorShape.PointingHandCursor)
    result.clicked.connect(slot)
    return result


def check(text, selected, slot=None):
    result = QCheckBox(text)
    result.setChecked(selected)
    if slot:
        result.toggled.connect(slot)
    return result


def options(items, current=None):
    result = QComboBox()
    result.addItems(items)
    if current:
        result.setCurrentText(current)
    return result


def spin(low, high, value, step=.1, digits=2, suffix=""):
    result = QDoubleSpinBox()
    result.setRange(low, high)
    result.setDecimals(digits)
    result.setSingleStep(step)
    result.setValue(value)
    result.setSuffix(suffix)
    return result


def row(*widgets, stretch=False):
    layout = QHBoxLayout()
    layout.setSpacing(8)
    for widget in widgets:
        layout.addWidget(widget)
    if stretch:
        layout.addStretch()
    return layout


def vertical(widget, margin=0):
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(8)
    return layout


def section(layout, name):
    title = label(name, "heading")
    title.setContentsMargins(0, 8, 0, 1)
    layout.addWidget(title)
    form = QFormLayout()
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setHorizontalSpacing(9)
    form.setVerticalSpacing(6)
    layout.addLayout(form)
    return form


class Worker(QThread):
    progress = Signal(float, str)

    def __init__(self, job, parent):
        super().__init__(parent)
        self.job = job
        self.cancelled = Event()
        self.result = None
        self.error = None

    def check_cancel(self):
        if self.cancelled.is_set():
            raise Cancelled()

    def run(self):
        try:
            self.result = self.job(self.progress.emit, self.check_cancel)
        except Exception as error:
            self.error = error


class Markers(QWidget):
    jump = Signal(float)

    def __init__(self):
        super().__init__()
        self.duration = 1.
        self.warnings = ()
        self.keys = ()
        self.trim = None
        self.setFixedHeight(13)
        self.setAccessibleName("Timeline ranges and review markers")
        self.setToolTip("Orange marks flag tracking issues. Green marks indicate manual keys.")

    def paintEvent(self, event):
        pen = QPainter(self)
        width = max(1, self.width() - 14)
        pen.setPen(Qt.PenStyle.NoPen)
        pen.setBrush(QColor("#32363d"))
        pen.drawRoundedRect(QRectF(7, 5, width, 4), 2, 2)
        if self.trim is not None:
            a, b = self.trim
            pen.setBrush(QColor("#527f65"))
            pen.drawRoundedRect(QRectF(7 + a/self.duration*width, 5, (b-a)/self.duration*width, 4), 2, 2)
        for points, color in ((self.keys, "#8ce8af"), (self.warnings, "#f9ad7a")):
            pen.setPen(QPen(QColor(color), 2))
            for time in points:
                x = round(7 + time/self.duration*width)
                pen.drawLine(x, 1, x, 12)

    def mousePressEvent(self, event):
        fraction = np.clip((event.position().x()-7) / max(1, self.width()-14), 0, 1)
        self.jump.emit(float(fraction * self.duration))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("fn2mc | Video to Emotecraft")
        self.setMinimumSize(950, 570)
        self.resize(1340, 820)
        self.setAcceptDrops(True)
        self.info = self.viewer = self.track = self.editor = self.result = self.job = None
        self.saved_clip = None
        self.track_key = self.anchor = self.job_callback = None
        self.mode = "Source"
        self.source_pos = self.animation_pos = 0.
        self.clip_source_origin = None
        self.playing = False
        self.close_after_job = False
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(.65)
        self.audio = QMediaPlayer(self)
        self.audio.setAudioOutput(self.audio_output)
        # Timestamped PyAV frames are rendered separately to keep seeking and overlays exact.
        self.clock = QTimer(self)
        self.clock.setInterval(24)
        self.clock.timeout.connect(self.play_tick)
        self.build()
        self.refresh()

    def build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = vertical(root, 14)
        toolbar = QFrame(objectName="toolbar")
        top = QHBoxLayout(toolbar)
        top.setContentsMargins(12, 7, 8, 7)
        top.addWidget(label("fn2mc", "title"))
        top.addSpacing(12)
        top.addWidget(label("Video to Emotecraft", "muted"))
        top.addStretch()
        self.open_button = button("Open video", self.pick_video)
        self.import_button = button("Open emote", self.pick_emote)
        self.generate_button = button("Generate animation", self.generate, True)
        self.cancel_button = button("Cancel", self.cancel)
        self.export_button = button("Export…", self.save)
        for item in (self.open_button, self.import_button, self.generate_button, self.cancel_button, self.export_button):
            top.addWidget(item)
        layout.addWidget(toolbar)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("Processing progress")
        self.progress.hide()
        layout.addWidget(self.progress)

        self.video = VideoViewport()
        self.video.open_requested.connect(self.pick_video)
        self.video.seek_subject.connect(self.set_anchor)
        self.player = PlayerViewport()
        self.source_label = label("Open an MP4, MOV, AVI, MKV or WebM", "muted")
        self.source_label.setWordWrap(True)
        self.result_label = label("Generate an animation or open an emote", "muted")
        self.result_label.setWordWrap(True)
        self.source_play = button("Play source", partial(self.toggle_play, "Source"))
        self.animation_play = button("Play animation", partial(self.toggle_play, "Animation"))
        subject_button = QPushButton("Video options")
        subject_button.setCursor(Qt.CursorShape.PointingHandCursor)
        subject_menu = QMenu(subject_button)
        self.source_start = subject_menu.addAction("Go to first trim frame")
        self.source_start.triggered.connect(self.goto_trim_start)
        self.auto_subject = subject_menu.addAction("Select automatically")
        self.auto_subject.triggered.connect(self.clear_anchor)
        self.pose_overlay = subject_menu.addAction("Show pose overlay")
        self.pose_overlay.setCheckable(True)
        self.pose_overlay.setChecked(True)
        self.pose_overlay.toggled.connect(self.show_overlay)
        source_audio = subject_menu.addAction("Mute source audio")
        source_audio.setCheckable(True)
        source_audio.toggled.connect(self.audio_output.setMuted)
        subject_button.setMenu(subject_menu)
        self.camera = options(["Orbit", "Front", "Side", "Back"])
        self.camera.currentTextChanged.connect(self.player.view)
        display_button = QPushButton("Display")
        display_button.setCursor(Qt.CursorShape.PointingHandCursor)
        display_menu = QMenu(display_button)
        for title, field in (("Show skeleton", "skeleton"), ("Show joint axes", "axes"), ("Show bends", "bending")):
            toggle = display_menu.addAction(title)
            toggle.setCheckable(True)
            toggle.setChecked(getattr(self.player, field))
            toggle.toggled.connect(lambda on, name=field: self.display_option(name, on))
        display_menu.addSeparator()
        display_menu.addAction("Load skin…", self.skin)
        display_button.setMenu(display_menu)
        source_panel = self.panel("Source video", self.source_label, self.video,
                                  row(self.source_play, subject_button, stretch=True))
        player_panel = self.panel("Minecraft preview", self.result_label, self.player,
                                  row(self.animation_play, self.camera, display_button, stretch=True))
        self.inspector = QTabWidget()
        self.inspector.addTab(self.settings_panel(), "Settings")
        self.inspector.addTab(self.keys_panel(), "Keyframes")
        self.inspector.setMinimumWidth(281)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        for widget in (source_panel, player_panel, self.inspector):
            splitter.addWidget(widget)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([460, 530, 285])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 1)
        layout.addWidget(splitter, 1)

        timeline = QFrame(objectName="timeline")
        timeline_panel = vertical(timeline, 8)
        self.selector = options(["Source", "Animation"])
        self.selector.setAccessibleName("Timeline source")
        self.selector.currentTextChanged.connect(self.select_mode)
        self.play_button = button("Play", lambda: self.toggle_play(self.mode))
        self.back_frame = button("Previous frame", lambda: self.step(-1))
        self.next_frame = button("Next frame", lambda: self.step(1))
        self.play_speed = options(["0.25×", "0.5×", "1×", "1.5×", "2×"], "1×")
        self.play_speed.setAccessibleName("Preview playback speed")
        self.time_label = label("0.000 / 0.000 s", "muted")
        timeline_panel.addLayout(row(self.selector, self.play_button, self.back_frame, self.next_frame,
                                     self.play_speed, self.time_label, stretch=True))
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName("Timeline playhead")
        self.timeline.setMaximum(0)
        self.timeline.valueChanged.connect(lambda value: self.seek(value / 1000))
        self.markers = Markers()
        self.markers.jump.connect(self.seek)
        timeline_panel.addWidget(self.timeline)
        timeline_panel.addWidget(self.markers)
        self.trim_start = spin(0, 0, 0, .1, 3, " s")
        self.trim_end = spin(0, 0, 0, .1, 3, " s")
        self.trim_start.setAccessibleName("Trim start")
        self.trim_end.setAccessibleName("Trim end")
        self.trim_start.valueChanged.connect(self.trim_changed)
        self.trim_end.valueChanged.connect(self.trim_changed)
        self.set_start = button("Set start here", lambda: self.trim_start.setValue(self.position))
        self.set_end = button("Set end here", lambda: self.trim_end.setValue(self.position))
        self.active_trim = button("Trim animation", self.trim_animation)
        timeline_panel.addLayout(row(label("Trim"), self.trim_start, self.trim_end,
                                     self.set_start, self.set_end, self.active_trim, stretch=True))
        layout.addWidget(timeline)
        for key, handler in (("Ctrl+O", self.pick_video), ("Ctrl+E", self.save), ("K", lambda: self.toggle_play(self.mode)),
                             ("Alt+Left", lambda: self.step(-1)), ("Alt+Right", lambda: self.step(1)),
                             ("Ctrl+Z", lambda: self.history("undo")), ("Ctrl+Y", lambda: self.history("redo"))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(handler)

    @staticmethod
    def panel(title, status, viewer, commands):
        panel = QWidget()
        layout = vertical(panel)
        layout.addWidget(label(title, "heading"))
        layout.addWidget(status)
        layout.addWidget(viewer, 1)
        layout.addLayout(commands)
        return panel

    @staticmethod
    def scrolling_tab():
        body = QWidget()
        layout = vertical(body, 9)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        return scroll, layout

    def settings_panel(self):
        tab, layout = self.scrolling_tab()
        source = section(layout, "Pose capture")
        self.model = options(["Heavy", "Full", "Lite"])
        self.compute = options(["Auto", "CPU", "GPU"])
        self.compute.setToolTip("GPU requires the verified WSL2 backend on Windows. Auto can fall back to CPU.")
        self.capture_fps = options(["Native", "15", "20", "30", "60"], "30")
        self.people = options(["1", "2", "3", "4"], "3")
        self.low_memory = check("Lower decode resolution", False)
        for name, widget in (("MediaPipe model", self.model), ("Device", self.compute), ("Processing FPS", self.capture_fps),
                             ("People to detect", self.people)):
            source.addRow(name, widget)
        source.addRow(self.low_memory)
        motion = section(layout, "Retargeting")
        self.motion_controls = {}
        defaults = asdict(MotionSettings())
        fields = {"position_smoothing": "Position filter", "rotation_smoothing": "Rotation filter",
                  "intensity": "Motion intensity", "constraints": "Joint limits", "foot_lock": "Lock planted feet",
                  "root_motion": "Estimate root motion", "ground": "Correct ground penetration",
                  "elbows": "Bend elbows", "knees": "Bend knees", "camera_stabilization": "Stabilize camera motion"}
        for key, name in fields.items():
            if isinstance(defaults[key], bool):
                control = check(name, defaults[key])
                motion.addRow(control)
            else:
                control = spin(0 if key != "intensity" else .25, 1 if key != "intensity" else 1.75, defaults[key], .05)
                motion.addRow(name, control)
            self.motion_controls[key] = control
        self.apply_button = button("Apply retargeting", self.apply_motion)
        motion.addRow(self.apply_button)

        output = section(layout, "Export")
        self.extension = options(["Native .emotecraft", "Legacy .json"])
        self.export_speed = spin(.05, 8, 1, .1, suffix="×")
        self.export_step = spin(1, 20, 1, 1, 0)
        self.export_step.setToolTip("A step of 1 samples every Minecraft tick before optional key reduction.")
        self.optimize = check("Reduce keyframes", True)
        self.tolerance = spin(.05, 15, .5, .1, suffix="°")
        self.loop = check("Loop", False)
        self.transition = spin(0, 2, 0, .05, suffix=" s")
        self.preview_export = button("Preview export", self.bake_preview)
        for name, widget in (("Format", self.extension), ("Animation speed", self.export_speed), ("Tick step", self.export_step),
                             ("", self.optimize), ("Error tolerance", self.tolerance), ("", self.loop),
                             ("Transition", self.transition), ("", self.preview_export)):
            output.addRow(name, widget)
        self.optimize.toggled.connect(self.tolerance.setEnabled)
        layout.addStretch()
        return tab

    def keys_panel(self):
        tab, layout = self.scrolling_tab()
        key = section(layout, "Local transform")
        self.bone = options(NAMES)
        self.bone.currentIndexChanged.connect(self.load_key)
        self.angles = [spin(-360, 360, 0, 1, 2, "°") for _ in range(3)]
        self.bend = spin(-179.9, 179.9, 0, 1, 2, "°")
        key.addRow("Bone", self.bone)
        for name, control in zip(("Pitch", "Yaw", "Roll", "Bend"), [*self.angles, self.bend]):
            key.addRow(name, control)
        self.key_insert = button("Set keyframe", self.insert_key)
        self.key_remove = button("Delete keyframe", self.delete_key)
        self.undo_button = button("Undo", lambda: self.history("undo"))
        self.redo_button = button("Redo", lambda: self.history("redo"))
        layout.addLayout(row(self.key_insert, self.key_remove))
        layout.addLayout(row(self.undo_button, self.redo_button))
        layout.addWidget(label("Tracking review", "heading"))
        self.issues = QListWidget()
        self.issues.setMinimumHeight(109)
        self.issues.setAccessibleName("Tracking review markers")
        self.issues.setWordWrap(True)
        self.issues.itemActivated.connect(lambda item: self.jump_issue(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.issues, 1)
        return tab

    @property
    def position(self):
        return self.source_pos if self.mode == "Source" else self.animation_pos

    @property
    def duration(self):
        return (self.info.duration if self.info else 0) if self.mode == "Source" else (self.result.duration if self.result else 0)

    def refresh(self):
        busy = self.job is not None
        ready = self.result is not None
        source = self.info is not None
        self.open_button.setEnabled(not busy)
        self.import_button.setEnabled(not busy)
        self.generate_button.setEnabled(source and not busy)
        self.cancel_button.setVisible(busy and self.job_callback == self.capture_done)
        self.apply_button.setEnabled(self.track is not None and not busy)
        self.export_button.setEnabled(ready and not busy)
        self.preview_export.setEnabled(ready and not busy)
        self.animation_play.setEnabled(ready)
        self.source_play.setEnabled(source)
        self.source_start.setEnabled(source and not busy)
        self.auto_subject.setEnabled(source and not busy and self.anchor is not None)
        for item in (self.play_button, self.back_frame, self.next_frame, self.timeline):
            item.setEnabled(self.duration > 0)
        self.active_trim.setVisible(self.mode == "Animation")
        for item in (self.trim_start, self.trim_end, self.set_start, self.set_end, self.active_trim):
            item.setEnabled(self.duration > 0 and not busy)
        editable = ready and not busy and self.mode == "Animation" and self.result is self.editor.clip
        for item in (self.bone, *self.angles, self.key_insert, self.key_remove):
            item.setEnabled(editable)
        self.bend.setEnabled(editable and self.bone.currentIndex() in BEND_PIVOT)
        self.undo_button.setEnabled(bool(editable and self.editor.undo_stack))
        self.redo_button.setEnabled(bool(editable and self.editor.redo_stack))

    def show_overlay(self, on):
        self.video.overlay = on
        self.video.update()

    def display_option(self, name, enabled):
        setattr(self.player, name, enabled)
        self.player.update()

    def error(self, message):
        self.statusBar().showMessage(str(message).splitlines()[0])
        QMessageBox.warning(self, "fn2mc", str(message))

    def can_replace_edits(self):
        if not self.editor or not self.editor.undo_stack or self.editor.clip is self.saved_clip:
            return True
        answer = QMessageBox.question(self, "Discard edits?", "This will discard the current unsaved keyframe edits. Continue?")
        return answer == QMessageBox.StandardButton.Yes

    def pick_video(self):
        if self.job:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open source video", "", "Videos (*.mp4 *.mov *.avi *.mkv *.webm)")
        if path:
            self.open_video(path)

    def open_video(self, path):
        try:
            info = video_info(path)
        except (OSError, ValueError) as error:
            self.error(error)
            return
        if not self.can_replace_edits():
            return
        self.pause()
        if self.viewer:
            self.viewer.close()
        self.info = info
        self.viewer = FrameViewer(info)
        self.audio.setSource(QUrl.fromLocalFile(str(info.path)))
        self.track = self.editor = self.result = self.track_key = self.clip_source_origin = None
        self.source_trim = (0., info.duration)
        self.anchor = self.video.anchor = None
        self.source_label.setText(f"{info.path.name} · {info.width}×{info.height} · {info.fps:g} FPS")
        self.result_label.setText("Generate an animation from the source video")
        self.source_pos = self.animation_pos = 0.
        self.set_mode("Source", force=True)
        self.player.pose = neutral_clip().sample(0)
        self.player.update()
        self.issues.clear()
        self.refresh()

    def pick_emote(self):
        if self.job:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open emote", "", "Emotecraft animation (*.emotecraft *.json)")
        if path:
            self.open_emote(path)

    def open_emote(self, path):
        if not self.can_replace_edits():
            return
        self.start_job(lambda progress, _: self.read_emote(path, progress),
                       lambda result: self.emote_ready(result, Path(path).name))

    @staticmethod
    def read_emote(path, progress):
        progress(.2, "Reading with the official Emotecraft loader…")
        return import_clip(path)

    def emote_ready(self, result, name):
        clip, meta = result
        self.install_clip(clip, None, f"{name} · {meta['ticks']:g} ticks · official playback")
        self.loop.setChecked(clip.loop)

    def dragEnterEvent(self, event):
        if self.job is None and any(Path(url.toLocalFile()).suffix.lower() in VIDEO_EXTENSIONS | {".emotecraft", ".json"}
                                    for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.job:
            return
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                self.open_video(path)
                break
            if path.suffix.lower() in {".emotecraft", ".json"}:
                self.open_emote(path)
                break

    def skin(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Minecraft skin", "", "PNG skins (*.png)")
        if path:
            try:
                self.player.set_skin(path)
            except ValueError as error:
                self.error(error)

    def set_anchor(self, x, y):
        if self.job or not self.info:
            return
        if self.mode != "Source" or abs(self.source_pos - self.trim_start.value()) > max(.045, 2/self.info.fps):
            self.goto_trim_start()
            self.statusBar().showMessage("Click the subject’s torso at the first trim frame.")
            return
        self.anchor = (x, y)
        self.update_scene()
        self.refresh()
        self.statusBar().showMessage("Subject selected at trim start.")

    def clear_anchor(self):
        self.anchor = None
        self.update_scene()
        self.refresh()
        self.statusBar().showMessage("The first visible subject with the largest torso will be selected.")

    def set_mode(self, mode, force=False):
        if mode != self.mode or force:
            self.pause()
            self.mode = mode
            blocked = self.selector.blockSignals(True)
            self.selector.setCurrentText(mode)
            self.selector.blockSignals(blocked)
            self.timeline.blockSignals(True)
            self.timeline.setMaximum(round(self.duration * 1000))
            self.timeline.blockSignals(False)
            for limit, value in ((self.trim_start, 0.), (self.trim_end, self.duration)):
                limit.blockSignals(True)
                limit.setMaximum(self.duration)
                limit.setValue(value)
                limit.blockSignals(False)
            # Source and animation have independent trim selections.
            if mode == "Source" and hasattr(self, "source_trim"):
                self.trim_start.blockSignals(True)
                self.trim_end.blockSignals(True)
                self.trim_start.setValue(self.source_trim[0])
                self.trim_end.setValue(self.source_trim[1])
                self.trim_start.blockSignals(False)
                self.trim_end.blockSignals(False)
            self.update_markers()
            self.seek(self.position)
        self.refresh()

    def select_mode(self, mode):
        self.set_mode(mode)

    def trim_changed(self):
        if self.mode == "Source":
            self.source_trim = self.trim_start.value(), self.trim_end.value()
            if self.sender() is self.trim_start:
                self.anchor = None
                self.video.anchor = None
                self.video.update()
                self.refresh()
        self.update_markers()

    def update_markers(self):
        self.markers.duration = max(.001, self.duration)
        self.markers.trim = (self.trim_start.value(), self.trim_end.value()) if self.trim_start.value() <= self.trim_end.value() else None
        if self.mode == "Animation" and self.result:
            self.markers.warnings = tuple(time for time, _ in self.result.warnings)
            self.markers.keys = tuple(time for (time, bone), value in self.editor.state[1].items() if value is not None)
        elif self.mode == "Source" and self.track is not None:
            self.markers.warnings = tuple(self.track.times[self.track.cuts])
            self.markers.keys = ()
        else:
            self.markers.warnings = self.markers.keys = ()
        self.markers.update()

    def seek_source(self, time):
        self.set_mode("Source")
        self.seek(time)

    def goto_trim_start(self):
        if self.info:
            self.seek_source(self.source_trim[0])

    def seek(self, time, sync_audio=True):
        time = float(np.clip(time, 0., self.duration))
        if self.mode == "Source":
            self.source_pos = time
            if sync_audio:
                self.audio.setPosition(round(time * 1000))
            if self.result and self.clip_source_origin is not None:
                self.animation_pos = float(np.clip(time - self.clip_source_origin, 0, self.result.duration))
        else:
            self.animation_pos = time
            if self.clip_source_origin is not None:
                self.source_pos = self.clip_source_origin + time
        previous = self.timeline.blockSignals(True)
        self.timeline.setValue(round(time*1000))
        self.timeline.blockSignals(previous)
        self.time_label.setText(f"{time:.3f} / {self.duration:.3f} s")
        self.update_scene()
        if not self.playing:
            self.load_key()

    def update_scene(self):
        timestamp = self.source_pos
        if self.viewer:
            frame = self.viewer.at(timestamp)
            if frame is not None:
                stamp, rgb = frame
                timestamp = stamp
                if getattr(self, "previous_video_frame", None) is not rgb:
                    self.previous_video_frame = rgb
                    self.video.image = qimage(rgb)
        self.video.anchor = self.anchor if abs(timestamp - getattr(self, "source_trim", (0.,))[0]) <= .065 else None
        self.video.points = None
        if self.track is not None:
            nearest = np.searchsorted(self.track.times, timestamp)
            checks = np.clip([nearest - 1, nearest], 0, len(self.track.times) - 1)
            index = checks[np.argmin(abs(self.track.times[checks] - timestamp))]
            if abs(self.track.times[index] - timestamp) <= .072:
                self.video.points = self.track.image[index]
                self.video.confidence = self.track.confidence[index]
        self.video.update()
        if self.result:
            self.player.pose = self.result.sample(self.animation_pos)
            self.player.update()

    def play_names(self):
        self.play_button.setText("Pause" if self.playing else "Play")
        self.source_play.setText("Pause source" if self.playing and self.mode == "Source" else "Play source")
        self.animation_play.setText("Pause animation" if self.playing and self.mode == "Animation" else "Play animation")

    def toggle_play(self, mode):
        if self.playing and mode == self.mode:
            self.pause()
            return
        self.set_mode(mode)
        if self.duration <= 0:
            return
        start = self.trim_start.value() if mode == "Source" else 0.
        end = self.trim_end.value() if mode == "Source" else self.duration
        if not start <= self.position < end - .005:
            self.seek(start)
        self.playing = True
        self.play_names()
        self.play_clock = monotonic()
        self.clock.start()
        if mode == "Source":
            self.audio.setPosition(round(self.position * 1000))
            self.audio.setPlaybackRate(float(self.play_speed.currentText().rstrip("×")))
            self.audio.play()

    def pause(self):
        self.playing = False
        self.clock.stop()
        self.audio.pause()
        if hasattr(self, "play_button"):
            self.play_names()

    def play_tick(self):
        now = monotonic()
        speed = float(self.play_speed.currentText().rstrip("×"))
        time = self.position + (now - self.play_clock) * speed
        if self.mode == "Source" and self.audio.playbackRate() != speed:
            self.audio.setPlaybackRate(speed)
        self.play_clock = now
        end = self.trim_end.value() if self.mode == "Source" else self.duration
        if time >= end:
            active_loop = self.mode == "Animation" and (self.loop.isChecked() if self.result is self.editor.clip else self.result.loop)
            if active_loop:
                start = self.result.return_time
                time = start + (time - end) % max(.001, end - start)
            else:
                self.pause()
                time = end
        self.seek(time, sync_audio=False)

    def step(self, direction):
        if not self.duration:
            return
        self.pause()
        if self.mode == "Source":
            target = self.viewer.step(self.position, direction)
        else:
            times = self.result.times
            index = np.searchsorted(times, self.position + direction*1e-7, side="right")
            target = times[np.clip(index if direction > 0 else index - 1, 0, len(times) - 1)]
        self.seek(target)

    def start_job(self, work, on_success):
        if self.job:
            return
        worker = Worker(work, self)
        worker.progress.connect(self.update_progress, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self.job_done, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        self.job = worker
        self.job_callback = on_success
        self.progress.setValue(0)
        self.progress.show()
        self.refresh()
        worker.start()

    @Slot(float, str)
    def update_progress(self, fraction, status):
        self.progress.setValue(round(fraction * 1000))
        self.statusBar().showMessage(status)

    @Slot()
    def job_done(self):
        result, error = self.job.result, self.job.error
        callback = self.job_callback
        self.job = self.job_callback = None
        self.progress.hide()
        self.refresh()
        if self.close_after_job:
            if error is None:
                callback(result)
            QTimer.singleShot(0, self.close)
            return
        if isinstance(error, Cancelled):
            self.statusBar().showMessage("Processing cancelled.")
        elif error is not None:
            self.error(error)
        else:
            callback(result)

    def cancel(self):
        if self.job:
            self.job.cancelled.set()
            self.statusBar().showMessage("Cancelling…")

    def motion_settings(self):
        return MotionSettings(**{name: widget.isChecked() if isinstance(widget, QCheckBox) else widget.value()
                                for name, widget in self.motion_controls.items()})

    def generate(self):
        if not self.info or self.job:
            return
        if self.mode == "Source":
            start, end = self.trim_start.value(), self.trim_end.value()
        else:
            start, end = self.source_trim
        end = min(end, self.info.duration)
        if end <= start:
            self.error("Trim end must be after trim start.")
            return
        if not self.can_replace_edits():
            return
        rate = self.capture_fps.currentText()
        capture_settings = CaptureSettings(self.model.currentText(), self.compute.currentText(),
                                          0 if rate == "Native" else int(rate), int(self.people.currentText()),
                                          512 if self.low_memory.isChecked() else 960, self.anchor)
        key = (self.info, start, end, capture_settings)
        existing = self.track if key == self.track_key else None
        settings = self.motion_settings()
        info = self.info

        def work(progress, cancelled):
            track, motion = process(info, start, end, capture_settings, settings, progress, cancelled, existing)
            return key, track, motion

        self.start_job(work, self.capture_done)

    def apply_motion(self):
        if not self.track or self.job:
            return
        if not self.can_replace_edits():
            return
        track, key, info, settings = self.track, self.track_key, self.info, self.motion_settings()

        def work(progress, cancelled):
            progress(.65, "Retargeting cached landmarks…")
            _, motion = process(*key, settings, progress, cancelled, track)
            return key, track, motion

        self.start_job(work, self.capture_done)

    def capture_done(self, data):
        self.track_key, self.track, clip = data
        count = len(clip.warnings)
        self.install_clip(clip, float(self.track.times[0]), f"{clip.duration:.2f} s · {self.track.device} · {count} review markers")
        notice = f"{self.track.notice} " if self.track.notice else ""
        self.statusBar().showMessage(f"{notice}Motion reconstructed from {len(self.track.times)} frames · {self.track.device}")

    def install_clip(self, clip, source_origin, title):
        self.editor = TimelineEditor(clip)
        self.saved_clip = clip
        self.result = clip
        self.clip_source_origin = source_origin
        self.result_label.setText(title)
        self.animation_pos = 0.
        self.issues.clear()
        for time, reason in clip.warnings:
            item = QListWidgetItem(f"{time:.3f} s · {reason}")
            item.setData(Qt.ItemDataRole.UserRole, time)
            self.issues.addItem(item)
        self.set_mode("Animation", force=True)

    def load_key(self):
        if self.editor is None or self.mode != "Animation":
            return
        pose = self.result.sample(self.animation_pos)
        bone = self.bone.currentIndex()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            angles = Rotation.from_quat(pose[0][bone]).as_euler("xyz", degrees=True)
        for field, angle in zip(self.angles, angles):
            field.setValue(angle)
        self.bend.setValue(np.degrees(pose[2][bone]))
        self.refresh()

    def change_clip(self, command, *args):
        if self.editor is None or self.job or self.mode != "Animation":
            return
        try:
            getattr(self.editor, command)(*args)
        except ValueError as error:
            self.error(error)
            return
        self.pause()
        self.result = self.editor.clip
        self.result_label.setText(f"{self.result.duration:.2f} s · editable animation")
        if command in {"trim", "undo", "redo"}:
            self.clip_source_origin = None
            self.set_mode("Animation", force=True)
        else:
            self.update_markers()
            self.seek(self.animation_pos)
        self.issues.clear()
        for time, reason in self.result.warnings:
            item = QListWidgetItem(f"{time:.3f} s · {reason}")
            item.setData(Qt.ItemDataRole.UserRole, time)
            self.issues.addItem(item)
        self.refresh()

    def insert_key(self):
        self.change_clip("insert", self.animation_pos, self.bone.currentIndex(),
                         [field.value() for field in self.angles], self.bend.value() if self.bend.isEnabled() else 0.)

    def delete_key(self):
        times = self.result.times
        closest = min(times, key=lambda time: abs(time - self.animation_pos))
        self.change_clip("delete", float(closest), self.bone.currentIndex())

    def history(self, command):
        self.change_clip(command)

    def trim_animation(self):
        self.change_clip("trim", self.trim_start.value(), min(self.trim_end.value(), self.result.duration))

    def jump_issue(self, time):
        self.pause()
        self.set_mode("Animation")
        self.seek(time)

    def export_settings(self):
        return dict(step=int(self.export_step.value()), tolerance=self.tolerance.value() if self.optimize.isChecked() else 0,
                    speed=self.export_speed.value(), blend=self.transition.value(), loop=self.loop.isChecked())

    def save(self):
        if not self.editor or self.job:
            return
        filter_type = "Emotecraft (*.emotecraft)" if self.extension.currentIndex() == 0 else "Legacy Emotecraft JSON (*.json)"
        ext = ".emotecraft" if self.extension.currentIndex() == 0 else ".json"
        prefix = self.info.path.stem if self.info else "animation"
        path, _ = QFileDialog.getSaveFileName(self, "Export animation", prefix + ext, filter_type)
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() not in {".emotecraft", ".json"}:
            target = Path(path + ext)
        motion, settings = self.editor.clip, self.export_settings()

        def work(progress, _):
            progress(.3, "Exporting and validating with Emotecraft…")
            return export(motion, target, **settings)

        def done(meta):
            self.saved_clip = motion
            self.statusBar().showMessage(f"Saved {target.name} · {meta['ticks']:g} ticks · official parser accepted")

        self.start_job(work, done)

    def bake_preview(self):
        if not self.editor or self.job:
            return
        if self.result is not self.editor.clip:
            self.result = self.editor.clip
            self.result_label.setText("Editable animation")
            self.set_mode("Animation", force=True)
            self.preview_export.setText("Preview export")
            return
        motion, settings = self.editor.clip, self.export_settings()
        ext = ".emotecraft" if self.extension.currentIndex() == 0 else ".json"

        def work(progress, _):
            progress(.3, "Sampling the exported animation with the official player…")
            with TemporaryDirectory() as temp:
                path = Path(temp) / ("preview" + ext)
                export(motion, path, **settings)
                return import_clip(path)

        def done(data):
            self.result, meta = data
            self.result_label.setText(f"Official export playback · {meta['ticks']:g} ticks")
            self.preview_export.setText("Return to editing")
            self.set_mode("Animation", force=True)

        self.start_job(work, done)

    def closeEvent(self, event):
        if self.job:
            self.close_after_job = True
            self.cancel()
            self.statusBar().showMessage("Waiting for current processing to finish before closing.")
            event.ignore()
            return
        if not self.can_replace_edits():
            self.close_after_job = False
            event.ignore()
            return
        if self.viewer:
            self.viewer.close()
        super().closeEvent(event)


def configure_application(app):
    app.setApplicationName("fn2mc")
    app.setStyle("Fusion")
    font = QFontDatabase.addApplicationFont(str(BASE / "assets" / "Onest.ttf"))
    app.setFont(QFont(QFontDatabase.applicationFontFamilies(font)[0] if font >= 0 else "Segoe UI", 10))
    app.setStyleSheet(THEME)


def launch(path=None):
    app = QApplication([])
    configure_application(app)
    window = Window()
    window.show()
    if path:
        QTimer.singleShot(0, lambda: window.open_video(path) if path.suffix.lower() in VIDEO_EXTENSIONS else window.open_emote(path))
    return app.exec()
