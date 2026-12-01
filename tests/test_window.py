import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from scipy.spatial.transform import Rotation

from fn2mc.preview import PlayerViewport
from fn2mc.rig import LEFT_ARM, neutral_clip
from fn2mc.window import Window


def test_consecutive_desktop_jobs_deliver_results(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    application = QApplication.instance() or QApplication([])
    window = Window()
    loop = QEventLoop()
    completed = []

    def finished(value):
        completed.append(value)
        if value == 7:
            loop.quit()
        else:
            window.start_job(lambda _progress, _cancel: value + 1, finished)

    window.start_job(lambda _progress, _cancel: 0, finished)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    timeout.start(5000)
    loop.exec()
    timeout.stop()
    assert completed == list(range(8))
    assert window.job is None
    window.close()
    application.processEvents()


def test_preview_shows_forearm_surface_at_a_sharp_bend(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    application = QApplication.instance() or QApplication([])
    viewport = PlayerViewport()
    viewport.resize(240, 220)
    viewport.view("Front")
    viewport.distance = 54
    clip = neutral_clip()
    clip.rotations[:, LEFT_ARM] = Rotation.from_euler("xyz", [0, -30, -35], degrees=True).as_quat()
    clip.positions[:, LEFT_ARM, 0] = 9
    clip.bends[:, LEFT_ARM] = np.deg2rad(-115)
    viewport.pose = clip.sample(0)
    preview = viewport.grab().toImage()
    scale = preview.devicePixelRatio()
    inside_forearm = preview.pixelColor(round(211 * scale), round(89 * scale))
    assert inside_forearm.red() > 100
    viewport.close()
    application.processEvents()
