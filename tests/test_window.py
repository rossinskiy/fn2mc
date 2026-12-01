from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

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
