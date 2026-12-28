"""
Application entry: QApplication and main window lifecycle.
"""

from __future__ import annotations

import sys


def _report_missing_qt(error: ImportError) -> None:
    """Tell the user on stderr, or in a message box where there is none."""
    from mb.utils.translations import _

    message = _(
        "The desktop UI needs the 'gui' extra: pip install -e \".[gui]\". Underlying error: {err}"
    ).format(err=error)
    if sys.stderr is not None:
        sys.stderr.write(message + "\n")
    elif sys.platform == "win32":
        # mb-gui is started without a console on Windows.
        import ctypes

        error_icon = 0x10
        ctypes.windll.user32.MessageBoxW(None, message, _("Model Builder"), error_icon)


def main() -> int:
    from utils.config import enable_settings_printout

    enable_settings_printout()

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        _report_missing_qt(e)
        return 1

    from PySide6.QtCore import QThreadPool

    from ui.qt_message_log import install_qt_message_handler

    install_qt_message_handler()

    from mb.utils.translations import _
    from ui.main_window import MainWindow
    from utils.notification_manager import notification_manager

    app = QApplication(sys.argv)
    app.setApplicationName(_("Model Builder"))
    app.setOrganizationName("ModelBuilder")

    def _on_about_to_quit() -> None:
        """Cancel stray timers; best-effort wait for pool workers before process teardown."""
        notification_manager.cleanup_threads()
        QThreadPool.globalInstance().waitForDone(2_000)

    app.aboutToQuit.connect(_on_about_to_quit)

    win = MainWindow()
    win.show()
    return app.exec()
