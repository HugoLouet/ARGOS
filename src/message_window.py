# -*- coding: utf-8 -*-
"""
Messages window — ARGOS Software

Replaces the console, so that ARGOS.exe can be built without one
(PyInstaller --windowed).

Once ``install()`` has been called (in ARGOS.main):
  - everything the modules write with print() (Mantel test, inter-sample
    correlations, warnings...) is shown in a "Messages" window, which
    opens by itself the first time something is printed;
  - Python warnings (stderr) are kept in the window but do not open it;
  - an unexpected error no longer closes ARGOS: the error is written in
    the window and a message box tells the user.

The text can be copied or saved as a .txt file. When ARGOS is run from
Spyder or a terminal, the text is ALSO written to the usual console.
"""

import sys
import traceback

from PyQt5.QtCore import QObject, pyqtSignal, Qt
from PyQt5.QtGui import QFont, QTextCursor
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QMessageBox, QPlainTextEdit,
    QPushButton, QVBoxLayout, QWidget
)

_BUTTON_STYLE = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 8px;
        padding: 8px 16px;
        font-size: 13px;
    }
    QPushButton:hover { background-color: orange; }
'''

_BUTTON_CLOSE_STYLE = '''
    QPushButton {
        background-color: #CD5C5C;
        color: white;
        border: 1px solid black;
        border-radius: 8px;
        padding: 8px 16px;
        font-size: 13px;
    }
    QPushButton:hover { background-color: orange; }
'''


class MessageWindow(QWidget):
    """Non-blocking window listing the messages printed by ARGOS."""

    def __init__(self):
        super().__init__(None, Qt.Window)
        self.setWindowTitle("ARGOS — Messages")
        self.resize(760, 500)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        font.setPointSize(10)
        self.text.setFont(font)

        btn_copy = QPushButton("Copy all")
        btn_save = QPushButton("Save as .txt")
        btn_clear = QPushButton("Clear")
        btn_close = QPushButton("Close")
        for btn in (btn_copy, btn_save, btn_clear):
            btn.setStyleSheet(_BUTTON_STYLE)
        btn_close.setStyleSheet(_BUTTON_CLOSE_STYLE)

        btn_copy.clicked.connect(self.copy_all)
        btn_save.clicked.connect(self.save_txt)
        btn_clear.clicked.connect(self.text.clear)
        btn_close.clicked.connect(self.hide)

        buttons = QHBoxLayout()
        buttons.addWidget(btn_copy)
        buttons.addWidget(btn_save)
        buttons.addWidget(btn_clear)
        buttons.addStretch()
        buttons.addWidget(btn_close)

        layout = QVBoxLayout(self)
        layout.addWidget(self.text)
        layout.addLayout(buttons)

    def append(self, text, show):
        """Add text at the end (no extra line break) and scroll down."""
        cursor = self.text.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text)
        self.text.setTextCursor(cursor)
        self.text.ensureCursorVisible()
        if show and text.strip():
            if not self.isVisible():
                self.show()
            self.raise_()

    def copy_all(self):
        QApplication.clipboard().setText(self.text.toPlainText())

    def save_txt(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save messages", "ARGOS_messages.txt", "Text file (*.txt)"
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.text.toPlainText())


class _Bridge(QObject):
    """Carries text to the window through a signal (safe from any thread)."""
    text_written = pyqtSignal(str, bool)


class _Stream:
    """File-like object that replaces sys.stdout / sys.stderr."""

    def __init__(self, bridge, original, show):
        self._bridge = bridge
        self._original = original   # None in a --windowed .exe
        self._show = show

    def write(self, text):
        if not text:
            return 0
        if self._original is not None:
            try:
                self._original.write(text)
            except Exception:
                pass
        self._bridge.text_written.emit(str(text), self._show)
        return len(text)

    def flush(self):
        if self._original is not None:
            try:
                self._original.flush()
            except Exception:
                pass

    def isatty(self):
        return False


_window = None
_bridge = None


def show_messages():
    """Open the Messages window (e.g. from a button)."""
    if _window is not None:
        _window.show()
        _window.raise_()
        _window.activateWindow()


def _excepthook(exc_type, exc_value, exc_tb):
    """Show unexpected errors instead of closing the application."""
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    sys.stderr.write("\n" + "=" * 60 + "\nERROR\n" + tb_text + "=" * 60 + "\n")
    show_messages()
    QMessageBox.critical(
        None, "ARGOS — Error",
        f"An error occurred:\n\n{exc_type.__name__}: {exc_value}\n\n"
        "ARGOS is still open. The details are in the Messages window."
    )


def install():
    """
    Redirect print(), warnings and errors to the Messages window.
    Call once, after QApplication has been created.
    """
    global _window, _bridge
    if _window is not None:
        return
    _window = MessageWindow()
    _bridge = _Bridge()
    _bridge.text_written.connect(_window.append)

    sys.stdout = _Stream(_bridge, sys.__stdout__, show=True)
    sys.stderr = _Stream(_bridge, sys.__stderr__, show=False)
    sys.excepthook = _excepthook
