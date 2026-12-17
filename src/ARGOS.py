# -*- coding: utf-8 -*-
"""
ARGOS Software — Main Application Module
Created on Tue Mar 26 10:44:04 2024
Author: louet
    
Description:
    This module provides the main entry point for the ARGOS software suite,
    a PyQt5-based application for the processing, quantification, and
    statistical analysis of LA-ICP-MS and µEDXRF cartography data.

    The main window presents four primary actions plus a dating folder
    selector:

      - LA-ICP-MS: quantification or observation of cartography / line data
      - µEDXRF:    XRF data processing
      - Statistical treatment: PCA, correlation, or data visualisation
      - dating:  select the folder containing sample dating Excel files

    Several reusable QDialog subclasses are also defined here to prompt the
    user for workflow choices (cartography vs. lines, new vs. existing
    quantification, visualisation vs. statistics, ICP-MS vs. XRF).

Features:
      - Centred main window with ARGOS logo
      - Consistent green/orange button styling across all dialogs
      - Deferred imports in button slots to avoid heavy module loading
        at startup
      - Modular dialog chain (Carto → NewQuanti → main processing module)
"""


import sys
import os

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QHBoxLayout, QVBoxLayout,
    QLabel, QDesktopWidget, QDialog, QGroupBox
)
from PyQt5.QtGui import QPixmap, QIcon
from PyQt5.QtCore import Qt

import message_window


#Application icon / logo
_ICON_FILENAME = "ARGOS_logo.ico"

    
def resource_path(filename):
    """Return the absolute path of a file shipped with the application."""
    base_dir = getattr(sys, "_MEIPASS",
                       os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, filename)


def _first_existing(paths):
    """Return the first path of ``paths`` that exists, or None."""
    for p in paths:
        if p and os.path.isfile(p):
            return p
    return None


def get_app_icon():
    """Return the ARGOS QIcon (empty QIcon if the file is missing)."""
    path = _first_existing([
        resource_path(_ICON_FILENAME),
        "C:/Users/louet/Argos.exe/ARGOS_logo.ico",   # former location
    ])
    return QIcon(path) if path else QIcon()


def get_logo_path():
    """Return the path of the logo image shown in the main window."""
    return _first_existing([
        resource_path("ARGOS_logo.png"),
        resource_path("ARGOS_logo"),
        "C:/Users/louet/code a jour/ARGOS_logo",      # former location
        resource_path(_ICON_FILENAME),
    ])


_BUTTON_STYLE_MAIN = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        padding: 15px;
        font-size: 16px;
        
    }
    QPushButton:hover {
        background-color: orange;
        border: 1px solid black;
    }
    QPushButton:pressed {
        background-color: orange;
    }
'''

_BUTTON_STYLE_QUIT = '''
    QPushButton {
        background-color: #CD5C5C;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        padding: 10px;
        font-size: 16px;
        
    }
    QPushButton:hover {
        background-color: orange;
        border: 1px solid black;
    }
'''

_BUTTON_STYLE_SMALL = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 8px;
        padding: 10px;
        font-size: 16px;
        
    }
    QPushButton:hover {
        background-color: orange;
        border: 1px solid black;
    }
'''

_GROUP_BOX_STYLE = '''
    QGroupBox {
        font-size: 14px;
        font-weight: bold;
        border: 2px solid #9e9e9e;
        border-radius: 8px;
        margin-top: 12px;
        padding-top: 14px;
        color: #424242;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
    }
'''


class ChoiceDialog(QDialog):
    """
    Generic two-choice dialog with a cancel button.

    Parameters
    ----------
    title : str
        Window title.
    question : str
        Question text displayed at the top.
    choice1 : str
        Label for the first button.
    choice2 : str
        Label for the second button.

    Attributes
    ----------
    result : int
        1 = first choice, 2 = second choice, None = cancelled.
    """

    def __init__(self, title, question, choice1, choice2, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowIcon(get_app_icon())
        self.setStyleSheet("background-color: white;")
        self.result = None

        layout = QVBoxLayout()

        # Question
        label = QLabel(question, self)
        label.setStyleSheet("font: 10pt Palatino;")
        label.setAlignment(Qt.AlignCenter)
        label.setWordWrap(True)
        layout.addWidget(label)

        # Choice buttons (centred, fixed spacing)
        btn_width, btn_spacing = 220, 20
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(btn_spacing)
        btn_layout.addStretch()

        self.btn1 = QPushButton(choice1, self)
        self.btn1.setStyleSheet(_BUTTON_STYLE_MAIN)
        self.btn1.setFixedSize(btn_width, 80)
        self.btn1.clicked.connect(lambda: self._set_result(1))
        btn_layout.addWidget(self.btn1)

        self.btn2 = QPushButton(choice2, self)
        self.btn2.setStyleSheet(_BUTTON_STYLE_MAIN)
        self.btn2.setFixedSize(btn_width, 80)
        self.btn2.clicked.connect(lambda: self._set_result(2))
        btn_layout.addWidget(self.btn2)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        # Cancel (same total width as the two buttons, centred)
        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.setStyleSheet(_BUTTON_STYLE_QUIT)
        cancel_btn.setFixedSize(2 * btn_width + btn_spacing, 40)
        cancel_btn.clicked.connect(self.close)
        layout.addWidget(cancel_btn, alignment=Qt.AlignHCenter)

        self.setLayout(layout)
        self.resize(500, 220)

    def _set_result(self, value):
        self.result = value
        self.close()


def QuantiRaw_Dialog(parent=None):
    return ChoiceDialog(
        "Quantification / Raw",
        "Do you want to work on quantification or with raw data ?",
        "Quantification", "Raw", parent
    )

def NewQuantiDialog(parent=None):
    return ChoiceDialog(
        "New quantification",
        "Do you want to quantify your data or observe already existing data?",
        "Quantify", "Observe", parent
    )

def NewRawDialog(parent=None):
    return ChoiceDialog(
        "New Raw",
        "Do you want to process raw data or observe already existing raw data?",
        "Process", "Observe", parent
    )


def Data_stat(parent=None):
    return ChoiceDialog(
        "Data type selection",
        "Do you want to work on LA-ICP-MS or µEDXRF data?",
        "LA-ICP-MS", "µEDXRF", parent
    )


class MainWindow(QWidget):
    """
    Main application window for the ARGOS software suite.
    
    """

    def __init__(self):
        super().__init__()
        self.initUI()

    def initUI(self):
        """Build the main window layout."""
        self.setWindowTitle("ARGOS Software")
        self.setWindowIcon(get_app_icon())
        self.setStyleSheet("background-color: #fafafa;")
        self.resize(1100, 550)

        # Centre on screen
        screen = QDesktopWidget().screenGeometry()
        x = (screen.width() - self.width()) // 2
        y = (screen.height() - self.height()) // 2
        self.move(x, y)

        # Logo
        image_path = get_logo_path()
        pixmap = QPixmap(image_path) if image_path else QPixmap()
        scaled_pixmap = pixmap.scaled(200, 160, Qt.KeepAspectRatio,
                                       Qt.SmoothTransformation)
        image_label = QLabel(self)
        image_label.setPixmap(scaled_pixmap)
        image_label.setAlignment(Qt.AlignCenter)

        # Main vertical layout
        main_layout = QVBoxLayout()
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Logo at top, centred
        main_layout.addWidget(image_label, alignment=Qt.AlignCenter)

        columns_layout = QHBoxLayout()
        columns_layout.setSpacing(20)

        # ── Left column: Data Acquisition ──
        group_acq = QGroupBox("Data Acquisition")
        group_acq.setStyleSheet(_GROUP_BOX_STYLE)

        acq_layout = QVBoxLayout()
        acq_layout.setSpacing(15)
        acq_layout.setAlignment(Qt.AlignCenter)

        self.btn_laicpms = QPushButton("LA-ICP-MS\n(LA-ICP-MS Data Preprocessing)")
        self.btn_laicpms.setStyleSheet(_BUTTON_STYLE_MAIN)
        self.btn_laicpms.setFixedSize(320, 120)
        self.btn_laicpms.clicked.connect(self.on_button1_clicked)
        acq_layout.addWidget(self.btn_laicpms, alignment=Qt.AlignCenter)

        self.btn_xrf = QPushButton("XRF\n(XRF Data Preprocessing)")
        self.btn_xrf.setStyleSheet(_BUTTON_STYLE_MAIN)
        self.btn_xrf.setFixedSize(320, 120)
        self.btn_xrf.clicked.connect(self.on_button2_clicked)
        acq_layout.addWidget(self.btn_xrf, alignment=Qt.AlignCenter)

        group_acq.setLayout(acq_layout)
        group_acq.setFixedWidth(380)
        columns_layout.addWidget(group_acq)

        # ── Right column: Analysis + Settings stacked ──
        right_column = QVBoxLayout()
        right_column.setSpacing(15)
        # No inner margins: the right column then has exactly the same
        # top and bottom edges as the 'Data Acquisition' box.
        right_column.setContentsMargins(0, 0, 0, 0)

        # -- Analysis group --
        group_analysis = QGroupBox("Data Analysis")
        group_analysis.setStyleSheet(_GROUP_BOX_STYLE)

        analysis_layout = QVBoxLayout()
        analysis_layout.setAlignment(Qt.AlignCenter)

        self.btn_data_treatment = QPushButton(
            "Data Analysis\n(Visualisation / Statistical treatments)"
        )
        self.btn_data_treatment.setStyleSheet(_BUTTON_STYLE_MAIN)
        self.btn_data_treatment.setFixedSize(320, 120)
        self.btn_data_treatment.clicked.connect(self.on_button3_clicked)
        analysis_layout.addWidget(self.btn_data_treatment, alignment=Qt.AlignCenter)

        group_analysis.setLayout(analysis_layout)
        right_column.addWidget(group_analysis)

        # -- Settings group --
        group_settings = QGroupBox("Data Information")
        group_settings.setStyleSheet(_GROUP_BOX_STYLE)

        settings_layout = QVBoxLayout()
        settings_layout.setSpacing(10)

        self.btn_dating = QPushButton("Dating Folder")
        self.btn_dating.setStyleSheet(_BUTTON_STYLE_SMALL)
        self.btn_dating.setFixedSize(320, 50)
        self.btn_dating.clicked.connect(self.on_button_dat_clicked)
        settings_layout.addWidget(self.btn_dating, alignment=Qt.AlignCenter)

        self.btn_boundary = QPushButton("Sapwood / Heartwood Boundary")
        self.btn_boundary.setStyleSheet(_BUTTON_STYLE_SMALL)
        self.btn_boundary.setFixedSize(320, 50)
        self.btn_boundary.clicked.connect(self.on_button_bound_clicked)
        settings_layout.addWidget(self.btn_boundary, alignment=Qt.AlignCenter)


        #Button messages in the main interface (not used here)
        
        # self.btn_messages = QPushButton("Messages")
        # self.btn_messages.setToolTip(
        #     "Show the messages and results written by the modules "
        #     "(Mantel test, warnings, errors...)"
        # )
        # self.btn_messages.setStyleSheet(_BUTTON_STYLE_SMALL)
        # self.btn_messages.setFixedSize(320, 50)
        # self.btn_messages.clicked.connect(message_window.show_messages)
        # settings_layout.addWidget(self.btn_messages, alignment=Qt.AlignCenter)

        group_settings.setLayout(settings_layout)
        right_column.addWidget(group_settings)

        # Wrap right column in a container to control width
        right_container = QWidget()
        right_container.setLayout(right_column)
        right_container.setFixedWidth(380)
        columns_layout.addWidget(right_container)

        main_layout.addLayout(columns_layout)

        # Spacer
        main_layout.addStretch()

        # Quit button (bottom, centered, red)
        self.btn_quit = QPushButton("Quit")
        self.btn_quit.setStyleSheet(_BUTTON_STYLE_QUIT)
        self.btn_quit.setFixedSize(150, 50)
        self.btn_quit.clicked.connect(self.on_button4_clicked)
        main_layout.addWidget(self.btn_quit, alignment=Qt.AlignCenter)

        self.setLayout(main_layout)

    def on_button1_clicked(self):
        """Launch the LA-ICP-MS workflow."""
        from LAICPMS_quantification import MainClassQuantiMap
        from LAICPMS_raw import MainClassRawMap
        from LAICPMS_observation import ProcessData

        
        
        self.choice0 = QuantiRaw_Dialog()
        self.choice0.exec_()
        

        if self.choice0.result == 1:
            self.choice2 = NewQuantiDialog()
            self.choice2.exec_()

            if self.choice2.result == 1:
                self.quanti_carto = MainClassQuantiMap()
                self.quanti_carto.show()
            elif self.choice2.result == 2:
                self.quanti_obs = ProcessData()
                self.quanti_obs.exec_()


        elif self.choice0.result == 2:
            self.choice3 = NewRawDialog()
            self.choice3.exec_()
            
            if self.choice3.result == 1:
                self.raw_carto = MainClassRawMap()
                self.raw_carto.show()
                
            elif self.choice3.result == 2:
                self.raw_obs = ProcessData()
                self.raw_obs.exec_()
            
    def on_button2_clicked(self):
        """Launch the µEDXRF data processing module."""
        from XRF_quantification import XRFData
        self.xrf = XRFData()
        # self.xrf.show()
        # self.xrf.exec_()

    def on_button3_clicked(self):
        """Launch the statistical treatment or visualisation workflow."""
        from data_vizualisation import Vizualisation_data

        self.choice_stat = Vizualisation_data()
        self.choice_stat.show()
        
    def on_button4_clicked(self):
        """Quit the application."""
        self.result = 4
        self.close()
        QApplication.quit()

    def on_button_dat_clicked(self):
        """Open the dating folder selector dialog."""
        from selection_folder_dating import SelectFolderDating
        self.dating = SelectFolderDating()


    def on_button_bound_clicked(self):
        """Open the sapwood-heartwood boundary file selector dialog."""
        from selection_file_sapwood_heartwood_boundary import SelectFileLimit
        self.boundary = SelectFileLimit()




def _set_working_folder():
    """
    In the .exe only: work in Documents/ARGOS.

    The modules save their temporary and settings files (.npy, .pkl) in the
    current folder. When the .exe is started from a shortcut or from a
    protected folder (e.g. Program Files), that folder may be unknown or
    read-only, so a fixed, writable folder is used instead. Running the
    .py files (Spyder, etc.) is unchanged.
    """
    if not getattr(sys, "frozen", False):
        return
    folder = os.path.join(os.path.expanduser("~"), "Documents", "ARGOS")
    try:
        os.makedirs(folder, exist_ok=True)
        os.chdir(folder)
    except OSError:
        pass


def main():
    """Create the QApplication and show the main window."""
    _set_working_folder()

    # Windows: give the app its own taskbar identity, otherwise the taskbar
    # shows the Python icon instead of the ARGOS logo.
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "ARGOS.Software")
        except Exception:
            pass

    app = QApplication(sys.argv)
    # Application-wide icon: every window opened afterwards (dialogs,
    # XRF / LA-ICP-MS / statistics modules, message boxes, file dialogs)
    # shows the ARGOS logo in its top-left corner.
    app.setWindowIcon(get_app_icon())

    # No console in ARGOS.exe: print() output, warnings and errors go to
    # the "Messages" window instead (see message_window.py).
    message_window.install()

    mainWindow = MainWindow()
    mainWindow.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()