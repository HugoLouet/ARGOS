# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 10:00:16 2026
Author: louet

Choice of statiscal treatment
"""

import os

from PyQt5.QtWidgets import (
    QVBoxLayout, QPushButton, QLabel,
    QWidget, QDesktopWidget, QGroupBox, QFrame
)
from PyQt5.QtCore import Qt

from weather_processing import weather_processing
from correlation_matrix import CorrelMatrix
from Lagged_Correlation import LaggedCorrelation
from PCA import PCA_trait


_WINDOW_STYLE = """
    QDialog, QWidget {
        background-color: #f5f7fa;
    }
"""

_GROUPBOX_STYLE = """
    QGroupBox {
        font-size: 13px;
        font-weight: bold;
        color: #2c3e50;
        border: 2px solid #d0d7de;
        border-radius: 8px;
        margin-top: 14px;
        padding-top: 10px;
        background-color: #ffffff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
    }
"""

_BUTTON_STYLE = """
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 8px;
        padding: 14px 24px;
        font-size: 16px;
    }
    QPushButton:hover {
        background-color: orange;
    }
    QPushButton:pressed {
        background-color: #166534;
    }
"""

_BUTTON_CLOSE_STYLE = """
    QPushButton {
        background-color: #CD5C5C;
        color: white;
        border: 1px solid black;
        border-radius: 8px;
        padding: 14px 24px;
        font-size: 14px;
    }
    QPushButton:hover {
        background-color: orange;
    }
    QPushButton:pressed {
        background-color: orange;
    }
"""


class UserChoicesStatTreatment(QWidget):
    """
    Secondary dialog offering statistical analysis actions.

    Shown after data loading and dating selection.  The available
    buttons depend on which data types were loaded:

      - Correlation Matrix — always shown
      - PCA (PCA) — always shown
      - Lagged Correlation — always shown
      - Stop — always shown
    """

    def __init__(self, list_parameter, parent=None):
        """
        Initialise the dialog and load data from temporary files.

        Parameters
        ----------
        list_parameter : list[str]
            Labels of the data types that were loaded.
        parent : QWidget, optional
            Parent widget.
        """
        super().__init__(parent)

        self.list_parameter = list_parameter
        self.initUI()

    def _center_window(self):
        """Centre the window on the primary screen."""
        screen = QDesktopWidget().screenGeometry()
        x = (screen.width() - self.width()) // 2
        y = (screen.height() - self.height()) // 2
        self.move(x, y)

    def _make_button(self, text, tooltip, style=_BUTTON_STYLE,
                     fixed_w=None, fixed_h=48):
        """Helper: create a styled button with tooltip."""
        btn = QPushButton(text, self)
        btn.setToolTip(tooltip)
        btn.setStyleSheet(style)
        if fixed_w:
            btn.setFixedWidth(fixed_w)
        btn.setFixedHeight(fixed_h)
        return btn

    def initUI(self):
        """Build the action-menu layout."""
        self.setWindowTitle("ARGOS — Statistical Treatments")
        self.resize(760, 600)
        self.setStyleSheet(_WINDOW_STYLE + _GROUPBOX_STYLE)
        self._center_window()

        # Main widget and layout
        widget_principal = QWidget(self)
        layout_principal = QVBoxLayout(widget_principal)
        layout_principal.setSpacing(12)
        layout_principal.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel("Statistical Treatments")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 20px; font-weight: bold; color: #1e293b; "
            "padding: 8px;"
        )
        layout_principal.addWidget(title)

        # Loaded-data summary
        loaded_str = (
            "Loaded: " + ", ".join(self.list_parameter)
            if self.list_parameter
            else "No data loaded"
        )
        lbl_loaded = QLabel(loaded_str)
        lbl_loaded.setStyleSheet(
            "font-size: 12px; color: #475569; "
            "background-color: #e2e8f0; padding: 6px 12px; "
            "border-radius: 4px;"
        )
        lbl_loaded.setAlignment(Qt.AlignCenter)
        layout_principal.addWidget(lbl_loaded)

        # Group: Multivariate Analysis
        group_multivariate = QGroupBox("Multivariate Analysis")
        layout_multivariate = QVBoxLayout(group_multivariate)
        layout_multivariate.setSpacing(8)

        button1 = self._make_button(
            "Correlation Matrix",
            "Compute and display the correlation matrix across "
            "elements and samples."
        )
        button1.clicked.connect(self.on_button1_clicked)
        layout_multivariate.addWidget(button1)

        button2 = self._make_button(
            "PCA (Principal Component Analysis)",
            "Perform PCA on the loaded dendrochemical data."
        )
        button2.clicked.connect(self.on_button2_clicked)
        layout_multivariate.addWidget(button2)

        layout_principal.addWidget(group_multivariate)

        # Group: Temporal Analysis
        group_temporal = QGroupBox("Temporal Analysis")
        layout_temporal = QVBoxLayout(group_temporal)
        layout_temporal.setSpacing(8)

        button3 = self._make_button(
            "Lagged Correlation (weather, piezometer, ring width, etc.)",
            "Compute lagged correlations between dendrochemical "
            "data and external time series (rainfall, piezometry, "
            "ring width, etc.)."
        )
        button3.clicked.connect(self.on_button3_clicked)
        layout_temporal.addWidget(button3)

        layout_principal.addWidget(group_temporal)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #cbd5e1;")
        layout_principal.addWidget(sep)

        # Close button
        button4 = self._make_button(
            "Close",
            "Close this dialog.",
            style=_BUTTON_CLOSE_STYLE, fixed_h=48
        )
        button4.clicked.connect(self.on_button4_clicked)
        layout_principal.addWidget(button4)

        self.setLayout(layout_principal)

    # Button handlers
    def on_button1_clicked(self):
        """Launch the correlation matrix Dialog."""
        if os.path.exists("path_folder_dating.npy"):
            self.CorrelMat = CorrelMatrix(self.list_parameter)
            self.CorrelMat.show()
            self.CorrelMat.exec()
        else:
            data_miss = weather_processing.information("dating")
            data_miss.exec()
            self.close()

    def on_button2_clicked(self):
        """Launch PCA dialog."""
        if os.path.exists("path_folder_dating.npy"):
            self.PCA_sample = PCA_trait(self.list_parameter)
            self.PCA_sample.show()
            self.PCA_sample.exec()
        else:
            data_miss = weather_processing.information("dating")
            data_miss.exec()
            self.close()

    def on_button3_clicked(self):
        """Launch lagged correlation dialog."""
        if os.path.exists("path_folder_dating.npy"):
            self.LagCorel = LaggedCorrelation(self.list_parameter)
            self.LagCorel.show()
            self.LagCorel.exec_()
        else:
            data_miss = weather_processing.information("dating")
            data_miss.exec()
            self.close()

    def on_button4_clicked(self):
        """Close the dialog."""
        self.close()
        