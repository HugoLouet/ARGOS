# -*- coding: utf-8 -*-
"""
Sapwood/Heartwood Limit File Selector
Created on Thu Jul 16 16:39:47 2026
Author: Miléna

Description:
    This module provides the ``SelectFileLimit`` class, which presents
    a message dialog explaining the expected file format, then opens a
    file picker for the user to select an Excel file containing the
    sapwood/heartwood limit data for the samples to be processed.

    The Excel file must have two columns:
      - Column 0: sample name
      - Column 1: year of the sapwood/heartwood limit

    The loaded data is saved as a dictionary to
    ``dict_sapwood_heartwood_boundary.npy`` for use by downstream modules.
"""

import sys
import numpy as np
import pandas as pd

from PyQt5.QtWidgets import QApplication, QMessageBox, QFileDialog, QWidget


class SelectFileLimit:
    """
    Select and load the sapwood/heartwood limit file.

    Presents an informational dialog, then opens a file picker.
    The selected Excel file is parsed into a dictionary
    ``{sample_name: limit_year}`` and persisted to a .npy file.

    Attributes
    ----------
    app : QApplication
        Reference to the (existing or newly created) QApplication.
    file_path : str or None
        Path of the selected file, or ``None`` if the user cancelled.

    Methods
    -------
    show_message():
        Show the informational dialog and proceed to file selection.
    select_file():
        Open the file picker, parse the Excel file, and save the result.
    """

    def __init__(self):
        """Initialise the selector and display the informational dialog."""
        self.app = QApplication.instance()
        if self.app is None:
            self.app = QApplication(sys.argv)
        self.file_path = None
        self.show_message()

    def show_message(self):
        """
        Show a message dialog explaining the expected file format.

        When the user clicks OK, proceeds to the file picker.
        """
        msg = QMessageBox()
        msg.setWindowTitle("Sapwood/heartwood limit file selection")
        msg.setText(
            "A file picker will open so you can select the file "
            "containing the sapwood/heartwood limits for the samples "
            "to be processed."
        )
        msg.setStandardButtons(QMessageBox.Ok)

        if msg.exec_() == QMessageBox.Ok:
            self.select_file()

    def select_file(self):
        """
        Open a file picker and load the selected Excel file.

        The file must have two columns: sample name (column 0) and
        limit year (column 1).  The data is stored as a dictionary
        and saved to ``dict_sapwood_heartwood_boundary.npy``.
        """
        root = QWidget()
        root.hide()
        file_path, _ = QFileDialog.getOpenFileName(
            root,
            "Select the file containing sapwood/heartwood boundary data (.xlsx)",
            "",
            "Microsoft Excel spreadsheet (*.xlsx)"
        )

        if file_path:
            self.file_path = file_path
            df = pd.read_excel(file_path)

            dico_limite = {}
            for i in range(len(df)):
                dico_limite[df.iloc[i, 0]] = df.iloc[i, 1]

            np.save("dict_sapwood_heartwood_boundary.npy", dico_limite)