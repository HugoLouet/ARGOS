# -*- coding: utf-8 -*-
"""
Dating Folder Selection Module
Created on Mon Mar 24 14:31:13 2025
Author: louet

Description:
    This module provides a simple PyQt5-based dialog for selecting the
    folder containing sample dating files (Excel spreadsheets with
    age/distance markers).

    The selected folder path is saved to a temporary .npy file so that
    other modules (cartography, line plots) can load it later to overlay
    dating vertical lines on their plots.

    Workflow:
      1. Display an informational message box explaining what to do.
      2. Open a native folder selection dialog.
      3. Save the selected path to 'path_folder_dating.npy'.
"""

import os
import numpy as np
import pandas as pd

from PyQt5.QtWidgets import  QMessageBox, QFileDialog


class SelectFolderDating:
    """
    Folder selector for sample dating files.

    Displays an informational message box, then opens a native directory
    selection dialog. The selected path is persisted to a .npy file for
    use by downstream plotting modules.

    Attributes
    ----------
    app : QApplication
        The global QApplication instance (reused if already running,
        otherwise created).
    folder_path : str or None
        The selected folder path (None until a folder is chosen).
    path_folder_dating : str
        The selected folder path, saved to 'path_folder_dating.npy'.

    Methods
    -------
    display_message():
        Display an informational message box, then open the folder dialog.
    select_folder():
        Open a native folder selection dialog and save the path.
    """

    def __init__(self):
        self.folder_path = None

        # Start the interaction: message box → folder selection
        self.display_message()

    def display_message(self):
        """
        Display an informational message box explaining the next step.

        When the user clicks OK, the folder selection dialog is opened
        automatically.
        """
        msg = QMessageBox()
        msg.setWindowTitle("Dating folder selection")
        msg.setText(
            "A window will open to select the folder containing the "
            "dating files for the samples to be processed."
        )
        msg.setStandardButtons(QMessageBox.Ok)

        # When the user clicks OK, open the folder selection dialog
        if msg.exec_() == QMessageBox.Ok:
            self.select_folder()

    def select_folder(self):
        """
        Open a native folder selection dialog and save the path.

        The selected folder path is stored in ``self.path_folder_dating``
        and persisted to ``path_folder_dating.npy`` for use by other
        modules (cartography, line plots).
        """
        path = QFileDialog.getExistingDirectory(
            None,
            "Select the folder containing the sample datings"
        )

        # Only save if the user actually selected a folder
        if path:
            self.path_folder_dating = path
            np.save("path_folder_dating.npy", self.path_folder_dating)
            self.load_dendro_data()
            np.save("ring_width.npy", self.dendro_data)
        
            
    def load_dendro_data(self):
        """Load all Excel files from the selected folder into a dict of DataFrames."""
        folder = self.path_folder_dating
        self.dendro_data = {}
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith(('.xlsx', '.xls')):
                continue
            name = os.path.splitext(f)[0]
            df = pd.read_excel(os.path.join(folder, f))
            df = df.dropna(subset=[df.columns[0]]) #delete lines with Nan
            df = df.sort_values(df.columns[0]).reset_index(drop=True)  # sort by year in ascending order
            d = df.iloc[:, 1].astype(float).values                      # cumulative distance
            w = -np.diff(d, append=0)                                     # ring width
            w[-1] = d[-1]                                                # last year (bark = 0)
            self.dendro_data[name] = pd.DataFrame({
                'year': df.iloc[:, 0].astype(int),
                'ring_width': np.round(w, 4),
            })