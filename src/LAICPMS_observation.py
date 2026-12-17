# -*- coding: utf-8 -*-
"""
Main Data Processing Module
Created on Mon Jun 12 10:54:00 2023
Author: louet

Description:
    Entry point for the ARGOS ICP-MS data processing software.
    Guides the user through:
      1. Selecting a quantified data file (.npy)
      2. Entering the sample name (partial match)
      3. Setting the laser ablation scan speed
      4. Choosing a visualization / analysis module
"""

import numpy as np
import sys

from PyQt5.QtWidgets import (
    QApplication, QDialog, QPushButton, QLabel, QWidget,
    QFileDialog, QLineEdit, QVBoxLayout, QHBoxLayout, QDesktopWidget,
    QMessageBox
)

from LAICPMS_map import Map_plotting
from LAICPMS_graph import Graph_plotting


class ProcessData(QDialog):
    """
    Main orchestrator dialog.

    Loads quantified ICP-MS data, filters by sample name, saves temporary
    files for downstream modules, then launches the user-choice menu.

    Attributes
    ----------
    all_data_dict_quanti : dict
        Full dictionary of quantified data loaded from the .npy file.
    sample_name : str
        Sample name entered by the user (partial match).
    speed_data : float
        Laser ablation scan speed (µm/s).
    quanti_sample : list
        List of DataFrames matching the sample name.
    quanti_sample_dict : dict
        Dictionary of DataFrames matching the sample name.
    """

    def __init__(self):
        super().__init__()

        self.user_choices = None

        # Step 1: Load quantified data from a .npy file
        self.all_data_dict_quanti = ProcessData.data_selection_2()
        if not self.all_data_dict_quanti:
            return                      # file dialog cancelled

        # Step 2: Ask the user for the sample name
        self.window = ProcessData.SampleNameDialog()
        self.window.exec_()
        self.sample_name = self.window.sample_name
        if self.sample_name is None:
            return                      # name dialog cancelled

        # Step 4: Filter data matching the sample name
        # (case-insensitive; an empty name keeps every line)
        self.quanti_sample = []
        self.quanti_sample_dict = {}
        wanted = self.sample_name.strip().lower()
        for key in self.all_data_dict_quanti:
            if wanted in key.lower():
                self.quanti_sample.append(self.all_data_dict_quanti[key])
                self.quanti_sample_dict[key] = self.all_data_dict_quanti[key]
        if not self.quanti_sample_dict:
            QMessageBox.warning(
                self, "Sample not found",
                f"No line of this file matches '{self.sample_name}'.\n"
                "Available lines:\n" + "\n".join(list(self.all_data_dict_quanti)[:15])
            )
            return

        # Step 5: Save temporary files for downstream modules
        np.save('quanti_sample_temporaire_ICP.npy',
                np.array(self.quanti_sample, dtype=object),
                allow_pickle=True)
        np.save('quanti_sample_dict_temporaire_ICP.npy',
                self.quanti_sample_dict, allow_pickle=True)

        # Step 6: Launch the user-choice menu
        self.user_choices = ProcessData.UserChoicesObservation()
        self.user_choices.show()
        self.user_choices.exec_()

    # ARGOS calls exec_() on this object after __init__: everything already
    # happened in __init__, so do not open an extra empty window.
    def exec_(self):
        return 0

    exec = exec_


    @staticmethod
    def data_selection_2():
        """
        Open a file dialog to select a .npy file containing quantified ICP-MS data.

        Returns
        -------
        dict
            The dictionary loaded from the selected .npy file.
        """
        root = QWidget()
        root.hide()

        file_path, _ = QFileDialog.getOpenFileName(
            root,
            "Select the file containing quantified ICP-MS data (.npy)",
            "",
            "NPY file (*.npy)"
        )
        if not file_path:
            return None
        data = np.load(file_path, allow_pickle=True).item()

        return data

    class SampleNameDialog(QDialog):
        """
        Dialog asking the user to enter the sample name (partial match allowed).

        Attributes
        ----------
        sample_name : str or None
            The name entered by the user (None until validated).
        """

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Sample Name")
            self.setStyleSheet("font: 10pt Palatino;")

            # Widgets
            self.label = QLabel("Enter the sample name:")
            self.edit = QLineEdit()
            self.button_ok = QPushButton("OK")
            self.button_cancel = QPushButton("Cancel")

            # Connections
            self.button_ok.clicked.connect(self._save_name)
            self.button_cancel.clicked.connect(self.close)

            # Layout
            layout = QVBoxLayout()
            layout.addWidget(self.label)
            layout.addWidget(self.edit)
            layout.addWidget(self.button_ok)
            layout.addWidget(self.button_cancel)

            button_style = '''
                QPushButton {
                    background-color: green;
                    color: white;
                    border: 1px solid black;
                    border-radius: 10px;
                    padding: 10px;
                    font-size: 14px;
                }
                QPushButton:hover {
                    background-color: orange;
                }
            '''
            self.button_ok.setStyleSheet(button_style)
            self.button_cancel.setStyleSheet(button_style)

            self.setLayout(layout)

            # Instance variable
            self.sample_name = None

        def _save_name(self):
            """Store the entered name and close the dialog."""
            self.sample_name = self.edit.text()
            self.close()


    
    class UserChoicesObservation(QDialog):
        """
        Main menu dialog offering access to the three analysis modules.

        Buttons
        -------
        - Cartography view (Graphics_quanti)
        - Line plot view (Graph_plotting)
        - Close
        """
        
        GROUP_LABEL = '''
            QLabel {
                font-size: 11px;
                font-weight: bold;
                color: black;
                padding: 2px 0px;
                border-bottom: 1px solid #E0E0E0;
            }
        '''
        
        ButtonStyle = '''
                QPushButton {
                    background-color: green;
                    color: white;
                    border: 1px solid black;
                    border-radius: 10px;
                    padding: 10px;
                    font-size: 16px;
                }
                QPushButton:hover {
                    background-color: orange;
                }
            '''
            
        STYLE_CLOSE = '''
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
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.initUI()

        def initUI(self):
            self.setWindowTitle("ARGOS Software")
            self.setStyleSheet("background-color: white;")
            self.resize(520, 150)

            # Center the window on screen
            screen = QDesktopWidget().screenGeometry()
            x = (screen.width() - self.width()) // 2
            y = (screen.height() - self.height()) // 2
            self.move(x, y)

            # Main layout
            layout = QVBoxLayout(self)
            layout.setSpacing(6)
            layout.setContentsMargins(16, 16, 16, 16)
            
            # Group: Visualization
            lbl_viz = QLabel("VISUALISATION")
            lbl_viz.setStyleSheet(self.GROUP_LABEL)
            layout.addWidget(lbl_viz)

            row_viz = QHBoxLayout()
            row_viz.setSpacing(8)
            btn1 = QPushButton("Elemental map")
            btn1.setToolTip("Display quantified data for chosen element (Elemental map)")
            btn1.setStyleSheet(self.ButtonStyle)
            btn1.clicked.connect(self.on_button1_clicked)
            row_viz.addWidget(btn1)

            btn2 = QPushButton("Line Plot")
            btn2.setToolTip("Display quantified data for chosen element (line)")
            btn2.setStyleSheet(self.ButtonStyle)
            btn2.clicked.connect(self.on_button2_clicked)
            row_viz.addWidget(btn2)
            layout.addLayout(row_viz)
            
            

            button4 = QPushButton("Close", self)
            button4.clicked.connect(self.on_button4_clicked)
            layout.addWidget(button4)
            
            button4.setStyleSheet(self.STYLE_CLOSE)

        # Button handlers

        def on_button1_clicked(self):
            """Open the cartography view."""
            graph_carto = Map_plotting()
            graph_carto.show()
            graph_carto.exec_()

        def on_button2_clicked(self):
            """Open the line plot view."""
            graph_plot = Graph_plotting()
            graph_plot.show()
            graph_plot.exec_()

        def on_button4_clicked(self):
            """Close the main menu."""
            self.close()
