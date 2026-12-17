# -*- coding: utf-8 -*-
"""
Data Visualisation Module — ARGOS Software
Created on Wed Apr  8 14:30:11 2026
Author: louet

Description:
    This module provides the main data-visualisation entry point for the
    ARGOS software suite.  It presents a widget where the user can load
    one or more of the following data sources:

      - rainfall data from an Excel file
      - temperature data from an Excel file
      - groundwater chemistry/level data from an Excel file
      - Dendrochemical XRF data from .npy files
      - Dendrochemical LA-ICP-MS data from .npy files

    After loading, the user clicks "Next" to select the dating folder
    and the sapwood/heartwood limit file, then enters a second dialog
    (UserChoicesVizualisation) offering:
      - Mean concentration per year (profiles)
      - Mean concentration for a year window (lines)
      - Statistical Treatements (Correl Matrix, PCA, etc.)
      - XRF / LA-ICP-MS comparison (if both were loaded)
      - Comparison with meteorological data (if loaded)

    Two nested QWidget subclasses are defined:
      - Vizualisation_data: the main data-loading and routing widget.
      - UserChoicesVizualisation: the secondary action-menu widget.
"""


import numpy as np
import pandas as pd
import os

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QWidget, QFileDialog, QDesktopWidget,
    QDialog, QGroupBox, QFrame, QMessageBox
)
from PyQt5.QtCore import Qt

from LAICPMS_merge import parse_line_name, sample_id, merge_lines
from weather_processing import weather_processing
from selection_folder_dating import SelectFolderDating
from selection_file_sapwood_heartwood_boundary import SelectFileLimit

from Annual_mean_profiles import AnnualMeanProfiles
from Year_window_statistics import YearWindowStats
from statistical_treatment import UserChoicesStatTreatment
from units import detect_unit, save_unit, reset_units, MIXED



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
        border: 1px solid #d0d7de;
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
        background-color: orange;
    }
    QPushButton:disabled {
        background-color: #94a3b8;
    }
"""

_BUTTON_NEXT_STYLE = """
    QPushButton {
        background-color: green;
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

_STATUS_LABEL_STYLE = """
    QLabel {
        font-size: 12px;
        padding: 4px 10px;
        border-radius: 4px;
    }
"""

_STATUS_LOADED = "✅ {name} loaded"
_STATUS_EMPTY = "⬜ {name} not loaded"


class Vizualisation_data(QDialog):
    """Main widget for loading data sources and routing to visualisation."""

    def __init__(self):
        super().__init__()

        # Data containers
        self.parameters = []
        self.dict_XRF = {}
        self.dict_LAICPMS = {}
        self.df_rain = pd.DataFrame()
        self.dict_piezo = {}

        # Units (ppm / cps) are detected again at each loading
        reset_units()

        # Build the UI
        self.data_selection()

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

    def data_selection(self):
        """Build the main data-selection UI with grouped sections."""
        self.setWindowTitle("ARGOS — Data Selection")
        self.setGeometry(300, 300, 720, 680)
        self.setStyleSheet(_WINDOW_STYLE + _GROUPBOX_STYLE)
        self._center_window()

        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(12)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Title 
        title = QLabel("Data Selection")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 20px; font-weight: bold; color: #1e293b; "
            "padding: 8px;"
        )
        main_layout.addWidget(title)

        # Group 1: Meteorological data 
        group_meteo = QGroupBox("Environmental Data")
        layout_meteo = QVBoxLayout(group_meteo)
        layout_meteo.setSpacing(8)

        self.rainfall_btn = self._make_button(
            "Load Rainfall Data",
            "Select an Excel (.xlsx) file containing rainfall measurements."
        )
        self.rainfall_btn.clicked.connect(self.on_rainfall_clicked)
        layout_meteo.addWidget(self.rainfall_btn)
        
        self.temperature_btn = self._make_button(
            "Load Temperature Data",
            "Select an Excel (.xlsx) file containing temperature measurements."
        )
        self.temperature_btn.clicked.connect(self.on_temperature_clicked)
        layout_meteo.addWidget(self.temperature_btn)

        self.piezo_btn = self._make_button(
            "Load Piezometric Data",
            "Select an Excel (.xlsx) file containing piezometer measurements."
        )
        self.piezo_btn.clicked.connect(self.on_piezo_clicked)
        layout_meteo.addWidget(self.piezo_btn)

        self.lbl_rain_status = QLabel(_STATUS_EMPTY.format(name="Rainfall"))
        self.lbl_rain_status.setStyleSheet(_STATUS_LABEL_STYLE)
        layout_meteo.addWidget(self.lbl_rain_status)
        
        self.lbl_temperature_status = QLabel(_STATUS_EMPTY.format(name="Temperature"))
        self.lbl_temperature_status.setStyleSheet(_STATUS_LABEL_STYLE)
        layout_meteo.addWidget(self.lbl_temperature_status)

        self.lbl_piezo_status = QLabel(_STATUS_EMPTY.format(name="Piezometry"))
        self.lbl_piezo_status.setStyleSheet(_STATUS_LABEL_STYLE)
        layout_meteo.addWidget(self.lbl_piezo_status)

        main_layout.addWidget(group_meteo)

        # Group 2: Dendrochemical data 
        group_dendro = QGroupBox("Dendrochemical Data")
        layout_dendro = QVBoxLayout(group_dendro)
        layout_dendro.setSpacing(8)

        self.XRF_btn = self._make_button(
            "Load XRF Data",
            "Select one or more .npy files containing XRF dendrochemical data."
        )
        self.XRF_btn.clicked.connect(self.on_XRF_clicked)
        layout_dendro.addWidget(self.XRF_btn)

        self.laser_btn = self._make_button(
            "Load LA-ICP-MS Data",
            "Select one or more .npy files containing LA-ICP-MS data. "
            "Multi-part samples will be merged automatically."
        )
        self.laser_btn.clicked.connect(self.on_LAICPMS_clicked)
        layout_dendro.addWidget(self.laser_btn)

        self.lbl_xrf_status = QLabel(_STATUS_EMPTY.format(name="XRF"))
        self.lbl_xrf_status.setStyleSheet(_STATUS_LABEL_STYLE)
        layout_dendro.addWidget(self.lbl_xrf_status)

        self.lbl_laicpms_status = QLabel(
            _STATUS_EMPTY.format(name="LA-ICP-MS")
        )
        self.lbl_laicpms_status.setStyleSheet(_STATUS_LABEL_STYLE)
        layout_dendro.addWidget(self.lbl_laicpms_status)

        main_layout.addWidget(group_dendro)

        # Separator 
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #cbd5e1;")
        main_layout.addWidget(sep)

        # Action buttons 
        layout_actions = QHBoxLayout()
        layout_actions.setSpacing(12)

        self.plot_btt = self._make_button(
            "Next",
            "Proceed to dating selection and visualisation options. "
            "At least one dendrochemical dataset must be loaded.",
            style=_BUTTON_NEXT_STYLE, fixed_w=300, fixed_h=52
        )
        self.plot_btt.clicked.connect(self.on_plot_clicked)
        layout_actions.addWidget(self.plot_btt)

        self.close_btn = self._make_button(
            "Close",
            "Exit the data selection dialog.",
            style=_BUTTON_CLOSE_STYLE, fixed_w=300, fixed_h=52
        )
        self.close_btn.clicked.connect(self.close)
        layout_actions.addWidget(self.close_btn)

        main_layout.addLayout(layout_actions)

        self.setLayout(main_layout)

    def _register_unit(self, technique, data):
        """
        Detect the unit (ppm / cps) of freshly loaded data, save it for
        the other modules and return it.  Warn the user if the files
        do not share the same unit.
        """
        unit = detect_unit(data, technique)
        save_unit(technique, unit)
        if unit == MIXED:
            QMessageBox.warning(
                self, "Mixed units",
                f"The {technique} files loaded do not all have the same "
                "unit (quantified ppm and raw cps).\n"
                "Load quantified and non-quantified files separately."
            )
        return unit

    def _update_status(self, label, name, loaded=True):
        """Update a status label to reflect loaded/not-loaded state."""
        if loaded:
            label.setText(_STATUS_LOADED.format(name=name))
            label.setStyleSheet(
                _STATUS_LABEL_STYLE +
                "background-color: #dcfce7; color: #166534;"
            )
        else:
            label.setText(_STATUS_EMPTY.format(name=name))
            label.setStyleSheet(_STATUS_LABEL_STYLE)

    # Rainfall 
    def on_rainfall_clicked(self):
        warning = weather_processing.information("rain")
        warning.exec()

        root = QWidget()
        root.hide()
        file_path, _ = QFileDialog.getOpenFileName(
            root,
            "Add the file containing rainfall data (.xlsx)",
            "",
            "Microsoft Excel spreadsheet (*.xlsx)"
        )

        if file_path:
            df = pd.read_excel(file_path)
            self.df_rain = df

            if 'rainfall' not in self.parameters:
                self.parameters.append('rainfall')

            np.save('df_rainfall_temp.npy', self.df_rain, allow_pickle=True)

            self._update_status(self.lbl_rain_status, "Rainfall", True)

            all_good = weather_processing.information("OK")
            all_good.exec()
            
    
    # Temperature 
    def on_temperature_clicked(self):
        warning = weather_processing.information("temperature")
        warning.exec()

        root = QWidget()
        root.hide()
        file_path, _ = QFileDialog.getOpenFileName(
            root,
            "Add the file containing temperature data (.xlsx)",
            "",
            "Microsoft Excel spreadsheet (*.xlsx)"
        )

        if file_path:
            df = pd.read_excel(file_path)
            self.df_rain = df

            if 'temperature' not in self.parameters:
                self.parameters.append('temperature')

            np.save('df_temperature_temp.npy', self.df_rain, allow_pickle=True)

            self._update_status(self.lbl_temperature_status, "Temperature", True)

            all_good = weather_processing.information("OK")
            all_good.exec()

    # Piezometry 
    def on_piezo_clicked(self):
        warning = weather_processing.information("piezo")
        warning.exec()

        root = QWidget()
        root.hide()
        file_path, _ = QFileDialog.getOpenFileName(
            root,
            "Add the file containing piezometric data (.xlsx)",
            "",
            "Microsoft Excel spreadsheet (*.xlsx)"
        )

        if file_path:
            df = pd.read_excel(file_path)

            list_col = list(df.columns)
            for name in df[list_col[0]]:
                if name not in self.dict_piezo.keys():
                    self.dict_piezo[name] = pd.DataFrame(columns=list_col[1:])

            name_col0 = str(df.columns[0])

            for line in range(len(df)):
                name_piezo = str(df.iloc[line, 0])
                nv_line = df.iloc[[line]].copy()
                nv_line.drop(name_col0, axis=1, inplace=True)
                self.dict_piezo[name_piezo] = pd.concat(
                    [self.dict_piezo[name_piezo], nv_line],
                    ignore_index=True
                )

            list_piezo_del = [
                piezo for piezo in self.dict_piezo.keys()
                if len(self.dict_piezo[piezo]) < 3
            ]
            for piezo in list_piezo_del:
                self.dict_piezo.pop(piezo, None)

            for df_piezo in self.dict_piezo.values():
                col_w_nan = df_piezo.columns[df_piezo.isnull().any()]
                for column in col_w_nan:
                    if df_piezo[column].isnull().sum() * 100 / \
                            df_piezo.shape[0] > 70:
                        df_piezo.drop(column, axis=1, inplace=True)

            if "piezometry" not in self.parameters:
                self.parameters.append("piezometry")

            np.save('df_piezo_temp.npy', self.dict_piezo, allow_pickle=True)

            self._update_status(self.lbl_piezo_status, "Piezometry", True)

            all_good = weather_processing.information("OK")
            all_good.exec()

    # XRF
    def on_XRF_clicked(self):
        warning = weather_processing.information("dendro")
        warning.exec()

        root = QWidget()
        root.hide()
        file_paths, _ = QFileDialog.getOpenFileNames(
            None,
            "Add files containing dendrochemical data (XRF) (.npy)",
            "",
            "NPY file (*.npy)"
        )

        if file_paths:
            self.dict_XRF = {}
            for file_path in file_paths:
                dico_temp = np.load(file_path, allow_pickle=True).tolist()
                self.dict_XRF.update(dico_temp)

            unit_xrf = self._register_unit("XRF", self.dict_XRF)

            if "XRF" not in self.parameters:
                self.parameters.append("XRF")

            np.save('XRF_dict_temp.npy', self.dict_XRF, allow_pickle=True)

            self._update_status(
                self.lbl_xrf_status,
                f"XRF{' (' + unit_xrf + ')' if unit_xrf else ''}", True
            )

            all_good = weather_processing.information("OK")
            all_good.exec()

    # LA-ICP-MS
    def on_LAICPMS_clicked(self):
        warning = weather_processing.information("dendro")
        warning.exec()

        root = QWidget()
        root.hide()
        file_paths, _ = QFileDialog.getOpenFileNames(
            None,
            "Add files containing dendrochemical data (LA-ICP-MS) (.npy)",
            "",
            "NPY file (*.npy)"
        )

        if file_paths:
            self.dict_LAICPMS = {}
            for file_path in file_paths:
                dico_temp = np.load(file_path, allow_pickle=True).tolist()
                self.dict_LAICPMS.update(dico_temp)

            # Read the unit before merging: merged DataFrames may lose
            # their metadata
            unit_la = self._register_unit("LA-ICP-MS", self.dict_LAICPMS)

            # Multi-part merging (shared with LAICPMS_graph and the export)
            self.name_spl = []
            for name in self.dict_LAICPMS:
                sample, orientation, part, _ = parse_line_name(name)
                sid = sample_id(sample, orientation)
                name_spl = f"{sid}_part_{part}" if part else sid
                if name_spl not in self.name_spl:
                    self.name_spl.append(name_spl)

            merged = merge_lines(self.dict_LAICPMS)
            self.quanti_sample_dict_merged = {}
            for (sample, orientation, line), df in merged['lines'].items():
                key = f"{sample_id(sample, orientation)}_merged - line_{line}"
                self.quanti_sample_dict_merged[key] = df
            for (sample, orientation, part), df in merged['part_means'].items():
                key = f"{sample_id(sample, orientation)}_part_{part} - Mean"
                self.quanti_sample_dict_merged[key] = df
            for (sample, orientation), df in merged['sample_means'].items():
                key = f"{sample_id(sample, orientation)}_merged - Mean"
                self.quanti_sample_dict_merged[key] = df

            self.dict_LAICPMS.update(self.quanti_sample_dict_merged)

            for sample, orientation in merged['sample_means']:
                merged_name = f"{sample_id(sample, orientation)}_merged"
                if merged_name not in self.name_spl:
                    self.name_spl.append(merged_name)

            dict_final = {}
            for name in self.name_spl:
                dict_final[name.strip()] = {}

            for name, df in self.dict_LAICPMS.items():
                parts = name.split(" - ")
                if len(parts) == 2:
                    sample, line = parts
                    line = line.replace("_quanti", "")
                    if sample in self.name_spl:
                        dict_final[sample][line] = df

            self.dict_LAICPMS = dict_final

            if "LA-ICP-MS" not in self.parameters:
                self.parameters.append("LA-ICP-MS")

            np.save('LAICPMS_dict_temp.npy', self.dict_LAICPMS,
                    allow_pickle=True)

            self._update_status(
                self.lbl_laicpms_status,
                f"LA-ICP-MS{' (' + unit_la + ')' if unit_la else ''}", True
            )

            all_good = weather_processing.information("OK")
            all_good.exec()

    # Next
    def on_plot_clicked(self):
        if "XRF" not in self.parameters and "LA-ICP-MS" not in self.parameters:
            absence = weather_processing.information("absence")
            absence.exec()
        else:
            SelectFolderDating()
            SelectFileLimit()

            self.choices_window = Vizualisation_data.UserChoicesVizualisation(
                self.parameters
            )
            self.choices_window.show()


    class UserChoicesVizualisation(QWidget):
        """Secondary dialog offering visualisation and comparison actions."""

        def __init__(self, list_parameter, parent=None):
            super().__init__(parent)

            self.list_parameter = list_parameter

            if "XRF" in self.list_parameter:
                self.dict_XRF = np.load(
                    "XRF_dict_temp.npy", allow_pickle=True
                ).tolist()

            if "LA-ICP-MS" in self.list_parameter:
                self.dict_LAICPMS = np.load(
                    "LAICPMS_dict_temp.npy", allow_pickle=True
                ).tolist()

            self.initUI()

        def initUI(self):
            self.setWindowTitle("ARGOS — Data Analysis")
            self.setStyleSheet(_WINDOW_STYLE + _GROUPBOX_STYLE)
            self.resize(760, 600)

            screen = QDesktopWidget().screenGeometry()
            x = (screen.width() - self.width()) // 2
            y = (screen.height() - self.height()) // 2
            self.move(x, y)

            # Main layout
            widget_principal = QWidget(self)
            layout_principal = QVBoxLayout(widget_principal)
            layout_principal.setSpacing(12)
            layout_principal.setContentsMargins(20, 20, 20, 20)

            # Title
            title = QLabel("Data Analysis")
            title.setAlignment(Qt.AlignCenter)
            title.setStyleSheet(
                "font-size: 20px; font-weight: bold; color: #1e293b; "
                "padding: 8px;"
            )
            layout_principal.addWidget(title)

            # Loaded-data summary
            loaded_str = "Loaded: " + ", ".join(self.list_parameter) \
                if self.list_parameter else "No data loaded"
            lbl_loaded = QLabel(loaded_str)
            lbl_loaded.setStyleSheet(
                "font-size: 12px; color: #475569; "
                "background-color: #e2e8f0; padding: 6px 12px; "
                "border-radius: 4px;"
            )
            lbl_loaded.setAlignment(Qt.AlignCenter)
            layout_principal.addWidget(lbl_loaded)

            # Group: Visualisation
            group_viz = QGroupBox("Visualisation")
            layout_viz = QVBoxLayout(group_viz)
            layout_viz.setSpacing(8)

            button1 = QPushButton(
                "Annual mean profile(s)", self
            )
            button1.setToolTip(
                "Display mean concentration(s) or intensities per year for the chosen "
                "element as profile plots."
            )
            button1.clicked.connect(self.on_button1_clicked)
            layout_viz.addWidget(button1)

            button2 = QPushButton(
                "Year-window statistics", self
            )
            button2.setToolTip(
                "Display mean concentration(s) or intensities for a chosen window "
                "as a table."
            )
            button2.clicked.connect(self.on_button2_clicked)
            layout_viz.addWidget(button2)

            for btn in (button1, button2):
                btn.setStyleSheet(_BUTTON_STYLE)
                btn.setFixedHeight(48)

            layout_principal.addWidget(group_viz)

            # Group: Analysis
            group_analysis = QGroupBox("Analysis")
            layout_analysis = QVBoxLayout(group_analysis)
            layout_analysis.setSpacing(8)

            button3 = QPushButton(
                "Statistical treatments "
                "(Correlation, PCA, Lagged correlation, etc.)",
                self
            )
            button3.setToolTip(
                "Launch statistical analysis tools: correlation matrices, "
                "PCA, lagged correlation, etc."
            )
            button3.clicked.connect(self.on_button3_clicked)
            layout_analysis.addWidget(button3)

            button3.setStyleSheet(_BUTTON_STYLE)
            button3.setFixedHeight(48)

            # Conditional: XRF / LA-ICP-MS comparison
            if ("XRF" in self.list_parameter
                    and "LA-ICP-MS" in self.list_parameter):
                self.list_sample_comp = []    
                
                self.dict_LAICPMS = {
                   k.replace("_merged", "").replace("_fusion", ""): v 
                    for k, v in self.dict_LAICPMS.items()
                }
                self.dict_XRF = {
                    k.replace("_merged", "").replace("_fusion", ""): v 
                    for k, v in self.dict_XRF.items()
                    }
                
                self.list_sample_comp = [    
                    spl for spl in self.dict_XRF.keys()    
                    if spl in self.dict_LAICPMS]

                if self.list_sample_comp:
                    self.comp_btt = QPushButton(
                        "XRF / LA-ICP-MS Comparison", self
                    )
                    self.comp_btt.setToolTip(
                        "Compare XRF and LA-ICP-MS measurements for "
                        "samples present in both datasets "
                        "(units shown on each graph)."
                    )
                    self.comp_btt.clicked.connect(self.on_comp_clicked)
                    layout_analysis.addWidget(self.comp_btt)
                    self.comp_btt.setStyleSheet(_BUTTON_STYLE)
                    self.comp_btt.setFixedHeight(48)

            # Conditional: meteorological comparison
            if ("rainfall" in self.list_parameter
                    or "piezometry" in self.list_parameter or "temperature" in self.list_parameter):
                self.meteo_btt = QPushButton(
                    "Comparison with Environmental Data", self
                )
                self.meteo_btt.setToolTip(
                    "Compare dendrochemical concentrations with rainfall, temperature "
                    "or piezometric data."
                )
                self.meteo_btt.clicked.connect(self.on_meteo_clicked)
                layout_analysis.addWidget(self.meteo_btt)
                self.meteo_btt.setStyleSheet(_BUTTON_STYLE)
                self.meteo_btt.setFixedHeight(48)

            layout_principal.addWidget(group_analysis)

            # Separator
            sep = QFrame()
            sep.setFrameShape(QFrame.HLine)
            sep.setStyleSheet("color: #cbd5e1;")
            layout_principal.addWidget(sep)

            # Close button
            button4 = QPushButton("Close", self)
            button4.setToolTip("Close this dialog.")
            button4.clicked.connect(self.on_button4_clicked)
            button4.setStyleSheet(_BUTTON_CLOSE_STYLE)
            button4.setFixedHeight(48)
            layout_principal.addWidget(button4)

            self.setLayout(layout_principal)

        # Button handlers

        def on_button1_clicked(self):
            if os.path.exists("path_folder_dating.npy"):
                self.mean_year = AnnualMeanProfiles(
                    self.list_parameter
                )
                self.mean_year.show()
                self.mean_year.exec_()
            else:
                self.data_miss = weather_processing.information("dating")
                self.data_miss.exec()
                self.close()

        def on_button2_clicked(self):
            if os.path.exists("path_folder_dating.npy"):
                Mean_periode = YearWindowStats(
                    self.list_parameter
                )
                Mean_periode.exec_()
            else:
                data_miss = weather_processing.information("dating")
                data_miss.exec()
                self.close()

        def on_button3_clicked(self):
            if os.path.exists("path_folder_dating.npy"):
                self.Stat = UserChoicesStatTreatment(
                    self.list_parameter
                )
                self.Stat.show()
            else:
                data_miss = weather_processing.information("dating")
                data_miss.exec()
                self.close()

        def on_button4_clicked(self):
            self.close()

        def on_comp_clicked(self):
            self.spl = weather_processing.choise_sample(
                self.list_sample_comp, "comparison", self.list_parameter
            )
            self.spl.show()


        def on_meteo_clicked(self):
            if os.path.exists("path_folder_dating.npy"):
                if ("XRF" in self.list_parameter
                        and "LA-ICP-MS" not in self.list_parameter):
                    self.list_spl = list(self.dict_XRF.keys())
                elif ("XRF" not in self.list_parameter
                      and "LA-ICP-MS" in self.list_parameter):
                    self.list_spl = list(self.dict_LAICPMS.keys())
                else:
                    self.list_spl = []
                    for name in self.dict_XRF.keys():
                        if name not in self.list_spl:
                            self.list_spl.append(name)
                    for name in self.dict_LAICPMS.keys():
                        if name not in self.list_spl:
                            self.list_spl.append(name)

                self.spl = weather_processing.choise_sample(
                    self.list_spl, "weather", self.list_parameter
                )
                self.spl.show()
            else:
                data_miss = weather_processing.information("dating")
                data_miss.exec()
                self.close()