# -*- coding: utf-8 -*-
"""
Meteorological and Dendrochemical Data Comparison Module
Created on Wed June 26 10:02 2023
Author: Miléna

Description:
    This module is the main entry point for comparing dendrochemical data
    (XRF or LA-ICP-MS) with meteorological/piezometric data.

    The workflow is as follows:
      1. Load data sources: rainfall,temperature piezometry, XRF, LA-ICP-MS,
         and the sapwood/heartwood limit file.
      2. After loading, the user clicks "Next" to select the dating
         folder and enter the "decision" dialog.
      3. The decision dialog offers two comparison modes:
         - XRF / LA-ICP-MS comparison (if both datasets share samples)
         - Comparison with meteorological data (if rainfall or temperature or
           piezometry was loaded)
      4. The user selects a sample (choise_sample), then optionally a
         piezometer (choix_piezo), and finally the parameters to plot
         (choise_parameter).
      5. The plot window offers interactive transforms: Log, Norm,
         Annual mean (mean per year), BRUT (raw), and a dating toggle.
         The sapwood/heartwood boundary year (from
         dict_sapwood_heartwood_boundary.npy) is drawn as a dark red
         dashed line; its year label stays visible when the dating
         lines are hidden.

    Nested classes:
      - information:   generic warning/message dialog.
      - decision:      choice between comparison modes.
      - choise_sample:     sample selection dialog.
      - choise_parameter: parameter selection + matplotlib plotting.

"""

import os
import re
import glob
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.widgets import RadioButtons, Button

from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtWidgets import (
    QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QGroupBox,
    QDialog, QWidget, QDesktopWidget, QComboBox, QListView)
from PyQt5.QtCore import Qt
from LAICPMS_merge import boundary_year

from units import get_unit, unit_suffix, axis_label

_BUTTON_STYLE_LARGE = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        font-size: 24px;
    }
    QPushButton:hover {
        background-color: orange;
    }
'''

_BUTTON_STYLE_SMALL = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        font-size: 14px;
    }
    QPushButton:hover {
        background-color: orange;
    }
'''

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
    
"""




_COMBO_BOX_STYLE = '''
    QComboBox {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
    }
    QComboBox:hover {
        background-color: orange;
    }
'''

_GROUP_BOX_STYLE = '''
    QGroupBox {
        background-color: lightblue;
        border: 1px solid darkblue;
        border-radius: 10px;
        margin-top: 10px;
        padding: 10px;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top center;
        padding: 0 3px;
        text-align: center;
    }
'''


class MultiSelectComboBox(QWidget):
    def __init__(self, items):
        super(MultiSelectComboBox, self).__init__()

        self.model = QStandardItemModel()
        self.max_selections = 5

        for itemText in items:
            item = QStandardItem(itemText)
            item.setCheckable(True)
            self.model.appendRow(item)

        self.list_view = QListView()
        self.list_view.setModel(self.model)

        self.button_validate = QPushButton("Validate")
        self.button_validate.clicked.connect(self.on_validate_clicked)

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_view)
        layout.addWidget(self.button_validate)

    def on_validate_clicked(self):

        self.selected_items = self.get_selected_items()

        if len(self.selected_items) > self.max_selections:

            # Disable the extra checkboxes

            for row in range(self.model.rowCount()):

                item = self.model.item(row)

                if item.checkState() != Qt.Checked:
                    item.setEnabled(False)

    def get_selected_items(self):

        selected_items = []

        for row in range(self.model.rowCount()):

            item = self.model.item(row)

            if item.checkState() == Qt.Checked:
                selected_items.append(item.text())

        return selected_items[:self.max_selections]


class weather_processing(QWidget):
    """
    Main widget for loading data sources and routing to comparison modules.

    Presents buttons to load rainfall,temperature, piezometry, XRF, LA-ICP-MS,
    and sapwood/heartwood limit data.  Once at least one dendrochemical
    dataset is loaded, the user clicks "Next" to open the dating
    folder selector and the decision dialog.

    Attributes
    ----------
    parameters : list[str]
        Labels of the data types that have been loaded so far.
    dict_XRF : dict
        Loaded XRF data dictionary.
    dict_LAICPMS : dict
        Loaded LA-ICP-MS data dictionary (after multi-part merging).
    df_rain : pd.DataFrame
        Loaded rainfall data.
    df_temperature : pd.Dataframe
        Loaded temperature data
    dict_piezo : dict[str, pd.DataFrame]
        Loaded piezometry data, one DataFrame per piezometer.
    dict_limit : dict[str, int]
        Loaded sapwood/heartwood limit years, keyed by sample name.

    Methods
    -------
    initUI():
        Build the main UI with data-loading buttons.
    on_rainfall_clicked():
        Load a rainfall Excel file.
    on_temperature_clicked():
        Load a temperature Excel file.
    on_piezo_clicked():
        Load a piezometry Excel file and clean it.
    on_XRF_clicked():
        Load an XRF .npy file.
    on_LAICPMS_clicked():
        Load a LA-ICP-MS .npy file and merge multi-part samples.
    on_limit_clicked():
        Load a sapwood/heartwood limit Excel file.
    on_plot_clicked():
        Check that dendrochemical data is loaded, then open the
        dating selector and the decision dialog.
    """

    class information(QDialog):
        """
        Generic warning or information dialog.

        The displayed message depends on ``msg_type``.

        Supported message types:
        - "rain":     rainfall file format reminder
        - "temperature" : temperature file format reminder
        - "OK":       data successfully loaded
        - "piezo":     piezometry file format reminder
        - "dendro":    dendrochemical data format reminder
        - "limit":    sapwood/heartwood limit format reminder
        - "absence":   no dendrochemical data loaded
        - "weather":     no dating data found — meteo comparison impossible
        - "dating":  no dating data loaded — program cannot run
        """

        def __init__(self, msg_type):
            """
            Parameters
            ----------
            msg_type : str
                Identifier selecting which message to display.
            """
            super().__init__()
            self.setWindowTitle("Warning")
            self.setGeometry(200, 200, 400, 200)
            layout = QVBoxLayout()

            if msg_type == "rain":
                message_label = QLabel(
                    "WARNING: rainfall data must be an Excel file (.xlsx)\n"
                    "with the first column for years and the second for "
                    "rainfall values"
                )
            elif msg_type == "OK":
                message_label = QLabel("Data successfully loaded !")
                
            elif msg_type == "temperature":
                message_label = QLabel(
                    "WARNING: temperature data must be an Excel file (.xlsx)\n"
                    "with the first column for years and the second for "
                    "temperature values"
                )            
            elif msg_type == "piezo":
                message_label = QLabel(
                    "WARNING: piezometric data must be an Excel file (.xlsx)\n"
                    "with the first column for piezometer names, the second "
                    "for years, and subsequent columns for parameters"
                )
            elif msg_type == "dendro":
                message_label = QLabel(
                    "WARNING: dendrochemical data must be the files saved "
                    "by the application"
                )
            elif msg_type == "limit":
                message_label = QLabel(
                    "WARNING: limit data must be an Excel file (.xlsx)\n"
                    "with the first column for sample names and the second "
                    "for the year of the sapwood/heartwood limit"
                )
            elif msg_type == "absence":
                message_label = QLabel(
                    "WARNING: No dendrochemical data has been loaded"
                )
            elif msg_type == "weather":
                message_label = QLabel(
                    "ERROR: No dating data found\n"
                    "Comparison with meteorological data is impossible"
                )
            elif msg_type == "dating":
                message_label = QLabel(
                    "ERROR: No dating data has been loaded\n"
                    "The program cannot run"
                )

            message_label.setStyleSheet("font-size: 24px; color: black;")
            message_label.setAlignment(Qt.AlignHCenter)
            layout.addWidget(message_label)

            ok_button = QPushButton("Ok")
            ok_button.clicked.connect(self.close)
            layout.addWidget(ok_button)

            self.setLayout(layout)

    class choise_sample(QWidget):
        """
        Dialog for selecting the sample to analyse.

        Attributes
        ----------
        element : list[str]
            List of available samples.
        choix : str
            Comparison mode ("comparison" or "weather").
        list_parameter : list[str]
            Labels of loaded data types and elements.
        selected_sample : str
            Currently selected sample.

        Methods
        -------
        on_validate_clicked_sample():
            Record the user's sample selection.
        on_next_clicked():
            Build the parameter list and launch the next dialog.
        """

        def __init__(self, list_ech, choix, list_parameter):
            """
            Parameters
            ----------
            list_ech : list[str]
                List of available samples.
            choix : str
                Comparison mode ("comparison" or "weather").
            list_parameter : list[str]
                Labels of loaded data types.
            """
            super().__init__()
            self.setWindowTitle("Sample selection")

            self.element = list_ech
            self.choix = choix
            self.list_parameter = list_parameter

            # Widgets
            self.selected_sample = self.element[0]  # Default selection
            self.combo_box = QComboBox(self)
            self.combo_box.addItems(self.element)
            self.combo_box.setStyleSheet(_COMBO_BOX_STYLE)

            self.button_validate = QPushButton("Validate")
            self.button_validate.clicked.connect(self.on_validate_clicked_sample)

            self.next_button = QPushButton("Next", self)
            self.next_button.clicked.connect(self.on_next_clicked)

            self.Close_button = QPushButton("Close", self)
            self.Close_button.clicked.connect(self.close)

            self.next_button.setStyleSheet(_BUTTON_STYLE_SMALL)
            self.Close_button.setStyleSheet(_BUTTON_CLOSE_STYLE)
            self.next_button.setFixedSize(200, 80)
            self.Close_button.setFixedSize(200, 80)

            # Message box
            self.message_group_box = QGroupBox(self)
            self.message_group_box.setStyleSheet(_GROUP_BOX_STYLE)

            message_label = QLabel(
                "Select the sample whose concentrations (ppm) or "
                "intensities (cps) will be plotted against distance (mm)\n"
                "WARNING: you must validate afterwards!"
            )
            info_label = QLabel("Note: press Close to close the program/window", self)
            info_label.setStyleSheet("font-size: 10px; color: gray;")
            message_label.setStyleSheet("font-size: 15px")
            message_label.setAlignment(Qt.AlignCenter)

            # Layout
            layout_main = QVBoxLayout()
            layout_msg = QVBoxLayout(self.message_group_box)
            layout_msg.addWidget(message_label)

            layout_main.addWidget(self.message_group_box)
            layout_main.addWidget(self.combo_box)
            layout_main.addWidget(self.button_validate)

            hlayout = QHBoxLayout()
            hlayout.addWidget(self.next_button)
            hlayout.addWidget(self.Close_button)
            layout_main.addLayout(hlayout)
            layout_main.addWidget(info_label)

            self.setLayout(layout_main)
            self.resize(700, 300)
            self.lines_visible = True

        def on_validate_clicked_sample(self):
            """Record the sample selected by the user."""
            self.selected_sample = self.combo_box.currentText()
            self.selected_sample = self.selected_sample.replace("_merged", "").replace("_fusion", "")

        def on_next_clicked(self):
            """
            Build the parameter list with measured elements and launch
            the next dialog (choix_piezo or choise_parameter).
            """
            list_element_XRF = []
            list_element_LAICPMS = []
            self.parameters = []

            if "XRF" in self.list_parameter:
                self.dict_XRF = np.load("XRF_dict_temp.npy", allow_pickle=True).tolist()
                self.dict_XRF = {
                    k.replace("_merged", "").replace("_fusion", ""): v
                    for k, v in self.dict_XRF.items()
                }
                if self.selected_sample in self.dict_XRF:
                    sample_data = self.dict_XRF[self.selected_sample]
                    list_element_XRF = list(next(iter(sample_data.values())).columns) if sample_data else []

            if "LA-ICP-MS" in self.list_parameter:
                self.dict_LAICPMS = np.load("LAICPMS_dict_temp.npy", allow_pickle=True).tolist()
                self.dict_LAICPMS = {
                    k.replace("_merged", "").replace("_fusion", ""): v
                    for k, v in self.dict_LAICPMS.items()
                }

                if self.selected_sample in self.dict_LAICPMS.keys():
                    sample_data2 = self.dict_LAICPMS[self.selected_sample]
                    list_element_LAICPMS = list(next(iter(sample_data2.values())).columns) if sample_data2 else []

            if self.choix == "comparison":
                # Keep only elements common to both methods
                # self.list_parameter = ["XRF", "LA-ICP-MS"]
                for isotope in list_element_LAICPMS:
                    elt = re.sub(r'[^a-zA-Z]', '', isotope)
                    if elt in list_element_XRF:
                        self.parameters.append(isotope)
            else:
                # Meteorological comparison: tag each element with its method
                for elt in list_element_XRF:
                    self.parameters.append(elt + "_XRF")
                for elt in list_element_LAICPMS:
                    self.parameters.append(elt + "_LA-ICP-MS")

            if "piezometry" in self.list_parameter and self.choix == "weather":
                self.nxt_window = weather_processing.choix_piezo(self.selected_sample, self.list_parameter, self.choix,
                                                                 self.parameters)
            else:
                self.nxt_window = weather_processing.choise_parameter(self.selected_sample, self.list_parameter,
                                                                      self.choix, self.parameters)

            self.nxt_window.show()
            # self.close()

    class choise_parameter(QWidget):
        """
        Dialog for selecting parameters/elements and plotting them.

        Provides combo boxes for selecting the scan line (XRF and/or
        LA-ICP-MS), a multi-select combo for elements/parameters, and
        a plot button that launches a matplotlib figure with interactive
        transforms (Log, Norm, Annual mean, BRUT, dating toggle).

        Attributes
        ----------
        selected_sample : str
            Name of the selected sample.
        list_parameter : list[str]
            List of loaded parameters
        choix : str
            Comparison mode ("comparison" or "weather").
        parameters: list[str]
            List of selectable parameters/elements.
        dict_XRF : dict
            XRF data loaded from the temporary .npy file.
        dict_LAICPMS : dict
            LA-ICP-MS data loaded from the temporary .npy file.
        dict_limit : dict[str, int]
            Sapwood/heartwood boundary years per "<sample>_<orientation>"
            key, loaded from dict_sapwood_heartwood_boundary.npy.
        box_chargee : list[str]
            Labels of active combo boxes ("XRF" and/or "LAICPMS").
        dict_plot : dict
            Raw plot data: ``{legend: (distance, concentration, ax_index, parameter)}``
        dict_plot_now : dict
            Current plot state (after transforms).
        line_handles : list
            Matplotlib line handles for dating vertical lines.

        Methods
        -------
        on_validate_clicked():
            Record the selected elements.
        plot_graph():
            Build and display the matplotlib figure.
        apply_log_transform(event):
            Apply log10 transform to the selected axis.
        apply_norm_transform(event):
            Apply max-normalisation to the selected axis.
        mean_year(event):
            Replace the curve with the per-year mean.
        toggle_lines(event):
            Toggle the visibility of dating vertical lines.
        _get_boundary_year(name):
            Return the sapwood/heartwood boundary year for a sample name.
        _draw_dating_lines(ax):
            Draw dating vertical lines and year labels on an axis.
        """

        def __init__(self, selected_sample, liste_parameter, choix, parameters):
            """
            Parameters
            ----------
            selected_sample : str
                Name of the selected sample.
            liste_parameter : list[str]
                List of loaded parameters.
            choix : str
                Comparison mode ("comparison" or "weather").
            parameters : list[str]
                List of selectable parameters/elements.
            """
            super().__init__()
            self.selected_sample = selected_sample
            self.list_parameter = liste_parameter
            self.choix = choix
            self.parameters = parameters
            self.dict_XRF = {}
            self.dict_LAICPMS = {}

            # Units of the dendrochemical data (ppm / cps)
            self.unit_XRF = get_unit("XRF")
            self.unit_LAICPMS = get_unit("LA-ICP-MS")

            # Load saved data from temporary files

            for parameter in self.list_parameter:
                if parameter == "rainfall" and self.choix == "weather":
                    self.df_rain = pd.DataFrame(
                        np.load("df_rainfall_temp.npy", allow_pickle=True)
                    )
                    self.parameters.append("rainfall")
                    
                elif parameter == "temperature" and self.choix == "weather":
                    self.df_temperature = pd.DataFrame(
                        np.load("df_temperature_temp.npy", allow_pickle=True)
                    )
                    self.parameters.append("temperature")

                elif parameter == "piezometry":
                    self.df_piezo = pd.read_pickle("df_piezo_temp.pkl")

                elif parameter == "XRF":
                    self.dict_XRF = np.load("XRF_dict_temp.npy", allow_pickle=True).tolist()
                    self.dict_XRF = {
                        k.replace("_merged", "").replace("_fusion", ""): v
                        for k, v in self.dict_XRF.items()
                    }
                elif parameter == "LA-ICP-MS":
                    self.dict_LAICPMS = np.load("LAICPMS_dict_temp.npy", allow_pickle=True).tolist()
                    self.dict_LAICPMS = {
                        k.replace("_merged", "").replace("_fusion", ""): v
                        for k, v in self.dict_LAICPMS.items()
                    }

            # Load sapwood/heartwood boundary years
            try:
                self.dict_limit = np.load(
                    "dict_sapwood_heartwood_boundary.npy", allow_pickle=True
                ).item()
            except (FileNotFoundError, OSError):
                self.dict_limit = {}

            # Remove non-plottable parameters from the list
            parameters = self.parameters.copy()
            for parameter in self.parameters:
                param = parameter.split("_")[0]
                if param == "distance(mm)" or param.lower() in ("année", "annee", "year"):
                    parameters.remove(parameter)
            self.parameters = parameters

            # Build the UI
            self._build_ui()

        def _build_ui(self):
            """Create combo boxes, multi-select, and action buttons."""
            self.layout2 = QHBoxLayout()
            self.label_msg_box = QGroupBox(self)
            self.layout2bis = QHBoxLayout(self.label_msg_box)

            self.box_chargee = []

            if self.dict_XRF and self.selected_sample in self.dict_XRF.keys():
                self.combo_box_XRF = QComboBox(self)
                self.combo_box_XRF.addItems(self.dict_XRF[self.selected_sample].keys())
                self.combo_box_XRF.setStyleSheet(_COMBO_BOX_STYLE)
                self.layout2.addWidget(self.combo_box_XRF)
                label_XRF = QLabel("XRF", self)
                label_XRF.setStyleSheet("font-size: 12px; color: black;")
                self.layout2bis.addWidget(label_XRF)
                self.box_chargee.append("XRF")

            if self.dict_LAICPMS and self.selected_sample in self.dict_LAICPMS.keys():
                self.combo_box_LAICPMS = QComboBox(self)
                self.combo_box_LAICPMS.addItems(self.dict_LAICPMS[self.selected_sample].keys())
                self.combo_box_LAICPMS.setStyleSheet(_COMBO_BOX_STYLE)
                self.layout2.addWidget(self.combo_box_LAICPMS)
                label_LAICPMS = QLabel("LA-ICP-MS", self)
                label_LAICPMS.setStyleSheet("font-size: 12px; color: black;")
                self.layout2bis.addWidget(label_LAICPMS)
                self.box_chargee.append("LAICPMS")

            self.multi_select_combo = MultiSelectComboBox(self.parameters)
            self.multi_select_combo.button_validate.clicked.connect(self.on_validate_clicked)

            self.plot_button = QPushButton("Plot", self)
            self.plot_button.clicked.connect(self.plot_graph)

            self.Close_button = QPushButton("Close", self)
            self.Close_button.clicked.connect(self.close)

            # Message box
            self.message_group_box = QGroupBox(self)
            self.message_group_box.setStyleSheet(_GROUP_BOX_STYLE)

            message_label = QLabel(
                "Select the line and elements or parameters "
                "(max 5 for meteorological comparison, max 2 for method "
                "comparison) whose concentrations (ppm) or intensities "
                "(cps) will be plotted against distance (mm)\n"
                "WARNING: you must validate afterwards!\n"
            )
            info_label = QLabel("Note: press Close to close the program/window", self)
            info_label.setStyleSheet("font-size: 10px; color: gray;")
            message_label.setStyleSheet("font-size: 15px")
            message_label.setAlignment(Qt.AlignCenter)

            # Assemble layout
            self.layout_graph_choix_elt = QVBoxLayout()

            self.layout1 = QVBoxLayout(self.message_group_box)
            self.layout1.addWidget(message_label)
            self.layout_graph_choix_elt.addWidget(self.message_group_box)

            self.layout_graph_choix_elt.addWidget(self.label_msg_box)
            self.layout_graph_choix_elt.addLayout(self.layout2)
            self.layout_graph_choix_elt.addWidget(self.multi_select_combo)

            layout5 = QHBoxLayout()
            layout5.addWidget(self.plot_button)
            layout5.addWidget(self.Close_button)
            self.layout_graph_choix_elt.addLayout(layout5)
            self.layout_graph_choix_elt.addWidget(info_label)

            self.plot_button.setStyleSheet(_BUTTON_STYLE_SMALL)
            self.Close_button.setStyleSheet(_BUTTON_CLOSE_STYLE)
            self.plot_button.setFixedSize(200, 80)
            self.Close_button.setFixedSize(200, 80)

            self.setLayout(self.layout_graph_choix_elt)
            self.resize(1000, 800)
            self.lines_visible = True

        def _get_boundary_year(self, name):
            """Sapwood/heartwood boundary year of name (French or
            English orientation), or None. See LAICPMS_merge.boundary_year."""
            return boundary_year(getattr(self, 'dict_limit', None), name)

        def _apply_xlabel(self, ax):
            """
            Set the 'Distance (mm)' x-axis label, only on the bottom axis
            when several graphs are stacked.
            """
            axes_list = self.ax if isinstance(self.ax, np.ndarray) else [self.ax]
            if ax is axes_list[-1]:
                ax.set_xlabel('Distance (mm)')

        def _draw_dating_lines(self, ax):
            """
            Draw vertical dating lines and year labels on the given axis.

            The sapwood/heartwood limit year is drawn as a dark red dashed
            line (its year label stays visible when the lines are hidden);
            all other years are drawn as red dashed lines.
            """
            if not isinstance(self.dating, pd.DataFrame) or self.dating.empty:
                return

            min_distance = np.min(self.dist_tot)
            max_distance = np.max(self.dist_tot)
            mask = (self.dating.iloc[:, 1] >= min_distance) & \
                   (self.dating.iloc[:, 1] <= max_distance)
            filtered_dating = self.dating[mask]

            trans = transforms.blended_transform_factory(
                ax.transData, ax.transAxes
            )

            for value, label in zip(
                    filtered_dating.iloc[:, 1], filtered_dating.iloc[:, 0]
            ):
                is_boundary = (self.yr_lim is not None
                               and int(label) == self.yr_lim)
                if is_boundary:
                    line_handle = ax.axvline(
                        x=value, color='darkred', linestyle='--',
                        linewidth=2, zorder=5, visible=self.lines_visible
                    )
                    ax.text(
                        value, 1.01, int(label), color='darkred', fontsize=10,
                        fontweight='bold', ha='center', va='bottom',
                        rotation=90, transform=trans
                    )
                else:
                    line_handle = ax.axvline(
                        x=value, color='red', linestyle='--',
                        visible=self.lines_visible
                    )
                    ax.text(
                        value, 1.01, int(label), color='black', fontsize=10,
                        ha='center', va='bottom', rotation=90, transform=trans
                    )
                self.line_handles.append(line_handle)

        def on_validate_clicked(self):
            """Record the elements selected by the user."""
            self.selected_elts = self.multi_select_combo.get_selected_items()

        def plot_graph(self):
            """Build and display the matplotlib figure with all selected curves."""
            # Load dating data
            Sample = re.split(r'[_\s]+', self.selected_sample)[0]

            match_orientation = re.search(
                r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
                self.selected_sample, re.IGNORECASE
            )
            orientation = (
                match_orientation.group(1).capitalize()
                if match_orientation else None
            )

            try:
                dossier = np.load(
                    "path_folder_dating.npy", allow_pickle=True
                ).item()
                if orientation:
                    fichiers = glob.glob(
                        os.path.join(dossier, f"*{Sample}*{orientation}*.xls*")
                    )
                    if not fichiers:
                        fichiers = glob.glob(
                            os.path.join(dossier, f"*{Sample}*.xls*")
                        )
                else:
                    fichiers = glob.glob(
                        os.path.join(dossier, f"*{Sample}*.xls*")
                    )
                self.dating = pd.read_excel(fichiers[0]) if fichiers else None
            except (FileNotFoundError, OSError):
                self.dating = None

            if self.dating is None:
                error = weather_processing.information("weather")
                error.exec()
                self.close()
                return

            # Build dating lookup dictionary
            self.dico_dating = {}
            for i in range(len(self.dating)):
                self.dico_dating[self.dating.iloc[i, 0]] = self.dating.iloc[i, 1]

            # Retrieve the selected scan line(s) and total distance
            if "XRF" in self.box_chargee:
                self.line_name_XRF = self.combo_box_XRF.currentText()
                self.data_XRF = self.dict_XRF[self.selected_sample][self.line_name_XRF]
                B = self.dict_XRF[self.selected_sample][self.line_name_XRF].transpose().values
                self.dist_tot = B[0]

            if "LAICPMS" in self.box_chargee:
                self.line_name_LAICPMS = self.combo_box_LAICPMS.currentText()
                self.data_LAICPMS = self.dict_LAICPMS[self.selected_sample][self.line_name_LAICPMS]
                B = self.dict_LAICPMS[self.selected_sample][self.line_name_LAICPMS].transpose().values
                self.dist_tot = B[0]

            nbr_element = len(self.selected_elts)

            screen_size = QDesktopWidget().screenGeometry(-1)
            max_width = screen_size.width()

            i = 0

            self.dict_plot = {}
            self.dict_plot_now = {}

            if self.choix == "weather":
                # Meteorological comparison mode
                self.fig, self.ax = plt.subplots(
                    nrows=nbr_element,
                    figsize=(max_width / 100, nbr_element * 2)
                )
                self.fig.subplots_adjust(hspace=0.5)

                for parameter in self.selected_elts:
                    DISTANCE = []
                    CONCENTRATION = []

                    if "_" in parameter:
                        param, indice = parameter.split("_")

                        if indice == "XRF":
                            element_index = self.dict_XRF[self.selected_sample][
                                self.line_name_XRF
                            ].columns.get_loc(param)
                            B = self.dict_XRF[self.selected_sample][
                                self.line_name_XRF
                            ].transpose().values
                            DISTANCE = B[0]
                            CONCENTRATION = B[element_index]
                            legende = (
                                f"XRF\n{self.line_name_XRF}\n"
                                f"{param}{unit_suffix(self.unit_XRF)}"
                            )

                        elif indice == "LA-ICP-MS":
                            element_index = self.dict_LAICPMS[self.selected_sample][
                                self.line_name_LAICPMS
                            ].columns.get_loc(param)
                            B = self.dict_LAICPMS[self.selected_sample][
                                self.line_name_LAICPMS
                            ].transpose().values
                            DISTANCE = B[0]
                            CONCENTRATION = B[element_index]
                            legende = (
                                f"LA-ICP-MS\n{self.line_name_LAICPMS}\n"
                                f"{param}{unit_suffix(self.unit_LAICPMS)}"
                            )

                        self.dict_plot[legende] = (DISTANCE, CONCENTRATION, i, parameter)
                        self.dict_plot_now[legende] = (DISTANCE, CONCENTRATION, i, parameter, None)

                    elif parameter == "rainfall":
                        B = list(
                            self.df_rain[self.df_rain.columns[1]].transpose().values
                        )
                        indice = 0
                        for annee in self.df_rain[self.df_rain.columns[0]]:
                            if annee in self.dico_dating.keys():
                                DISTANCE.append(self.dico_dating[annee])
                                CONCENTRATION.append(B[indice])
                            indice += 1

                        legende = "Cumulative\nrainfall\n(mm)"
                        self.dict_plot[legende] = (DISTANCE, CONCENTRATION, i, parameter)
                        self.dict_plot_now[legende] = (DISTANCE, CONCENTRATION, i, parameter, None)
                        
                    elif parameter == "temperature":
                        B = list(
                            self.df_temperature[self.df_temperature.columns[1]].transpose().values
                        )
                        indice = 0
                        for annee in self.df_temperature[self.df_temperature.columns[0]]:
                            if annee in self.dico_dating.keys():
                                DISTANCE.append(self.dico_dating[annee])
                                CONCENTRATION.append(B[indice])
                            indice += 1

                        legende = "Temperature\n(°C)"
                        self.dict_plot[legende] = (DISTANCE, CONCENTRATION, i, parameter)
                        self.dict_plot_now[legende] = (DISTANCE, CONCENTRATION, i, parameter, None)

                    else:
                        # Piezometry parameter
                        element_index = self.df_piezo.columns.get_loc(parameter)
                        B = self.df_piezo.transpose().values
                        indice = 0
                        for annee in self.df_piezo[self.df_piezo.columns[0]]:
                            if annee in self.dico_dating.keys():
                                DISTANCE.append(self.dico_dating[annee])
                                CONCENTRATION.append(B[element_index, indice])
                            indice += 1

                        if " " in parameter:
                            unit = parameter.split(" ")[-1]
                            nom = re.sub(unit, '', parameter)
                            nom = re.sub(r'\s*\(\)$', "", nom)
                            legende = nom + "\n" + unit
                        else:
                            legende = parameter

                        self.dict_plot[legende] = (DISTANCE, CONCENTRATION, i, parameter)
                        self.dict_plot_now[legende] = (DISTANCE, CONCENTRATION, i, parameter, None)

                    # Plot the curve
                    if nbr_element == 1:
                        self.ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5)
                        self.ax.text(
                            -0.1, 0.5, legende, transform=self.ax.transAxes,
                            fontsize=12, va='center', ha='center', rotation='vertical'
                        )
                        self.ax.set_xlim(0, np.max(self.dist_tot))
                    else:
                        self.ax[i].plot(DISTANCE, CONCENTRATION, linewidth=0.5)
                        self.ax[i].text(
                            -0.1, 0.5, legende, transform=self.ax[i].transAxes,
                            fontsize=12, va='center', ha='center', rotation='vertical'
                        )
                        self.ax[i].set_xlim(0, np.max(self.dist_tot))

                    i += 1

            else:
                # XRF / LA-ICP-MS comparison mode
                self.fig, self.ax = plt.subplots(
                    nrows=nbr_element * 2,
                    figsize=(max_width / 100, (nbr_element * 2) * 2)
                )
                self.fig.subplots_adjust(hspace=0.5)

                i = 0
                list_plot = []

                for parameter in self.selected_elts:
                    element = re.sub(r'[^a-zA-Z]', '', parameter)

                    if element not in list_plot:
                        # XRF curve
                        element_index = self.dict_XRF[self.selected_sample][
                            self.line_name_XRF
                        ].columns.get_loc(element)
                        B = self.dict_XRF[self.selected_sample][
                            self.line_name_XRF
                        ].transpose().values
                        DISTANCE = B[0]
                        CONCENTRATION = B[element_index]
                        legende = f"{axis_label(self.unit_XRF)}\n XRF\n{element}"

                        self.dict_plot[legende] = (DISTANCE, CONCENTRATION, i, parameter)
                        self.dict_plot_now[legende] = (DISTANCE, CONCENTRATION, i, parameter, None)

                        self.ax[i].plot(DISTANCE, CONCENTRATION, linewidth=0.5)
                        self.ax[i].text(
                            -0.1, 0.5, legende, transform=self.ax[i].transAxes,
                            fontsize=12, va='center', ha='center', rotation='vertical'
                        )
                        self.ax[i].set_xlim(0, np.max(self.dist_tot))

                        i += 1
                        list_plot.append(element)

                    # LA-ICP-MS curve
                    element_index = self.dict_LAICPMS[self.selected_sample][
                        self.line_name_LAICPMS
                    ].columns.get_loc(parameter)
                    B = self.dict_LAICPMS[self.selected_sample][
                        self.line_name_LAICPMS
                    ].transpose().values
                    DISTANCE = B[0]
                    CONCENTRATION = B[element_index]
                    legende = (
                        f"{axis_label(self.unit_LAICPMS)}\n LA-ICP-MS\n{parameter}"
                    )

                    self.dict_plot[legende] = (DISTANCE, CONCENTRATION, i, parameter)
                    self.dict_plot_now[legende] = (DISTANCE, CONCENTRATION, i, parameter, None)

                    self.ax[i].plot(DISTANCE, CONCENTRATION, linewidth=0.5)
                    self.ax[i].text(
                        -0.1, 0.5, legende, transform=self.ax[i].transAxes,
                        fontsize=12, va='center', ha='center', rotation='vertical'
                    )
                    self.ax[i].set_xlim(0, np.max(self.dist_tot))

                    i += 1

            # Initialise line handles
            self.line_handles = []
            self.lines_visible = True

            # Retrieve sapwood/heartwood limit year
            self.Sample = re.split("_", self.selected_sample)[0]
            self.yr_lim = self._get_boundary_year(self.selected_sample)

            # Draw dating lines on all axes
            axes_list = self.ax if isinstance(self.ax, np.ndarray) else [self.ax]
            for ax_act in axes_list:
                self._draw_dating_lines(ax_act)

            # x-axis label only on the bottom graph
            self._apply_xlabel(axes_list[-1])
            # Leave enough room at the bottom for the label
            self.fig.subplots_adjust(
                bottom=min(0.3, 0.8 / self.fig.get_figheight())
            )

            # Interactive controls
            position = plt.axes([0.9, 0.7, 0.15, 0.3])
            self.multi_choice = RadioButtons(
                position, labels=list(self.dict_plot.keys()), activecolor='green'
            )

            self.log_button = Button(
                plt.axes([0.9, 0.05, 0.1, 0.05]), 'Log',
                color='lightgray', hovercolor='lightblue'
            )
            self.log_button.on_clicked(self.apply_log_transform)

            self.norm_button = Button(
                plt.axes([0.9, 0.25, 0.1, 0.05]), 'Norm',
                color='lightgray', hovercolor='lightblue'
            )
            self.norm_button.on_clicked(self.apply_norm_transform)

            self.moyan_button = Button(
                plt.axes([0.9, 0.45, 0.1, 0.05]), 'Annual mean',
                color='lightgray', hovercolor='lightblue'
            )
            self.moyan_button.on_clicked(self.mean_year)

            self.toggle_button = Button(
                plt.axes([0.9, 0.15, 0.1, 0.05]), 'dating',
                color='lightgray', hovercolor='lightblue'
            )
            self.toggle_button.on_clicked(self.toggle_lines)

            self.y_button = Button(
                plt.axes([0.9, 0.35, 0.1, 0.05]), 'Y window',
                color='lightgray', hovercolor='lightblue'
            )
            self.y_button.on_clicked(self.Y_limit)

            plt.show()

        def Y_limit(self, event):

            """Toggle between raw data (full y-range) and raw data with y limited to mean ± σ."""
            nom_graph = self.multi_choice.value_selected
            DISTANCE, CONCENTRATION, i, parameter = self.dict_plot[nom_graph]
            ax = self.ax if isinstance(self.ax, plt.Axes) else self.ax[i]
            # Determine current state to toggle
            current_entry = self.dict_plot_now.get(nom_graph)
            current_transform = current_entry[4] if current_entry and len(current_entry) > 4 else None
            ax.clear()
            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, color='blue')
            if current_transform == "BRUT_σ":
                # Switch to full-range raw mode
                label_text = nom_graph
                new_transform = "BRUT"
            else:
                # Switch to mean ± sigma mode
                conc_array = np.array(CONCENTRATION, dtype=float)
                conc_valid = conc_array[~np.isnan(conc_array)]
                if len(conc_valid) > 0:
                    mean_val = np.mean(conc_valid)
                    sigma_val = np.std(conc_valid)
                    ax.set_ylim(0, mean_val + sigma_val)
                label_text = f"BRUT ± σ\n{nom_graph}"
                new_transform = "BRUT_σ"
            ax.text(
                -0.1, 0.5, label_text, transform=ax.transAxes,
                fontsize=12, va='center', ha='center', rotation='vertical'
            )
            ax.set_xlim(0, np.max(self.dist_tot))
            ax.relim()
            ax.autoscale_view()
            # Re-apply y-limit after autoscale if in sigma mode
            if new_transform == "BRUT_σ":
                conc_array = np.array(CONCENTRATION, dtype=float)
                conc_valid = conc_array[~np.isnan(conc_array)]
                if len(conc_valid) > 0:
                    mean_val = np.mean(conc_valid)
                    sigma_val = np.std(conc_valid)
                    ax.set_ylim(0, mean_val + sigma_val)
            self.line_handles = [h for h in self.line_handles if h.axes != ax]
            self._draw_dating_lines(ax)
            self._apply_xlabel(ax)
            self.dict_plot_now[nom_graph] = (DISTANCE, CONCENTRATION, i, parameter, new_transform)
            self.fig.canvas.draw()

        def _dating_by_distance(self):
            """
            Dating table with standard column names, sorted by distance.
            The columns are read by position (year, distance), so the file
            may have French ("année") or English ("Year") headers.
            """
            dating = self.dating.iloc[:, :2].copy()
            dating.columns = ["year", "distance(mm)"]
            return dating.sort_values("distance(mm)").reset_index(drop=True)

        def mean_year(self, event):
            """
            Replace the selected curve with the per-year mean concentration.

            Groups concentration data by year (using the dating table)
            and plots the mean concentration per year.
            """

            nom_graph = self.multi_choice.value_selected
            DISTANCE, CONCENTRATION, i, parameter = self.dict_plot[nom_graph]

            ax = self.ax if isinstance(self.ax, plt.Axes) else self.ax[i]

            def assign_year(distance, dating_df):
                """Return the year corresponding to a given distance."""
                for k in range(len(dating_df)):
                    if distance <= dating_df.loc[k, "distance(mm)"]:
                        return dating_df.loc[k, "year"]
                return None

            ax.clear()

            if self.choix == "weather":
                if "_" not in parameter:
                    return  # This parameter cannot undergo this transform

                element, indice = parameter.split("_")
                if indice == "XRF":
                    dating_df = self._dating_by_distance()
                    df = self.dict_XRF[self.selected_sample]["Mean"].copy()
                else:
                    dating_df = self._dating_by_distance()
                    df = self.dict_LAICPMS[self.selected_sample]["Mean"].copy()

            else:
                if "LA-ICP-MS" in nom_graph:
                    element = parameter
                    dating_df = self._dating_by_distance()
                    df = self.dict_LAICPMS[self.selected_sample]["Mean"].copy()
                else:
                    element = re.sub(r'[^a-zA-Z]', '', parameter)
                    dating_df = self._dating_by_distance()
                    df = self.dict_XRF[self.selected_sample]["Mean"].copy()

            # Assign years based on distance
            df["Year"] = df["distance(mm)"].apply(lambda x: assign_year(x, dating_df))
            df = df.dropna(subset=["Year"])

            # Mean per year
            df_year = df.drop(columns=["distance(mm)"], errors="ignore")
            df_year_mean = df_year.groupby("Year").mean()

            df_reset = df_year_mean.reset_index()
            element_index = df_reset.columns.get_loc(element)
            B = df_reset.transpose().values

            annee = B[0]
            DISTANCE = [self.dico_dating[an] for an in annee]
            CONCENTRATION = B[element_index]

            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, color='blue')
            ax.text(
                -0.1, 0.5, f"Mean/year\n{nom_graph}", transform=ax.transAxes,
                fontsize=12, va='center', ha='center', rotation='vertical'
            )
            ax.set_xlim(0, np.max(self.dist_tot))
            ax.relim()
            ax.autoscale_view()

            self.line_handles = [h for h in self.line_handles if h.axes != ax]
            self._draw_dating_lines(ax)
            self._apply_xlabel(ax)

            self.dict_plot_now[nom_graph] = (DISTANCE, CONCENTRATION, i, parameter, "Mean/year")
            self.fig.canvas.draw()

        def apply_log_transform(self, event):
            """Apply a log10 transform to the selected axis."""
            nom_graph = self.multi_choice.value_selected
            DISTANCE, CONCENTRATION_n, i, parameter = self.dict_plot[nom_graph]

            ax = self.ax if isinstance(self.ax, plt.Axes) else self.ax[i]

            # Compute log10, skipping non-positive values
            CONCENTRATION = []
            for val in CONCENTRATION_n:
                if val > 0:
                    CONCENTRATION.append(math.log10(val))
                else:
                    CONCENTRATION.append(None)

            ax.clear()

            valid_points = [(d, c) for d, c in zip(DISTANCE, CONCENTRATION) if c is not None]
            if valid_points:
                nv_dist, nv_conc = zip(*valid_points)
                ax.plot(nv_dist, nv_conc, linewidth=0.5, color='blue')
                ax.text(
                    -0.1, 0.5, f"Log\n{nom_graph}", transform=ax.transAxes,
                    fontsize=12, va='center', ha='center', rotation='vertical'
                )
                ax.set_xlim(0, np.max(self.dist_tot))
                ax.relim()
                ax.autoscale_view()
                ax.set_yscale('Log')

                self.line_handles = [h for h in self.line_handles if h.axes != ax]
                self._draw_dating_lines(ax)

            self._apply_xlabel(ax)
            self.dict_plot_now[nom_graph] = (DISTANCE, CONCENTRATION, i, parameter, "Log")
            self.fig.canvas.draw()

        def apply_norm_transform(self, event):
            """Apply max-normalisation to the selected axis."""
            nom_graph = self.multi_choice.value_selected
            DISTANCE, CONCENTRATION_n, i, parameter = self.dict_plot[nom_graph]

            ax = self.ax if isinstance(self.ax, plt.Axes) else self.ax[i]

            ax.clear()

            max_val = max(CONCENTRATION_n)
            CONCENTRATION = [float(val) / max_val for val in CONCENTRATION_n]

            self.line_handles = [h for h in self.line_handles if h.axes != ax]
            self._draw_dating_lines(ax)

            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, color='blue')
            ax.text(
                -0.1, 0.5, f"Norm\n{nom_graph}", transform=ax.transAxes,
                fontsize=12, va='center', ha='center', rotation='vertical'
            )
            ax.set_xlim(0, np.max(self.dist_tot))
            ax.relim()
            ax.autoscale_view()
            self._apply_xlabel(ax)

            self.dict_plot_now[nom_graph] = (DISTANCE, CONCENTRATION, i, parameter, "Norm")
            self.fig.canvas.draw()

        def toggle_lines(self, event=None):
            """Toggle the visibility of all dating vertical lines."""
            self.lines_visible = not self.lines_visible
            for line_handle in self.line_handles:
                line_handle.set_visible(self.lines_visible)
            self.fig.canvas.draw()

    class choix_piezo(QWidget):
        """
        Dialog for selecting a piezometer when piezometry data is loaded.

        Attributes
        ----------
        selected_sample : str
            Name of the selected sample.
        dict_piezo : dict[str, pd.DataFrame]
            Loaded piezometry data.
        df_piezo : pd.DataFrame
            DataFrame for the selected piezometer.
        list_parameter : list[str]
            List of loaded parameters.
        choix : str
            Comparison mode.
        parameters : list[str]
            List of selectable parameters/elements.
        selected_piezo : str
            Currently selected piezometer.

        Methods
        -------
        on_validate_clicked_piezo():
            Record the user's piezometer selection.
        get_parameter():
            Add the selected piezometer's parameters to the list.
        on_next_clicked():
            Launch the parameter selection dialog.
        """

        def __init__(self, selected_sample, liste_parameter, choix, parameters):
            """
            Parameters
            ----------
            selected_sample : str
                Name of the selected sample.
            liste_parameter : list[str]
                List of parameters/elements.
            choix : str
                Comparison mode.
            """
            super().__init__()
            self.selected_sample = selected_sample
            self.dict_piezo = np.load(
                "df_piezo_temp.npy", allow_pickle=True
            ).tolist()
            self.df_piezo = self.dict_piezo
            self.list_parameter = liste_parameter
            self.choix = choix
            self.parameters = parameters

            # Widgets
            self.selected_piezo = list(self.dict_piezo.keys())[0]
            self.combo_box = QComboBox(self)
            self.combo_box.addItems(list(self.dict_piezo.keys()))
            self.combo_box.setStyleSheet(_COMBO_BOX_STYLE)

            self.button_validate = QPushButton("Validate")
            self.button_validate.clicked.connect(self.on_validate_clicked_piezo)

            self.next_button = QPushButton("Next", self)
            self.next_button.clicked.connect(self.on_next_clicked)

            self.Close_button = QPushButton("Close", self)
            self.Close_button.clicked.connect(self.close)

            self.next_button.setStyleSheet(_BUTTON_STYLE_SMALL)
            self.Close_button.setStyleSheet(_BUTTON_STYLE_SMALL)
            self.next_button.setFixedSize(200, 80)
            self.Close_button.setFixedSize(200, 80)

            # Message box
            self.message_group_box = QGroupBox(self)
            self.message_group_box.setStyleSheet(_GROUP_BOX_STYLE)

            message_label = QLabel(
                "Select the piezometer to use\n"
                "WARNING: you must validate afterwards!"
            )
            info_label = QLabel(
                "Note: press Close to close the program/window", self
            )
            info_label.setStyleSheet("font-size: 10px; color: gray;")
            message_label.setStyleSheet("font-size: 15px")
            message_label.setAlignment(Qt.AlignCenter)

            # Layout
            layout_main = QVBoxLayout()
            layout_msg = QVBoxLayout(self.message_group_box)
            layout_msg.addWidget(message_label)

            layout_main.addWidget(self.message_group_box)
            layout_main.addWidget(self.combo_box)
            layout_main.addWidget(self.button_validate)

            hlayout = QHBoxLayout()
            hlayout.addWidget(self.next_button)
            hlayout.addWidget(self.Close_button)
            layout_main.addLayout(hlayout)
            layout_main.addWidget(info_label)

            self.setLayout(layout_main)
            self.resize(700, 300)
            self.lines_visible = True

        def on_validate_clicked_piezo(self):
            """Record the piezometer selected by the user."""
            self.selected_piezo = self.combo_box.currentText()

        def get_parameter(self):
            """
            Add the selected piezometer's parameters to the parameter list.

            Also saves the selected piezometer's DataFrame to a temporary
            .pkl file for later use.
            """
            self.df_piezo = self.dict_piezo[self.selected_piezo]
            self.df_piezo.to_pickle("df_piezo_temp.pkl")

            # Clear previous piezometer parameters first
            # Keep only XRF/LA-ICP-MS elements (those with "_XRF" or "_LA-ICP-MS" suffix) and rainfall if present
            base_params = [
                p for p in self.parameters
                if p.endswith("_XRF") or p.endswith("_LA-ICP-MS") or p == "rainfall" or p== "temperature"
            ]
            self.parameters = base_params
            # Add new piezometer parameters
            for parameter in self.df_piezo.columns:
                self.parameters.append(parameter)

        def on_next_clicked(self):
            """Launch the parameter selection dialog."""
            self.get_parameter()
            self.nxt_window = weather_processing.choise_parameter(
                self.selected_sample, self.list_parameter, self.choix, self.parameters
            )
            self.nxt_window.show()
            # self.close()