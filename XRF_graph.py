# -*- coding: utf-8 -*-
"""
Quantified Data Visualization Module (Line Plots) - XRF
Created on Wed Jun  7 10:14:24 2023
Author: louet

Description:
    This module provides a PyQt5-based graphical interface for displaying
    quantified XRF data as line plots (concentration vs. distance).

    Supports two modes:
      - TXT mode: one file = one element
        • Combo-box: select column (Mean, line_1, line_2…)
        • Multi-select: select samples (e.g. 2-1_partie_1_Ouest_Mg)
      - Excel mode: one file = multiple elements
        • Combo-box: select sample (e.g. 1-1_partie_1)
        • Multi-select: select elements (Mg, Al, Si, Ca…)

    Features:
      - Multi-sample/element selection (up to 5 simultaneously)
      - Log scale transformation (LOG button)
      - Min-Max normalization (NORM button)
      - Moving average smoothing (MOY button)
      - Savitzky-Golay filter with adjustable parameters (FILTRE button)
      - Y window toggle (mean ± σ)
      - dating overlay (vertical lines from external Excel files)
      - Sapwood/heartwood boundary (dark red line, from
        dict_sapwood_heartwood_boundary.npy) shown with the dating lines
      - Toggle dating lines visibility
      - Multi-part sample fusion (TXT and Excel)
"""

import numpy as np
import pandas as pd
import re
import os
import glob
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy.signal import savgol_filter
from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtWidgets import (
    QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QGroupBox,
    QDialog, QListView, QWidget, QComboBox, QMessageBox
)
from PyQt5.QtCore import Qt
from LAICPMS_merge import boundary_year

from XRF_merge import merge_parts, merged_name
from LAICPMS_merge import sample_id
from sklearn.preprocessing import MinMaxScaler

from plot_layout import (DATE_LABEL_GID, date_label_transform,
                         fit_title_above_dates)



class MultiSelectComboBox(QWidget):
    """
    Custom multi-select combo box using a QListView with checkable items.
    Allows the user to select up to ``max_selections`` items from a list.
    """

    def __init__(self, items):
        super(MultiSelectComboBox, self).__init__()

        self.model = QStandardItemModel()
        self.max_selections = 5
        self.selected_items = []

        # Populate the model with checkable items
        for itemText in items:
            item = QStandardItem(itemText)
            item.setCheckable(True)
            self.model.appendRow(item)

        # Setup UI
        self.list_view = QListView()
        self.list_view.setModel(self.model)

        self.button_validate = QPushButton("Confirm")
        self.button_validate.clicked.connect(self.on_validate_clicked)

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_view)
        layout.addWidget(self.button_validate)

    def on_validate_clicked(self):
        """Validate the current selection and disable excess items."""
        self.selected_items = self.get_selected_items()
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() != Qt.Checked:
                # Disable items if max selections already reached
                if len(self.selected_items) >= self.max_selections:
                    item.setEnabled(False)
                else:
                    item.setEnabled(True)

    def get_selected_items(self):
        """Return the list of selected item texts (capped at max_selections)."""
        selected_items = []
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() == Qt.Checked:
                selected_items.append(item.text())
        return selected_items[:self.max_selections]



class Graph_plotting(QDialog):
    """
    Dialog for displaying quantified XRF data as line plots.

    Supports two modes:
      - TXT mode: one file = one element
      - Excel mode: one file = multiple elements

    Attributes
    ----------
    boundary_dict : dict
        Sapwood/heartwood boundary year per "<sample>_<orientation>" key,
        loaded from dict_sapwood_heartwood_boundary.npy (may be empty).
    """

    def __init__(self):
        super().__init__()

        # Load quantified sample data from temporary file
        quanti_sample = np.load(
            'quanti_sample_temporaire_XRF.npy', allow_pickle=True
        ).item()
        self.quanti_sample_dict = quanti_sample

        # Unit type(s) of the loaded data ('ppm' and/or 'cps'), set by
        # XRF_quantification. Used for the Y-axis label.
        self._unit_types = self._detect_unit_types(self.quanti_sample_dict)

        # Detect mode based on loaded files
        formats = [
            df.attrs.get('file_format', 'txt')
            for df in self.quanti_sample_dict.values()
        ]

        if all(f == 'excel' for f in formats):
            self.mode = 'excel'
        elif all(f == 'txt' for f in formats):
            self.mode = 'txt'
        else:
            # Mixed mode — default to txt for backward compatibility
            self.mode = 'txt'

        # Multi-part fusion: shared implementation (XRF_merge, same
        # stitching as LA-ICP-MS). Parts are kept; each core measured in
        # several parts is added under '<sample>_<orientation>_merged'
        # (Excel) or '<sample>_<orientation>_merged_<element>' (TXT).
        self.name_ech = []
        self.quanti_sample_dict_fusion = {}
        for (sample, orientation, element), group in merge_parts(
                self.quanti_sample_dict).items():
            self.name_ech.append(sample_id(sample, orientation))
            if group['n_parts'] > 1 and group['merged'] is not None:
                key = merged_name(sample, orientation, element)
                self.quanti_sample_dict_fusion[key] = group['merged']
        self.quanti_sample_dict.update(self.quanti_sample_dict_fusion)

        # Build lists according to mode
        if self.mode == 'excel':
            # Combo-box: list of samples (dict keys)
            self.sample_list = sorted(self.quanti_sample_dict.keys())

            # Multi-select: unique list of ALL available elements
            all_elements = set()
            for df in self.quanti_sample_dict.values():
                elements_map = self._elements_map(df)
                all_elements.update(elements_map.values())
            self.element_list = sorted(all_elements)

            combo_items = self.sample_list
            multi_items = self.element_list

        else:
            # TXT mode (original behavior)
            self.sample_list = sorted(self.quanti_sample_dict.keys())

            # Column names from first DataFrame
            first_df = next(iter(self.quanti_sample_dict.values()))
            self.column_names = list(first_df.columns)

            combo_items = self.column_names
            multi_items = self.sample_list

        # Build UI
        self.combo_box = QComboBox(self)
        self.combo_box.addItems(combo_items)

        self.multi_select_combo = MultiSelectComboBox(multi_items)
        self.multi_select_combo.button_validate.clicked.connect(
            self.on_validate_clicked
        )

        self.plot_button = QPushButton('Plot', self)
        self.plot_button.clicked.connect(self.plot_graph)

        self.stop_button = QPushButton('Stop', self)
        self.stop_button.clicked.connect(self.close)

        self.message_group_box = QGroupBox(self)

        message_label = QLabel(
            f"Choose the {('sample' if self.mode == 'excel' else 'column')} "
            f"and {('elements' if self.mode == 'excel' else 'samples')} "
            f"to plot vs. distance (mm)\n"
            f"WARNING: you must validate afterwards!"
        )
        info_label = QLabel(
            "Note: to close the program/window, press Stop", self
        )
        info_label.setStyleSheet("font-size: 10px; color: gray;")

        message_label.setStyleSheet("font-size: 15px")
        message_label.setAlignment(Qt.AlignCenter)

        self.layout_graph_carto_image = QVBoxLayout()
        self.layout2 = QVBoxLayout(self.message_group_box)
        self.layout2.addWidget(message_label)

        self.layout_graph_carto_image.addWidget(self.message_group_box)
        self.layout_graph_carto_image.addWidget(self.combo_box)
        self.layout_graph_carto_image.addWidget(self.multi_select_combo)

        hlayout = QHBoxLayout()
        self.layout_graph_carto_image.addLayout(hlayout)

        hlayout.addWidget(self.plot_button)
        hlayout.addWidget(self.stop_button)

        self.layout_graph_carto_image.addWidget(info_label)

        self.resize(700, 600)

        # Styles
        button_style = '''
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
        
        stop_style = '''
            QPushButton {
                background-color: #CD5C5C;
                color: white;
                border: 1px solid black;
                border-radius: 10px;
                font-size: 14px;
                }
            QPushButton:hover { background-color: orange; }
            }
        '''


        combo_box_style = '''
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
        self.message_group_box.setStyleSheet('''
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
        ''')

        self.plot_button.setStyleSheet(button_style)
        self.stop_button.setStyleSheet(stop_style)
        self.plot_button.setFixedSize(200, 80)
        self.stop_button.setFixedSize(200, 80)

        self.combo_box.setStyleSheet(combo_box_style)
        self.multi_select_combo.setStyleSheet(combo_box_style)

        self.setLayout(self.layout_graph_carto_image)

        # Sapwood/heartwood boundary (year per sample/orientation)
        try:
            self.boundary_dict = np.load(
                "dict_sapwood_heartwood_boundary.npy", allow_pickle=True
            ).item()
        except (FileNotFoundError, OSError):
            self.boundary_dict = {}

        self.lines_visible = True
        self.selected_items = []
        self.line_handles = []

        # Store plot state for re-plotting
        self._plot_data = []
        self._y_window_on = False

    # Event Handlers 

    @staticmethod
    def _elements_map(df):
        """
        Return {column name: element name} for an Excel DataFrame.

        Uses df.attrs['elements'] when present; otherwise (data imported
        before this attribute was written) every column except the
        distance is taken as an element.
        """
        elements_map = df.attrs.get('elements')
        if elements_map:
            return elements_map
        return {c: str(c) for c in df.columns if c != 'distance(mm)'}

    @staticmethod
    def _detect_unit_types(data_dict):
        """
        Return the set of unit types ('ppm' / 'cps') found in the data.

        Reads df.attrs['unit_type'] written by XRF_quantification. For data
        saved before that attribute existed, falls back on df.attrs['unit']
        and finally on 'ppm' (the former hard-coded label).
        """
        types = set()
        for df in data_dict.values():
            unit_type = df.attrs.get('unit_type')
            if unit_type not in ('ppm', 'cps'):
                unit_type = ('cps' if str(df.attrs.get('unit', '')).lower() == 'cps'
                             else 'ppm')
            types.add(unit_type)
        return types or {'ppm'}

    def _ylabel(self, kind=''):
        """
        Build the Y-axis label from the unit of the data.

        ppm -> "Concentration (ppm)";  cps -> "Intensity (cps)".

        Parameters
        ----------
        kind : str
            '' (raw), 'LOG', 'Normalized', 'Smoothed' or 'Filtered'.
        """
        labels = []
        for unit_type in sorted(self._unit_types):
            quantity, unit = (('Concentration', 'ppm') if unit_type == 'ppm'
                              else ('Intensity', 'cps'))
            if kind == 'LOG':
                labels.append(f'{quantity} LOG ({unit})')
            elif kind:
                labels.append(f'{kind} {quantity.lower()} ({unit})')
            else:
                labels.append(f'{quantity} ({unit})')
        return ' / '.join(labels)

    def on_validate_clicked(self):
        """Store the selected samples/elements from the multi-select combo box."""
        self.selected_items = self.multi_select_combo.get_selected_items()

    def toggle_lines(self, event=None):
        """Toggle visibility of dating vertical lines."""
        self.lines_visible = not self.lines_visible
        for line_handle in self.line_handles:
            line_handle.set_visible(self.lines_visible)
        plt.draw()

    # Helper Methods

    def _get_boundary_year(self, name):
        """Sapwood/heartwood boundary year of name (French or
        English orientation), or None. See LAICPMS_merge.boundary_year."""
        return boundary_year(getattr(self, 'boundary_dict', None), name)

    def _current_sample_name(self):
        """Name used to look up dating / boundary (first plotted sample)."""
        if self.mode == 'excel':
            return getattr(self, 'sample_key', None)
        keys = getattr(self, 'sample_keys', None)
        return keys[0] if keys else None

    def _add_dating_lines(self, ax, DISTANCE, line_handles=None,
                            lines_visible=None):
        """Add dating vertical lines to the given axes (no-op if empty).
        The sapwood/heartwood boundary year is drawn in dark red."""
        if line_handles is None:
            line_handles = self.line_handles
        if lines_visible is None:
            lines_visible = self.lines_visible
        if isinstance(self.dating, pd.DataFrame) and not self.dating.empty:
            min_distance = np.min(DISTANCE)
            max_distance = np.max(DISTANCE)
            mask = (self.dating.iloc[:, 1] >= min_distance) & \
                   (self.dating.iloc[:, 1] <= max_distance)
            filtered_dating = self.dating[mask]

            boundary_year = self._get_boundary_year(self._current_sample_name())
            trans = date_label_transform(ax)

            for value, label in zip(filtered_dating.iloc[:, 1],
                                    filtered_dating.iloc[:, 0]):
                is_boundary = (boundary_year is not None
                               and int(label) == boundary_year)
                if is_boundary:
                    line_handle = ax.axvline(
                        x=value, color='darkred', linestyle='--', linewidth=2,
                        zorder=5, visible=lines_visible,
                        label='Sapwood/heartwood boundary'
                    )
                    ax.text(
                        value, 1.0, int(label), color='darkred', fontsize=10,
                        fontweight='bold', ha='center', va='bottom',
                        rotation=90, transform=trans, gid=DATE_LABEL_GID, visible=lines_visible
                    )
                    
                else:
                    line_handle = ax.axvline(
                        x=value, color='red', linestyle='--',
                        visible=lines_visible
                    )
                    ax.text(value, 1.0, int(label), color='black',
                            fontsize=10, ha='center', va='bottom',
                            rotation=90, transform=trans, gid=DATE_LABEL_GID)
                line_handles.append(line_handle)

    def _add_plot_buttons(self, fig):
        """Add LOG, NORM, MOY, FILTRE, Y window, and dating buttons."""
        log_button = plt.axes([0.9, 0.11, 0.1, 0.05])
        self.log_button = Button(log_button, 'Log', color='lightgray',
                                 hovercolor='lightblue')
        self.log_button.on_clicked(self.apply_log_transform)

        norm_button = plt.axes([0.9, 0.31, 0.1, 0.05])
        self.norm_button = Button(norm_button, 'Norm', color='lightgray',
                                  hovercolor='lightblue')
        self.norm_button.on_clicked(self.apply_norm_transform)

        moy_button = plt.axes([0.9, 0.41, 0.1, 0.05])
        self.moy_button = Button(moy_button, 'Moving avg', color='lightgray',
                                 hovercolor='lightblue')
        self.moy_button.on_clicked(self.apply_smooth_transform)

        filtre_button = plt.axes([0.9, 0.51, 0.1, 0.05])
        self.filtre_button = Button(filtre_button, 'S-G filter',
                                     color='lightgray',
                                     hovercolor='lightblue')
        self.filtre_button.on_clicked(self.apply_smooth_filter_buttons)

        self.toggle_button = Button(
            plt.axes([0.9, 0.21, 0.1, 0.05]),
            'dating', color='lightgray', hovercolor='lightblue'
        )
        self.toggle_button.on_clicked(self.toggle_lines)

        self.y_limit_button = Button(
            plt.axes([0.9, 0.61, 0.1, 0.05]),
            'Y window', color='lightgray', hovercolor='lightblue'
        )
        self.y_limit_button.on_clicked(self.Y_limit)

    def _get_element_column(self, df, element_name):
        """
        Get the column index for a given element name.

        For Excel files: map element name (e.g. 'Mg') to line_X column
        via df.attrs['elements'].

        For TXT files: element_name is already the column name ('Mean' or line_X).

        Returns
        -------
        tuple (element_index, element_label)
            element_index : int — column index in the DataFrame
            element_label : str — display label for the legend
        """
        fmt = df.attrs.get('file_format', 'txt')

        if fmt == 'excel':
            elements_map = self._elements_map(df)
            line_col = next(
                (col for col, elt in elements_map.items() if elt == element_name),
                None
            )
            if line_col is None:
                return None, None
            element_index = df.columns.get_loc(line_col)
            return element_index, element_name
        else:
            # TXT: column_name is 'Mean' (or 'Moyenne' in older files) or a line_X
            if element_name in ('Mean', 'Moyenne') and element_name in df.columns:
                element_index = df.columns.get_loc(element_name)
            else:
                try:
                    element_index = df.columns.get_loc(element_name)
                except KeyError:
                    return None, None
            element_label = df.attrs.get('element', element_name)
            return element_index, element_label

    # Main Plotting Method

    def plot_graph(self):
        """Plot the selected samples as concentration vs. distance."""
        if not hasattr(self, 'selected_items') or not self.selected_items:
            QMessageBox.warning(
                self, "Warning",
                "Please select at least one item and click 'Confirm' first."
            )
            return

        # Mode-specific logic 
        if self.mode == 'excel':
            # Combo-box = sample, Multi-select = elements
            self.sample_key = self.combo_box.currentText()
            self.elements_to_plot = self.selected_items[:5]

            self.data = self.quanti_sample_dict.get(self.sample_key)
            if self.data is None:
                QMessageBox.warning(
                    self, "Warning",
                    f"Sample '{self.sample_key}' not found."
                )
                return

            # Check which elements are available in this file
            elements_map = self._elements_map(self.data)
            available_elements = set(elements_map.values())

            self.plottable_elements = [
                elt for elt in self.elements_to_plot
                if elt in available_elements
            ]

            if not self.plottable_elements:
                QMessageBox.warning(
                    self, "Warning",
                    f"None of the selected elements are available in this sample.\n"
                    f"Available: {', '.join(sorted(available_elements))}"
                )
                return

            self.column_name = None  # not used in excel mode
            self.sample_keys = [self.sample_key]  # for compatibility
        else:
            # TXT mode (original behavior)
            self.column_name = self.combo_box.currentText()
            self.sample_keys = self.selected_items[:5]
            self.plottable_elements = [self.column_name]
            self.sample_key = None

            if not self.sample_keys:
                QMessageBox.warning(
                    self, "Warning",
                    "Please select at least one sample."
                )
                return

        # Load dating from external Excel file
        if self.mode == 'excel':
            sample = re.split(r'[_\s]+', self.sample_key)[0]
        else:
            sample = re.split(r'[_\s]+', self.sample_keys[0])[0]

        match_orientation = re.search(
            r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
            self.sample_key if self.mode == 'excel' else self.sample_keys[0],
            re.IGNORECASE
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
                    os.path.join(dossier, f"*{sample}*{orientation}*.xls*")
                )
                if not fichiers:
                    fichiers = glob.glob(
                        os.path.join(dossier, f"*{sample}*.xls*")
                    )
            else:
                fichiers = glob.glob(
                    os.path.join(dossier, f"*{sample}*.xls*")
                )
            self.dating = pd.read_excel(fichiers[0]) if fichiers \
                else pd.DataFrame()
        except (FileNotFoundError, OSError, ValueError):
            self.dating = pd.DataFrame()

        # Create plot 
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)

        self.line_handles = []
        self.lines_visible = True

        self.fig = fig
        self.ax = ax
        self._plot_data = []
        self._y_window_on = False

        # Plot loop 
        if self.mode == 'excel':
            # Excel: one sample, multiple elements
            for element_name in self.plottable_elements:
                element_index, element_label = self._get_element_column(
                    self.data, element_name
                )
                if element_index is None:
                    continue

                B = self.data.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                        label=f'{self.sample_key} - {element_label}')
                self._plot_data.append((DISTANCE, CONCENTRATION, element_label))
        else:
            # TXT: multiple samples, one column
            for i, sample_key in enumerate(self.sample_keys):
                self.data = self.quanti_sample_dict.get(sample_key)
                if self.data is None:
                    continue

                element_index, element_label = self._get_element_column(
                    self.data, self.column_name
                )
                if element_index is None:
                    continue

                B = self.data.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                        label=f'{sample_key} - {element_label}')
                self._plot_data.append((DISTANCE, CONCENTRATION, element_label))

        # Add dating vertical lines
        if 'DISTANCE' in locals():
            self._add_dating_lines(ax, DISTANCE)

        # Customize the plot
        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel())

        if self.mode == 'excel':
            fit_title_above_dates(ax, '{} - {}'.format(self.sample_key, self.plottable_elements))
        else:
            fit_title_above_dates(ax, '{} - {}'.format(self.column_name, self.sample_keys))

        if 'DISTANCE' in locals():
            ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()

        # Add interactive buttons to the figure
        self._add_plot_buttons(fig)
        plt.show()

    # Transformation Methods 

    def Y_limit(self, event):
        """Toggle Y window (mean ± σ) on the existing plot."""
        ax = self.ax
        fig = self.fig

        self._y_window_on = not getattr(self, '_y_window_on', False)

        ax.clear()
        self.line_handles = []
        last_DISTANCE = None

        for DISTANCE, CONCENTRATION, element in self._plot_data:
            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                    label=f'{element}')
            last_DISTANCE = DISTANCE

            if self._y_window_on:
                conc_array = np.array(CONCENTRATION, dtype=float)
                conc_valid = conc_array[~np.isnan(conc_array)]
                if len(conc_valid) > 0:
                    mean_val = np.mean(conc_valid)
                    sigma_val = np.std(conc_valid)
                    min_val = np.min(conc_valid)    
                    ax.set_ylim(min_val, mean_val + sigma_val)

        if last_DISTANCE is not None:
            self._add_dating_lines(ax, last_DISTANCE)

        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel())
        title_suffix = ' [±σ]' if self._y_window_on else ''

        if self.mode == 'excel':
            fit_title_above_dates(ax, '{} - {}{}'.format(self.sample_key, self.plottable_elements,
                                   title_suffix))
        else:
            fit_title_above_dates(ax, '{} - {}{}'.format(self.column_name, self.sample_keys,
                                   title_suffix))

        ax.set_xlim(0, np.max(last_DISTANCE))
        if not self._y_window_on:
            ax.set_ylim(bottom=0)
        ax.legend()

        self.y_limit_button.label.set_text(
            'Y window: ON' if self._y_window_on else 'Y window'
        )
        fig.canvas.draw_idle()

    def apply_log_transform(self, event):
        """Plot the data with a logarithmic (base 10) transformation."""
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)

        fig._dating_handles = []
        fig._dating_visible = True

        if self.mode == 'excel':
            self.data_2 = self.quanti_sample_dict[self.sample_key].copy()
            # integer counts (cps) cannot hold log values: work in float
            self.data_2 = self.data_2.astype(
                {c: float for c in self.data_2.columns[1:]}, errors='ignore')
            self.data_2.iloc[:, 1:] = \
                self.data_2.iloc[:, 1:].replace(0, 0.0001)
            self.data_2.iloc[:, 1:] = np.log10(self.data_2.iloc[:, 1:])

            for element_name in self.plottable_elements:
                element_index, element_label = self._get_element_column(
                    self.data_2, element_name
                )
                if element_index is None:
                    continue

                B = self.data_2.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                        label=f'{self.sample_key} - {element_label}')
        else:
            for sample_key in self.sample_keys:
                self.data_2 = self.quanti_sample_dict[sample_key].copy()
                # integer counts (cps) cannot hold log values: work in float
                self.data_2 = self.data_2.astype(
                    {c: float for c in self.data_2.columns[1:]}, errors='ignore')
                self.data_2.iloc[:, 1:] = \
                    self.data_2.iloc[:, 1:].replace(0, 0.0001)
                self.data_2.iloc[:, 1:] = np.log10(self.data_2.iloc[:, 1:])

                element_index, element_label = self._get_element_column(
                    self.data_2, self.column_name
                )
                if element_index is None:
                    continue

                B = self.data_2.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                        label=f'{sample_key} - {element_label}')

        if 'DISTANCE' in locals():
            self._add_dating_lines(ax, DISTANCE, fig._dating_handles,
                                     fig._dating_visible)

        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel('Log'))

        if self.mode == 'excel':
            fit_title_above_dates(ax, '{} - {}'.format(self.sample_key, self.plottable_elements))
        else:
            fit_title_above_dates(ax, '{} - {}'.format(self.column_name, self.sample_keys))

        if 'DISTANCE' in locals():
            ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()

        def local_toggle(event=None):
            fig._dating_visible = not fig._dating_visible
            for lh in fig._dating_handles:
                lh.set_visible(fig._dating_visible)
            fig.canvas.draw_idle()

        fig._toggle_button = Button(
            plt.axes([0.9, 0.15, 0.1, 0.05]), 'dating'
        )
        fig._toggle_button.on_clicked(local_toggle)
        plt.show()

    def apply_norm_transform(self, event):
        """Plot the data with Min-Max normalization."""
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)

        fig._dating_handles = []
        fig._dating_visible = True

        if self.mode == 'excel':
            self.df_3 = self.quanti_sample_dict[self.sample_key]
            scaler = MinMaxScaler()
            normalized_data = scaler.fit_transform(self.df_3.iloc[:, 1:])
            self.normalized_df = pd.concat(
                [self.df_3.iloc[:, [0]],
                 pd.DataFrame(normalized_data,
                              columns=self.df_3.columns[1:])],
                axis=1
            )

            for element_name in self.plottable_elements:
                element_index, element_label = self._get_element_column(
                    self.normalized_df, element_name
                )
                if element_index is None:
                    continue

                B = self.normalized_df.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                        label=f'{self.sample_key} - {element_label}')
        else:
            for sample_key in self.sample_keys:
                self.df_3 = self.quanti_sample_dict[sample_key]
                scaler = MinMaxScaler()
                normalized_data = scaler.fit_transform(self.df_3.iloc[:, 1:])
                self.normalized_df = pd.concat(
                    [self.df_3.iloc[:, [0]],
                     pd.DataFrame(normalized_data,
                                  columns=self.df_3.columns[1:])],
                    axis=1
                )

                element_index, element_label = self._get_element_column(
                    self.normalized_df, self.column_name
                )
                if element_index is None:
                    continue

                B = self.normalized_df.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5,
                        label=f'{sample_key} - {element_label}')

        if 'DISTANCE' in locals():
            self._add_dating_lines(ax, DISTANCE, fig._dating_handles,
                                     fig._dating_visible)

        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel('Normalized'))

        if self.mode == 'excel':
            fit_title_above_dates(ax, '{} - {}'.format(self.sample_key, self.plottable_elements))
        else:
            fit_title_above_dates(ax, '{} - {}'.format(self.column_name, self.sample_keys))

        if 'DISTANCE' in locals():
            ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()

        def local_toggle(event=None):
            fig._dating_visible = not fig._dating_visible
            for lh in fig._dating_handles:
                lh.set_visible(fig._dating_visible)
            fig.canvas.draw_idle()

        fig._toggle_button = Button(
            plt.axes([0.9, 0.15, 0.1, 0.05]), 'dating'
        )
        fig._toggle_button.on_clicked(local_toggle)
        plt.show()

    def apply_smooth_transform(self, event, window_size=5):
        """Plot the data with a moving average smoothing."""
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)

        fig._dating_handles = []
        fig._dating_visible = True

        if self.mode == 'excel':
            for element_name in self.plottable_elements:
                self.df_4 = self.quanti_sample_dict[self.sample_key]
                element_index, element_label = self._get_element_column(
                    self.df_4, element_name
                )
                if element_index is None:
                    continue

                B = self.df_4.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                smoothed_concentration = pd.Series(CONCENTRATION).rolling(
                    window=window_size, center=True
                ).mean()

                ax.plot(DISTANCE, smoothed_concentration, linewidth=0.5,
                        label=f'{self.sample_key} - {element_label}')
        else:
            for sample_key in self.sample_keys:
                self.df_4 = self.quanti_sample_dict[sample_key]
                element_index, element_label = self._get_element_column(
                    self.df_4, self.column_name
                )
                if element_index is None:
                    continue

                B = self.df_4.transpose().values
                DISTANCE = B[0]
                CONCENTRATION = B[element_index]

                smoothed_concentration = pd.Series(CONCENTRATION).rolling(
                    window=window_size, center=True
                ).mean()

                ax.plot(DISTANCE, smoothed_concentration, linewidth=0.5,
                        label=f'{sample_key} - {element_label}')

        if 'DISTANCE' in locals():
            self._add_dating_lines(ax, DISTANCE, fig._dating_handles,
                                     fig._dating_visible)

        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel('Smoothed'))

        if self.mode == 'excel':
            fit_title_above_dates(ax, '{} - {}'.format(self.sample_key, self.plottable_elements))
        else:
            fit_title_above_dates(ax, '{} - {}'.format(self.column_name, self.sample_keys))

        if 'DISTANCE' in locals():
            ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()

        def local_toggle(event=None):
            fig._dating_visible = not fig._dating_visible
            for lh in fig._dating_handles:
                lh.set_visible(fig._dating_visible)
            fig.canvas.draw_idle()

        fig._toggle_button = Button(
            plt.axes([0.9, 0.15, 0.1, 0.05]), 'dating'
        )
        fig._toggle_button.on_clicked(local_toggle)
        plt.show()

    def apply_smooth_filter_buttons(self, event):
        """Plot the data with an interactive Savitzky-Golay filter."""
        fig, ax = plt.subplots(figsize=(18, 5))

        state = {"window_length": 11, "polyorder": 3}

        fig._dating_handles = []
        fig._dating_visible = True

        text_win = fig.text(0.91, 0.35, '', fontsize=10)
        text_poly = fig.text(0.91, 0.3, '', fontsize=10)

        def plot_data():
            """Re-plot the data with current Savitzky-Golay parameters."""
            ax.clear()
            fig._dating_handles = []

            if self.mode == 'excel':
                for element_name in self.plottable_elements:
                    self.df_5 = self.quanti_sample_dict[self.sample_key]
                    element_index, element_label = self._get_element_column(
                        self.df_5, element_name
                    )
                    if element_index is None:
                        continue

                    B = self.df_5.transpose().values
                    DISTANCE = B[0]
                    CONCENTRATION = B[element_index]

                    wl = state["window_length"]
                    poly = state["polyorder"]

                    if wl >= len(CONCENTRATION):
                        wl = len(CONCENTRATION) - 1
                    if wl % 2 == 0:
                        wl -= 1
                    if poly >= wl:
                        poly = wl - 1

                    smoothed = savgol_filter(CONCENTRATION, wl, poly)

                    ax.plot(DISTANCE, smoothed, linewidth=0.5,
                            label=f'{self.sample_key} - {element_label}')
            else:
                for sample_key in self.sample_keys:
                    self.df_5 = self.quanti_sample_dict[sample_key]
                    element_index, element_label = self._get_element_column(
                        self.df_5, self.column_name
                    )
                    if element_index is None:
                        continue

                    B = self.df_5.transpose().values
                    DISTANCE = B[0]
                    CONCENTRATION = B[element_index]

                    wl = state["window_length"]
                    poly = state["polyorder"]

                    if wl >= len(CONCENTRATION):
                        wl = len(CONCENTRATION) - 1
                    if wl % 2 == 0:
                        wl -= 1
                    if poly >= wl:
                        poly = wl - 1

                    smoothed = savgol_filter(CONCENTRATION, wl, poly)

                    ax.plot(DISTANCE, smoothed, linewidth=0.5,
                            label=f'{sample_key} - {element_label}')

            if 'DISTANCE' in locals():
                self._add_dating_lines(ax, DISTANCE,
                                         fig._dating_handles,
                                         fig._dating_visible)

            ax.set_xlabel('Distance (mm)')
            ax.set_ylabel(self._ylabel('Filtered'))

            if self.mode == 'excel':
                fit_title_above_dates(ax, '{} - {} - filtered'.format(
                        self.sample_key, self.plottable_elements
                    ))
            else:
                fit_title_above_dates(ax, '{} - {} - filtered'.format(
                        self.column_name, self.sample_keys
                    ))

            if 'DISTANCE' in locals():
                ax.set_xlim(0, np.max(DISTANCE))
            ax.set_ylim(bottom=0)
            ax.legend()

            text_win.set_text(f'Window Length: {state["window_length"]}')
            text_poly.set_text(f'Polyorder: {state["polyorder"]}')

            fig.canvas.draw_idle()

        def local_toggle(event=None):
            """Toggle dating line visibility."""
            fig._dating_visible = not fig._dating_visible
            for lh in fig._dating_handles:
                lh.set_visible(fig._dating_visible)
            fig.canvas.draw_idle()

        fig._toggle_button = Button(
            plt.axes([0.92, 0.11, 0.060, 0.05]), 'dating'
        )
        fig._toggle_button.on_clicked(local_toggle)

        fig._button_win_plus = Button(
            plt.axes([0.96, 0.40, 0.025, 0.04]), 'W +'
        )
        fig._button_win_minus = Button(
            plt.axes([0.92, 0.40, 0.025, 0.04]), 'W -'
        )

        fig._button_poly_plus = Button(
            plt.axes([0.96, 0.45, 0.025, 0.04]), 'P +'
        )
        fig._button_poly_minus = Button(
            plt.axes([0.92, 0.45, 0.025, 0.04]), 'P -'
        )

        def update_window_plus(event):
            state["window_length"] += 2
            plot_data()

        def update_window_minus(event):
            if state["window_length"] > 3:
                state["window_length"] -= 2
                plot_data()

        def update_poly_plus(event):
            state["polyorder"] += 1
            plot_data()

        def update_poly_minus(event):
            if state["polyorder"] > 1:
                state["polyorder"] -= 1
                plot_data()

        fig._button_win_plus.on_clicked(update_window_plus)
        fig._button_win_minus.on_clicked(update_window_minus)
        fig._button_poly_plus.on_clicked(update_poly_plus)
        fig._button_poly_minus.on_clicked(update_poly_minus)

        plot_data()
        plt.show()
