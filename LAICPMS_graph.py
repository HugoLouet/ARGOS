# -*- coding: utf-8 -*-
"""
Quantified Data Visualization Module (Line Plots)
Created on Tue May  9 09:50:29 2023
Author: louet

Description:
    This module provides a PyQt5-based graphical interface for displaying
    quantified ICP-MS data as line plots (concentration vs. distance).

    Features:
      - Multi-element selection (up to 6 elements simultaneously)
      - Line selection from merged/averaged data
      - Log scale transformation (LOG button)
      - Min-Max normalization (NORM button)
      - Moving average smoothing (MOY button)
      - Savitzky-Golay filter with adjustable parameters (FILTRE button)
      - dating overlay (vertical lines from external Excel files)
      - Sapwood/heartwood boundary (darkred line, from
        dict_sapwood_heartwood_boundary.npy) shown with the dating lines
      - Toggle dating lines visibility
"""

import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import os
import glob

from matplotlib.widgets import Button
from scipy.signal import savgol_filter
from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtWidgets import (
    QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QGroupBox,
    QDialog, QListView, QWidget, QComboBox)
from PyQt5.QtCore import Qt
from sklearn.preprocessing import MinMaxScaler
from plot_layout import (DATE_LABEL_GID, date_label_transform,
                                fit_title_above_dates)
from LAICPMS_merge import parse_line_name, sample_id, merge_lines, boundary_year


def detect_unit(data_dict):
    """
    Return 'ppm' (quantified concentrations) or 'cps' (raw intensities).

    The unit is read from ``DataFrame.attrs['unit']`` set by the
    quantification / raw modules. For files saved before this metadata
    existed, it falls back on the key names: quantified entries end with
    '_quanti', raw ones do not.
    """
    units = set()
    for df in data_dict.values():
        unit = getattr(df, 'attrs', {}).get('unit')
        if unit in ('ppm', 'cps'):
            units.add(unit)
    if len(units) == 1:
        return units.pop()
    if len(units) > 1:
        return 'ppm'
    keys = list(data_dict.keys())
    if keys and all(str(k).endswith('_quanti') for k in keys):
        return 'ppm'
    return 'cps' if keys else 'ppm'


class MultiSelectComboBox(QWidget):
    """
    Custom multi-select combo box using a QListView with checkable items.

    Allows the user to select up to ``max_selections`` elements from a list.

    Attributes
    ----------
    model : QStandardItemModel
        The model holding checkable items.
    max_selections : int
        Maximum number of selectable items (default: 6).
    list_view : QListView
        The view displaying the items.
    button_validate : QPushButton
        Button to validate the selection.
    selected_items : list
        List of currently selected item texts (populated after validation).
    """

    def __init__(self, items):
        super(MultiSelectComboBox, self).__init__()

        self.model = QStandardItemModel()
        self.max_selections = 6
        self.selected_items = []  # FIX: initialize to avoid AttributeError

        for itemText in items:
            item = QStandardItem(itemText)
            item.setCheckable(True)
            self.model.appendRow(item)

        self.list_view = QListView()
        self.list_view.setModel(self.model)

        self.button_validate = QPushButton("Confirm")
        self.button_validate.clicked.connect(self.on_validate_clicked)

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_view)
        layout.addWidget(self.button_validate)

    def on_validate_clicked(self):
        """
        Validate the current selection.

        If the number of selected items exceeds ``max_selections``, disable
        all unchecked items. Otherwise, re-enable all items so the user can
        change their selection freely.
        """
        self.selected_items = self.get_selected_items()
        # FIX: re-enable all items first, then disable if over the limit
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() != Qt.Checked:
                if len(self.selected_items) >= self.max_selections:
                    item.setEnabled(False)
                else:
                    item.setEnabled(True)  # FIX: re-enable when within limit

    def get_selected_items(self):
        """
        Return the list of selected item texts (capped at ``max_selections``).

        Returns
        -------
        list
            List of selected item text strings.
        """
        selected_items = []

        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() == Qt.Checked:
                selected_items.append(item.text())

        return selected_items[:self.max_selections]


class Graph_plotting(QDialog):
    """
    Dialog for displaying quantified ICP-MS data as line plots.

    Loads quantified sample data from a temporary .npy file, merges and
    averages lines by sample/orientation, and provides an interactive
    interface with multiple plot transformation options.

    Attributes
    ----------
    quanti_sample : list
        List containing the first sample DataFrame (used for column names).
    quanti_sample_dict : dict
        Dictionary of all quantified sample DataFrames (original + merged).
    name_sample : list
        List of unique sample names.
    combo_box : QComboBox
        Dropdown for selecting the line to display.
    multi_select_combo : MultiSelectComboBox
        Multi-select widget for choosing elements to plot.
    selected_items : list
        Currently selected element names.
    line_name : str
        Currently selected line name.
    data : pd.DataFrame
        Data for the currently selected line.
    dating : pd.DataFrame
        dating data loaded from an external Excel file (may be empty).
    boundary_dict : dict
        Sapwood/heartwood boundary year per "<sample>_<orientation>" key,
        loaded from dict_sapwood_heartwood_boundary.npy (may be empty).
    line_handles : list
        List of matplotlib handles (dating lines/texts) toggled by the
        dating button.
    lines_visible : bool
        Whether dating lines are currently visible.

    Methods
    -------
    on_validate_clicked():
        Store the selected elements from the multi-select combo box.
    toggle_lines(event=None):
        Toggle visibility of dating vertical lines.
    plot_graph():
        Plot the selected elements as concentration vs. distance.
    apply_log_transform(event):
        Plot the data with a logarithmic (base 10) transformation.
    apply_norm_transform(event):
        Plot the data with Min-Max normalization.
    apply_smooth_transform(event, window_size=5):
        Plot the data with a moving average smoothing.
    apply_smooth_filter_buttons(event):
        Plot the data with an interactive Savitzky-Golay filter.
    """

    def __init__(self):
        super().__init__()
        
        
        
        # Load quantified sample data from temporary file
        quanti_sample = []
        quanti_sample.append(
            next(iter((np.load('quanti_sample_dict_temporaire_ICP.npy',
                              allow_pickle=True).item()).values())))
        quanti_sample_dict = np.load('quanti_sample_dict_temporaire_ICP.npy',
                                     allow_pickle=True).item()

        self.quanti_sample = quanti_sample
        self.quanti_sample_dict = quanti_sample_dict

        # Data type (ppm / cps) read from the metadata of the loaded data
        # (must be done BEFORE merging: merged/averaged frames lose attrs)
        self.unit = detect_unit(self.quanti_sample_dict)

        # Join multi-part lines and compute means (shared with the
        #     quantification export and data_vizualisation)
        self.name_sample = list({parse_line_name(n)[0] for n in self.quanti_sample_dict})
        merged = merge_lines(self.quanti_sample_dict)
        self.quanti_sample_dict_merged = {}
        for (sample, orientation, line), df in merged['lines'].items():
            key = f"{sample_id(sample, orientation)}_line_{line}_merged"
            self.quanti_sample_dict_merged[key] = df
        for (sample, orientation, part), df in merged['part_means'].items():
            key = f"{sample_id(sample, orientation)}_part_{part}_mean"
            self.quanti_sample_dict_merged[key] = df
        for (sample, orientation), df in merged['sample_means'].items():
            self.quanti_sample_dict_merged[f"{sample_id(sample, orientation)}_mean"] = df

        # Merge fused data into the main dictionary
        self.quanti_sample_dict.update(self.quanti_sample_dict_merged)

        self.df = self.quanti_sample[0]

        self.column_names = list(self.df.columns)
        self.lines_names = list(self.quanti_sample_dict.keys())

        # Build UI
        self.combo_box = QComboBox(self)
        self.combo_box.addItems(self.lines_names)

        self.multi_select_combo = MultiSelectComboBox(self.column_names)
        self.multi_select_combo.button_validate.clicked.connect(self.on_validate_clicked)

        self.plot_button = QPushButton('Plot', self)
        self.plot_button.clicked.connect(self.plot_graph)

        self.stop_button = QPushButton('Stop', self)
        self.stop_button.clicked.connect(self.close)

        self.message_group_box = QGroupBox(self)

        _what = "concentration (ppm)" if self.unit == 'ppm' else "intensity (cps)"
        message_label = QLabel(
            f"Choose the element(s) (5 max) whose {_what} will be "
            "plotted vs. distance (mm)\n WARNING: you must validate afterwards!"
        )
        info_label = QLabel("Note: to close the program/window, press Stop", self)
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
        
        self.setWindowTitle('Line plot')
        self.resize(700, 600)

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
        self.multi_select_combo.setStyleSheet(combo_box_style)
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

    def on_validate_clicked(self):
        """Store the selected elements from the multi-select combo box."""
        self.selected_items = self.multi_select_combo.get_selected_items()

    def _ylabel(self, kind=''):
        """
        Y-axis label according to the data type (metadata):
        'Concentration (ppm)' for quantified data, 'Intensity (cps)' for raw.
        ``kind`` is a prefix such as 'Normalized', 'Smoothed', 'Filtered'
        or 'LOG'.
        """
        base = 'Concentration' if self.unit == 'ppm' else 'Intensity'
        if kind == 'LOG':
            return f'{base} LOG ({self.unit})'
        if kind:
            return f'{kind} {base.lower()} ({self.unit})'
        return f'{base} ({self.unit})'

    def toggle_lines(self, event=None):
        """Toggle visibility of dating vertical lines."""
        self.lines_visible = not self.lines_visible
        for line_handle in self.line_handles:
            line_handle.set_visible(self.lines_visible)
        plt.draw()

    def _get_boundary_year(self, line_name):
        """Sapwood/heartwood boundary year of line_name (French or
        English orientation), or None. See LAICPMS_merge.boundary_year."""
        return boundary_year(getattr(self, 'boundary_dict', None), line_name)

    def _add_dating_lines(self, ax, DISTANCE, line_handles=None, lines_visible=None):
        """Add dating vertical lines to the given axes (no-op if empty).
        The sapwood/heartwood boundary year is drawn in darkred."""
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

            boundary_year = self._get_boundary_year(self.line_name)
            trans = date_label_transform(ax)

            for value, label in zip(filtered_dating.iloc[:, 1],
                                    filtered_dating.iloc[:, 0]):
                is_boundary = (boundary_year is not None
                               and int(label) == boundary_year)
                if is_boundary:
                    line_handle = ax.axvline(
                        x=value, color='darkred', linestyle='--', linewidth=2,
                        zorder=5, visible=lines_visible,
                        label='Sapwood/heartwood boundary')
                    ax.text(
                        value, 1.0, int(label), color='darkred', fontsize=10,
                        fontweight='bold', ha='center', va='bottom',
                        rotation=90, transform=trans, gid=DATE_LABEL_GID, visible=lines_visible)
                    
                else:
                    line_handle = ax.axvline(
                        x=value, color='red', linestyle='--',
                        visible=lines_visible)
                    ax.text(value, 1.0, int(label), color='black', fontsize=10,
                            ha='center', va='bottom', rotation=90, transform=trans, gid=DATE_LABEL_GID)
                line_handles.append(line_handle)
                
    def plot_graph(self):
        """Plot the selected elements as concentration vs. distance."""
        self.line_name = self.combo_box.currentText()
        sample = re.split(r'[_\s]+', self.line_name)[0]
        match_orientation = re.search(
            r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
            self.line_name, re.IGNORECASE
        )
        orientation = match_orientation.group(1).capitalize() if match_orientation else None
        try:
            dossier = np.load("path_folder_dating.npy", allow_pickle=True).item()
            if orientation:
                fichiers = glob.glob(
                    os.path.join(dossier, f"*{sample}*{orientation}*.xls*")
                )
                if not fichiers:
                    fichiers = glob.glob(
                        os.path.join(dossier, f"*{sample}*.xls*")
                    )
            else:
                fichiers = glob.glob(os.path.join(dossier, f"*{sample}*.xls*"))
            self.dating = pd.read_excel(fichiers[0]) if fichiers else pd.DataFrame()
        except (FileNotFoundError, OSError):
            self.dating = pd.DataFrame()
        if not hasattr(self, 'selected_items') or not self.selected_items:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Warning",
                                "Please select at least one element and click 'Confirm' first.")
            return
        self.element_name = self.selected_items
        nbr_element = len(self.element_name)
        self.data = self.quanti_sample_dict[self.line_name]
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)
        self.line_handles = []
        self.lines_visible = True
        
        # Keep the plotted data for Y_limit
        self.fig = fig
        self.ax = ax
        self._plot_data = []   # liste de (DISTANCE, CONCENTRATION, element_label)
        self._y_window_on = False
        for i in range(nbr_element):
            element_index = self.data.columns.get_loc(self.element_name[i])
            B = self.data.transpose().values
            DISTANCE = B[0]
            CONCENTRATION = B[element_index]
            element = self.element_name[i].split('_')[-1]
            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, label=f'{element}')
            # Saved to redraw the curves in Y_limit
            self._plot_data.append((DISTANCE, CONCENTRATION, element))
        self._add_dating_lines(ax, DISTANCE)
        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel())
        fit_title_above_dates(ax, '{} - {}'.format(self.line_name, self.element_name))
        ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()
        self._add_plot_buttons(fig)
        plt.show()
        
    
    
    
    def _add_plot_buttons(self, fig):
        """Add LOG, NORM, MOY, FILTRE, and dating buttons to the figure."""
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
        self.filtre_button = Button(filtre_button, 'S-G filter', color='lightgray',
                                     hovercolor='lightblue')
        self.filtre_button.on_clicked(self.apply_smooth_filter_buttons)

        self.toggle_button = Button(plt.axes([0.9, 0.21, 0.1, 0.05]),
                                    'dating', color='lightgray',
                                    hovercolor='lightblue')
        self.toggle_button.on_clicked(self.toggle_lines)
        
        self.y_limit_button = Button(plt.axes([0.9, 0.61, 0.1, 0.05]),
                                    'Y window', color='lightgray',
                                    hovercolor='lightblue')
        self.y_limit_button.on_clicked(self.Y_limit)
        
        
    def Y_limit(self, event):
        """Toggle Y window (mean ± σ) on the existing plot — no new figure."""
        ax = self.ax
        fig = self.fig
    
        # Toggle state
        self._y_window_on = not getattr(self, '_y_window_on', False)
    
        # Clear and re-plot
        ax.clear()
        self.line_handles = []
        last_DISTANCE = None
    
        for DISTANCE, CONCENTRATION, element in self._plot_data:
            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, label=f'{element}')
            last_DISTANCE = DISTANCE
    
            if self._y_window_on:
                conc_array = np.array(CONCENTRATION, dtype=float)
                conc_valid = conc_array[~np.isnan(conc_array)]
                if len(conc_valid) > 0:
                    mean_val = np.mean(conc_valid)
                    sigma_val = np.std(conc_valid)
                    min_val = np.min(conc_valid)    
                    ax.set_ylim(min_val, mean_val + sigma_val)
    
        # Re-add dating lines
        if last_DISTANCE is not None:
            self._add_dating_lines(ax, last_DISTANCE)
    
        # Restore labels & title
        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel())
        title_suffix = ' [±σ]' if self._y_window_on else ''
        fit_title_above_dates(ax, '{} - {}{}'.format(self.line_name, self.element_name, title_suffix))
        ax.set_xlim(0, np.max(last_DISTANCE))
        if not self._y_window_on:
            ax.set_ylim(bottom=0)
        ax.legend()
        
        # Update button label
        self.y_limit_button.label.set_text('Y window: ON' if self._y_window_on else 'Y window')
    
        fig.canvas.draw_idle()

    def apply_log_transform(self, event):
        
        """Plot the data with a logarithmic (base 10) transformation."""
        nbr_element = len(self.element_name)
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)
        #store state on fig to prevent garbage collection
        fig._dating_handles = []
        fig._dating_visible = True
        
        for i in range(nbr_element):
            self.data_2 = self.quanti_sample_dict[self.line_name].copy()
            # integer counts (cps) cannot hold log values: work in float
            self.data_2 = self.data_2.astype(
                {c: float for c in self.data_2.columns[1:]}, errors='ignore')
            self.data_2.iloc[:, 1:] = self.data_2.iloc[:, 1:].replace(0, 0.0001)
            self.data_2.iloc[:, 1:] = np.log10(self.data_2.iloc[:, 1:])
            element_index = self.data_2.columns.get_loc(self.element_name[i])
            B = self.data_2.transpose().values
            DISTANCE = B[0]
            CONCENTRATION = B[element_index]
            element = self.element_name[i].split('_')[-1]
            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, label=f'{element}')
        
        self._add_dating_lines(ax, DISTANCE)
        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel('LOG'))
        fit_title_above_dates(ax, '{} - {}'.format(self.line_name, self.element_name))
        ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()
        
        self.toggle_button = Button(plt.axes([0.9, 0.21, 0.1, 0.05]),
                                    'dating', color='lightgray',
                                    hovercolor='lightblue')
        self.toggle_button.on_clicked(self.toggle_lines)
        
        plt.show()
    def apply_norm_transform(self, event):
        
        """Plot the data with Min-Max normalization."""
        nbr_element = len(self.element_name)
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)
        fig._dating_handles = []
        fig._dating_visible = True
        
        for i in range(nbr_element):
            self.df_3 = self.data
            scaler = MinMaxScaler()
            normalized_data = scaler.fit_transform(self.df_3.iloc[:, 1:])
            self.normalized_df = pd.concat(
                [self.df_3.iloc[:, [0]],
                 pd.DataFrame(normalized_data, columns=self.df_3.columns[1:])],
                axis=1
            )
            element_index = self.normalized_df.columns.get_loc(self.element_name[i])
            B = self.normalized_df.transpose().values
            DISTANCE = B[0]
            CONCENTRATION = B[element_index]
            element = self.element_name[i].split('_')[-1]
            ax.plot(DISTANCE, CONCENTRATION, linewidth=0.5, label=f'{element}')
        
        self._add_dating_lines(ax, DISTANCE)
        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel('Normalized'))
        fit_title_above_dates(ax, '{} - {}'.format(self.line_name, self.element_name))
        ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()
        
        self.toggle_button = Button(plt.axes([0.9, 0.21, 0.1, 0.05]),
                                    'dating', color='lightgray',
                                    hovercolor='lightblue')
        self.toggle_button.on_clicked(self.toggle_lines)
        
        plt.show()
        
    def apply_smooth_transform(self, event, window_size=5):
        
        """Plot the data with a moving average smoothing."""
        nbr_element = len(self.element_name)
        fig = plt.figure(figsize=(18, 5))
        ax = fig.add_subplot(111)
        fig._dating_handles = []
        fig._dating_visible = True
        
        for i in range(nbr_element):
            self.df_4 = self.data
            element_index = self.df_4.columns.get_loc(self.element_name[i])
            B = self.df_4.transpose().values
            DISTANCE = B[0]
            CONCENTRATION = B[element_index]
            smoothed_concentration = pd.Series(CONCENTRATION).rolling(
                window=window_size, center=True
            ).mean()
            element = self.element_name[i].split('_')[-1]
            ax.plot(DISTANCE, smoothed_concentration, linewidth=0.5, label=f'{element}')
       
        self._add_dating_lines(ax, DISTANCE)
        ax.set_xlabel('Distance (mm)')
        ax.set_ylabel(self._ylabel('Smoothed'))
        fit_title_above_dates(ax, '{} - {}'.format(self.line_name, self.element_name))
        ax.set_xlim(0, np.max(DISTANCE))
        ax.set_ylim(bottom=0)
        ax.legend()
        
        self.toggle_button = Button(plt.axes([0.9, 0.21, 0.1, 0.05]),
                                    'dating', color='lightgray',
                                    hovercolor='lightblue')
        self.toggle_button.on_clicked(self.toggle_lines)
        
        plt.show()
        
    def apply_smooth_filter_buttons(self, event):
        
        """Plot the data with an interactive Savitzky-Golay filter."""
        nbr_element = len(self.element_name)
        self.df_3 = self.data
        fig, ax = plt.subplots(figsize=(18, 5))
        state = {"window_length": 11, "polyorder": 3}
        #store dating state on fig
        fig._dating_handles = []
        fig._dating_visible = True
        text_win = fig.text(0.91, 0.35, '', fontsize=10)
        text_poly = fig.text(0.91, 0.3, '', fontsize=10)
        
        def plot_data():
            ax.clear()
            fig._dating_handles = []
            for i in range(nbr_element):
                element_index = self.df_3.columns.get_loc(self.element_name[i])
                B = self.df_3.transpose().values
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
                element = self.element_name[i].split('_')[-1]
                ax.plot(DISTANCE, smoothed, linewidth=0.5, label=f'{element}')
            
            self._add_dating_lines(ax, DISTANCE)
            ax.set_xlabel('Distance (mm)')
            ax.set_ylabel(self._ylabel('Filtered'))
            fit_title_above_dates(ax, '{} - {} - filtered'.format(self.line_name, self.element_name))
            ax.set_xlim(0, np.max(DISTANCE))
            ax.set_ylim(bottom=0)
            ax.legend()
            text_win.set_text(f'Window Length: {state["window_length"]}')
            text_poly.set_text(f'Polyorder: {state["polyorder"]}')
            fig.canvas.draw_idle()
            
        self.toggle_button = Button(plt.axes([0.9, 0.21, 0.1, 0.05]),
                                    'dating', color='lightgray',
                                    hovercolor='lightblue')
        self.toggle_button.on_clicked(self.toggle_lines)
        
        
        fig._button_win_plus = Button(plt.axes([0.96, 0.40, 0.025, 0.04]), 'W +')
        fig._button_win_minus = Button(plt.axes([0.92, 0.40, 0.025, 0.04]), 'W -')
        fig._button_poly_plus = Button(plt.axes([0.96, 0.45, 0.025, 0.04]), 'P +')
        fig._button_poly_minus = Button(plt.axes([0.92, 0.45, 0.025, 0.04]), 'P -')
        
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
