# -*- coding: utf-8 -*-
"""
Lagged correlation analysis for dendrochemistry data.
Created on Mon Aug 31 15:15:38 2026
Author: louet


Computes lagged Pearson or Spearman correlations between tree-ring
element concentrations (XRF / LA-ICP-MS) and environmental variables
(rainfall, temperature, piezometry, ring width), with a configurable
lag range (0 to +20 years: environment leads or is concomitant with
tree chemistry). An optional data window (spatial in mm, temporal in
years) can restrict the tree years used. Results are displayed as a
heatmap and a text summary.
"""

import numpy as np
import pandas as pd
import glob
import os
import re
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from pathlib import Path
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListView, QWidget, QMessageBox, QTextEdit, QSpinBox,
    QGroupBox, QScrollArea, QRadioButton, QButtonGroup, QCheckBox,
    QLineEdit
)
from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtCore import Qt
from scipy.stats import pearsonr, spearmanr



_LIST_VIEW_STYLE = '''
    QListView {
        background-color: white;
        color: black;
        border: 1px solid black;
        border-radius: 2px;
    }
'''

_BUTTON_STYLE = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        padding: 10px;
        font-size: 20px;
    }
    QPushButton:hover {
        background-color: orange;
    }
'''

_SMALL_BUTTON_STYLE = '''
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
    QPushButton:checked {
        background-color: orange;
    }
    QPushButton:checked:hover {
        background-color: darkorange;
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
    QPushButton:pressed {
        background-color: orange;
    }
"""

_SELECT_ALL_STYLE = '''
    QPushButton {
        background-color: green;
        color: white;
        border: 1px solid black;
        border-radius: 6px;
        padding: 6px;
        font-size: 12px;
    }
    QPushButton:hover {
        background-color: orange;
    }
'''

_CHECKBOX_STYLE = '''
    QCheckBox {
        font-size: 14px;
        font-weight: bold;
        spacing: 8px;
    }
'''

_GROUP_BOX_STYLE = '''
    QGroupBox {
        font-size: 14px;
        font-weight: bold;
        border: 1px solid gray;
        border-radius: 6px;
        margin-top: 10px;
        padding-top: 10px;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 5px;
    }
'''

_SPINBOX_STYLE = '''
    QSpinBox {
        font-size: 14px;
        padding: 4px;
        border: 1px solid gray;
        border-radius: 4px;
        background-color: white;
    }
'''

_RADIO_STYLE = '''
    QRadioButton {
        font-size: 14px;
        font-weight: bold;
        spacing: 8px;
    }
'''


def clr_transform(df):
    """Apply centered log-ratio (CLR) transformation to compositional data."""
    data = df.values + 1e-6
    log_data = np.log(data)
    clr = log_data - log_data.mean(axis=1, keepdims=True)
    return pd.DataFrame(clr, index=df.index, columns=df.columns)


class MultiSelectComboBox(QWidget):
    """Custom combo box widget allowing multiple item selection via checkboxes."""

    def __init__(self, items):
        super().__init__()
        self.model = QStandardItemModel()
        for item_text in items:
            item = QStandardItem(item_text)
            item.setCheckable(True)
            self.model.appendRow(item)
        self.list_view = QListView()
        self.list_view.setModel(self.model)
        self.list_view.setStyleSheet(_LIST_VIEW_STYLE)
        layout = QVBoxLayout(self)
        layout.addWidget(self.list_view)

    def get_selected_items(self):
        selected = []
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() == Qt.Checked:
                selected.append(item.text())
        return selected

    def toggle_all(self):
        all_checked = all(
            self.model.item(row).checkState() == Qt.Checked
            for row in range(self.model.rowCount())
        )
        new_state = Qt.Unchecked if all_checked else Qt.Checked
        for row in range(self.model.rowCount()):
            self.model.item(row).setCheckState(new_state)


class LaggedCorrelation(QDialog):
    """
    Dialog for computing lagged correlations between dendrochemistry
    and environmental variables.

    Loads XRF and/or LA-ICP-MS averaged data (same NPY pipeline as ACP),
    matches each sample with its dating file, assigns years to distance
    rows, computes mean concentrations per year, then lets the user
    select elements and environmental variables to compute lagged
    Pearson or Spearman correlations over a configurable lag window
    (lag >= 0: environment leads tree).

    A data window (spatial: distance in mm on raw data; temporal: year
    range on the yearly index) can restrict the tree years used, like
    in the CorrelMatrix and PCA tools. Environmental values from years
    BEFORE the window start are still used for positive lags (they are
    the inputs that shaped the tree chemistry of the window years).
    """

    #Regex for fusion/merge detection
    _MERGE_RE = re.compile(r'_(?:merge[d]?|fusion)_?(.*)$', re.IGNORECASE)

    @staticmethod
    def _assign_years(df, dating_df):
        """Assign a Year to each distance row of df using the dating table."""
        dating_df = dating_df.sort_values("Distance").reset_index(drop=True)

        distances_sorted = dating_df["Distance"].values
        years_sorted = dating_df["Year"].values
        dist_values = df["distance(mm)"].values
        idx = np.searchsorted(distances_sorted, dist_values, side='left')
        valid = idx < len(years_sorted)
        year_result = np.full(len(df), np.nan)
        clipped_idx = np.clip(idx, 0, len(years_sorted) - 1)
        year_result[valid] = years_sorted[clipped_idx[valid]]
        df = df.assign(Year=year_result)

        return df.dropna(subset=["Year"])

    @staticmethod
    def _year_mean(df):
        """Compute mean concentrations per Year (distance column dropped)."""
        df_year = df.drop(columns=["distance(mm)"], errors="ignore")
        return df_year.groupby("Year").mean()

    def __init__(self, parameter_list):
        super().__init__()
        self.list_parametre = parameter_list

        self.sample_moy_XRF = {}
        self.sample_moy_LAICPMS = {}
        # Raw (distance-indexed) data kept for spatial windows
        self.sample_raw_XRF = {}
        self.sample_raw_LAICPMS = {}

        #Load raw data from NPY files
        average_XRF = {}
        average_LAICPMS = {}

        if "XRF" in self.list_parametre:
            average_XRF = np.load(
                'XRF_dict_temp.npy', allow_pickle=True
            ).item()

        if "LA-ICP-MS" in self.list_parametre:
            average_LAICPMS = np.load(
                'LAICPMS_dict_temp.npy', allow_pickle=True
            ).item()

        #Load sapwood/heartwood limits if available
        file_path = Path("dict_sapwood_heartwood_boundary.npy")
        if file_path.exists():
            self.limits = np.load(
                "dict_sapwood_heartwood_boundary.npy", allow_pickle=True
            ).item()
        else:
            self.limits = {}

        #Process XRF data
        if average_XRF:
            average_XRF = self.get_merged_samples(average_XRF)
            for spl in average_XRF:
                dating_df = self.load_dating(spl)
                if dating_df.empty:
                    continue
                raw = average_XRF[spl]["Mean"]
                self.sample_raw_XRF[spl] = raw.copy()
                self.sample_moy_XRF[spl] = self._year_mean(
                    self._assign_years(raw, dating_df)
                )

        #Process LA-ICP-MS data
        if average_LAICPMS:
            average_LAICPMS = self.get_merged_samples(average_LAICPMS)
            for spl in average_LAICPMS:
                dating_df = self.load_dating(spl)
                if dating_df.empty:
                    continue
                raw = average_LAICPMS[spl]["Mean"]
                self.sample_raw_LAICPMS[spl] = raw.copy()
                self.sample_moy_LAICPMS[spl] = self._year_mean(
                    self._assign_years(raw, dating_df)
                )

        #Sort dictionaries by sample name
        self.sample_moy_XRF = {
            k: self.sample_moy_XRF[k]
            for k in sorted(self.sample_moy_XRF, key=self.sort_key)
        }
        self.sample_moy_LAICPMS = {
            k: self.sample_moy_LAICPMS[k]
            for k in sorted(self.sample_moy_LAICPMS, key=self.sort_key)
        }

        #Collect element names and sample lists
        self.element_names = []
        self.samples_list = []

        if self.sample_moy_XRF:
            self.first_sample_XRF = next(iter(self.sample_moy_XRF.values()))
            self.element_names_XRF = list(self.first_sample_XRF.columns)
            for key in self.sample_moy_XRF.keys():
                self.samples_list.append(key + "_XRF")
            for elt in self.element_names_XRF:
                self.element_names.append(elt + "_XRF")

        if self.sample_moy_LAICPMS:
            self.first_sample_laser = next(iter(self.sample_moy_LAICPMS.values()))
            self.element_names_laser = list(self.first_sample_laser.columns)
            for key in self.sample_moy_LAICPMS.keys():
                self.samples_list.append(key + "_LA-ICP-MS")
            for elt in self.element_names_laser:
                self.element_names.append(elt + "_LA-ICP-MS")

        #Environmental data (auto-loaded from NPY)
        self.env_data = {}
        self.piezo_stations = []
        self._load_env_npy()

        #Build UI
        self._build_ui()


    def load_dating(self, sample):
        """Load the dating Excel file matching the given sample name."""
        match_orientation = re.search(
            r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
            sample, re.IGNORECASE
        )
        orientation = (
            match_orientation.group(1).lower()
            if match_orientation else None
        )
        try:
            if not hasattr(self, '_dating_files_cache'):
                folder = np.load(
                    "path_folder_dating.npy", allow_pickle=True
                ).item()
                self._dating_files_cache = glob.glob(
                    os.path.join(folder, "*.xls*")
                )
                self._dating_folder = folder
            else:
                folder = self._dating_folder

            if orientation:
                files = [
                    f for f in self._dating_files_cache
                    if sample.lower() in os.path.basename(f).lower()
                    and orientation.lower() in os.path.basename(f).lower()
                ]
                if not files:
                    files = [
                        f for f in self._dating_files_cache
                        if sample.lower() in os.path.basename(f).lower()
                    ]
            else:
                files = [
                    f for f in self._dating_files_cache
                    if sample.lower() in os.path.basename(f).lower()
                ]

            df = pd.read_excel(files[0]) if files else pd.DataFrame()

            if df.empty or len(df.columns) < 2:
                return pd.DataFrame()

            df = df.iloc[:, :2]
            df.columns = ["Year", "Distance"]
        except (FileNotFoundError, OSError):
            df = pd.DataFrame()
        return df

    def get_base_and_suffix(self, name):
        """If name contains a fusion/merge marker, return (base_name, result_key)."""
        match = self._MERGE_RE.search(name)
        if not match:
            return None, None
        base = name[:match.start()]
        suffix = match.group(1).strip()
        result_key = f"{base}_{suffix}" if suffix else base
        return base, result_key

    def get_merged_samples(self, file):
        """Return a dictionary keeping only merged/fused samples when they exist."""
        names_with_merge = set()
        for name in file:
            base, _ = self.get_base_and_suffix(name)
            if base is not None:
                names_with_merge.add(base)

        merged_dict = {}
        for name, lines_dict in file.items():
            base, result_key = self.get_base_and_suffix(name)
            if base is not None:
                merged_dict[result_key] = lines_dict
            else:
                if name not in names_with_merge:
                    part_base = re.split(r'_part(?:ie)?_', name)[0]
                    if part_base not in names_with_merge:
                        merged_dict[name] = lines_dict
        return merged_dict

    def sort_key(self, k):
        return tuple(int(x) for x in re.findall(r'\d+', k))

    def get_zone(self, name):
        nums = re.findall(r'\d+', name)
        return int(nums[0]) if nums else 0

    def get_part(self, name):
        nums = re.findall(r'\d+', name)
        return int(nums[1]) if len(nums) > 1 else 0

    def _load_env_npy(self):
        """Auto-load environmental NPY files if they exist."""
        #Rainfall
        if "rainfall" in self.list_parametre:
            raw = np.load("df_rainfall_temp.npy", allow_pickle=True)
            df = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
            df.columns = ["Year", "Rainfall"]
            df = df.set_index("Year")
            self.env_data["rainfall"] = df

        #Temperature
        if "temperature" in self.list_parametre:
            raw = np.load("df_temperature_temp.npy", allow_pickle=True)
            df = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
            df.columns = ["Year", "Temperature"]
            df = df.set_index("Year")
            self.env_data["temperature"] = df

        #Piezometry
        if "piezometry" in self.list_parametre:
            raw = np.load("df_piezo_temp.npy", allow_pickle=True).item()
            self.piezo_stations = sorted(raw.keys())
            self.env_data["piezo_raw"] = raw

        #Ring width
        raw = np.load("ring_width.npy", allow_pickle=True).item()
        ring_dfs = []
        for sample, df in raw.items():
            if isinstance(df, pd.DataFrame):
                year_col = [c for c in df.columns
                            if c.lower() in ("year", "année", "annee")][0]
                val_col = [c for c in df.columns if c != year_col][0]
                df = df[[year_col, val_col]].copy()
                df.columns = ["Year", "RingWidth"]
                df = df.set_index("Year")
                ring_dfs.append(df)
        if ring_dfs:
            ring_merged = pd.concat(ring_dfs, axis=1)
            ring_merged = ring_merged.T.groupby(level=0).mean().T
            self.env_data["ring"] = ring_merged


    def _build_ui(self):
        """Create widgets, apply styles, and assemble the dialog layout."""
        self.element_select = MultiSelectComboBox(self.element_names)
        self.element_select.setStyleSheet(_LIST_VIEW_STYLE)

        self.sample_select = MultiSelectComboBox(self.samples_list)
        self.sample_select.setStyleSheet(_LIST_VIEW_STYLE)

        #Compute button
        self.compute_button = QPushButton("Compute Lagged Correlation")
        self.compute_button.setStyleSheet(_BUTTON_STYLE)
        self.compute_button.setFixedSize(280, 80)

        self.close_button = QPushButton("Close")
        self.close_button.setStyleSheet(_BUTTON_CLOSE_STYLE)
        self.close_button.setFixedSize(200, 80)

        #"Select all" buttons
        self.select_all_button = QPushButton("Select all samples")
        self.select_all_elements_button = QPushButton("Select all elements")
        self.select_all_button.setStyleSheet(_SELECT_ALL_STYLE)
        self.select_all_elements_button.setStyleSheet(_SELECT_ALL_STYLE)
        self.select_all_button.setFixedHeight(30)
        self.select_all_elements_button.setFixedHeight(30)

        #Lag range spinboxes (lag >= 0 only: environment leads tree)
        self.spin_lag_min = QSpinBox()
        self.spin_lag_min.setRange(0, 20)
        self.spin_lag_min.setValue(0)
        self.spin_lag_min.setStyleSheet(_SPINBOX_STYLE)

        self.spin_lag_max = QSpinBox()
        self.spin_lag_max.setRange(0, 20)
        self.spin_lag_max.setValue(5)
        self.spin_lag_max.setStyleSheet(_SPINBOX_STYLE)

        #Correlation method radio buttons
        self.rb_pearson = QRadioButton("Pearson")
        self.rb_spearman = QRadioButton("Spearman")
        self.rb_spearman.setChecked(True)  # Spearman by default
        self.rb_pearson.setStyleSheet(_RADIO_STYLE)
        self.rb_spearman.setStyleSheet(_RADIO_STYLE)

        self.method_group = QButtonGroup()
        self.method_group.addButton(self.rb_pearson)
        self.method_group.addButton(self.rb_spearman)

        layout = QVBoxLayout()


        #  Group 1: Selection (samples + elements)
        group_selection = QGroupBox("Selection")
        group_selection.setStyleSheet(_GROUP_BOX_STYLE)

        horizontal_layout = QHBoxLayout()

        # Sample column
        sample_layout = QVBoxLayout()
        sample_label = QLabel("Sample(s):")
        sample_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        sample_layout.addWidget(sample_label)
        sample_layout.addWidget(self.sample_select)
        sample_layout.addWidget(self.select_all_button)
        horizontal_layout.addLayout(sample_layout)

        # Element column
        element_layout = QVBoxLayout()
        element_label = QLabel("Element(s):")
        element_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        element_layout.addWidget(element_label)
        element_layout.addWidget(self.element_select)
        element_layout.addWidget(self.select_all_elements_button)
        horizontal_layout.addLayout(element_layout)

        group_selection.setLayout(horizontal_layout)
        layout.addWidget(group_selection)


        #  Group 2: Data Window
        group_window = QGroupBox("Data Window")
        group_window.setStyleSheet(_GROUP_BOX_STYLE)

        self.cb_full_data = QPushButton("Complete Data")
        self.cb_window = QPushButton("Select Data Window")
        self.cb_full_data.setCheckable(True)
        self.cb_window.setCheckable(True)
        self.cb_full_data.setChecked(True)
        self.cb_full_data.setStyleSheet(_SMALL_BUTTON_STYLE)
        self.cb_window.setStyleSheet(_SMALL_BUTTON_STYLE)
        self.cb_full_data.setFixedSize(200, 40)
        self.cb_window.setFixedSize(200, 40)
        self.cb_full_data.clicked.connect(
            lambda: self._toggle_method(self.cb_full_data, self.cb_window)
        )
        self.cb_window.clicked.connect(
            lambda: self._toggle_method(self.cb_window, self.cb_full_data)
        )

        window_btn_layout = QHBoxLayout()
        window_btn_layout.addStretch()
        window_btn_layout.addWidget(self.cb_full_data)
        window_btn_layout.addStretch()
        window_btn_layout.addWidget(self.cb_window)
        window_btn_layout.addStretch()

        # Distance / year inputs
        self.dist1_input = QLineEdit()
        self.dist1_input.setPlaceholderText("Distance 1 (mm)")
        self.dist2_input = QLineEdit()
        self.dist2_input.setPlaceholderText("Distance 2 (mm)")
        self.year_start_input = QLineEdit()
        self.year_start_input.setPlaceholderText("Start Year")
        self.year_end_input = QLineEdit()
        self.year_end_input.setPlaceholderText("End Year")

        for w in (self.dist1_input, self.dist2_input,
                  self.year_start_input, self.year_end_input):
            w.setEnabled(False)

        dist_layout = QHBoxLayout()
        dist_layout.addWidget(self.dist1_input)
        dist_layout.addWidget(self.dist2_input)
        dist_layout.addWidget(self.year_start_input)
        dist_layout.addWidget(self.year_end_input)

        window_vlayout = QVBoxLayout()
        window_vlayout.addLayout(window_btn_layout)
        window_vlayout.addLayout(dist_layout)
        group_window.setLayout(window_vlayout)
        layout.addWidget(group_window)

        self.cb_window.clicked.connect(self._toggle_window_inputs)
        self.cb_full_data.clicked.connect(self._toggle_window_inputs)

        # Update placeholders when sample selection changes
        self.sample_select.model.itemChanged.connect(
            lambda: self._update_window_placeholders()
            if self.cb_window.isChecked() else None
        )


        #  Group 3: Environmental Variables
        group_env = QGroupBox("Environmental Variables")
        group_env.setStyleSheet(_GROUP_BOX_STYLE)

        self.cb_rainfall = QCheckBox("Rainfall")
        self.cb_temp = QCheckBox("Temperature")
        self.cb_ring = QCheckBox("Ring width")
        self.cb_rainfall.setEnabled("rainfall" in self.env_data)
        self.cb_temp.setEnabled("temperature" in self.env_data)
        self.cb_ring.setEnabled("ring" in self.env_data)
        for cb in [self.cb_rainfall, self.cb_temp, self.cb_ring]:
            cb.setStyleSheet(_CHECKBOX_STYLE)

        env_layout = QVBoxLayout()
        env_checks_layout = QHBoxLayout()
        env_checks_layout.addWidget(self.cb_rainfall)
        env_checks_layout.addWidget(self.cb_temp)
        env_checks_layout.addWidget(self.cb_ring)
        env_checks_layout.addStretch()
        env_layout.addLayout(env_checks_layout)
        group_env.setLayout(env_layout)
        layout.addWidget(group_env)


        #  Group 4: Piezo Stations
        if len(self.piezo_stations) > 0:
            group_piezo = QGroupBox("Piezo Stations")
            group_piezo.setStyleSheet(_GROUP_BOX_STYLE)
            self.piezo_select = MultiSelectComboBox(self.piezo_stations)
            piezo_layout = QVBoxLayout()
            piezo_layout.addWidget(self.piezo_select)
            group_piezo.setLayout(piezo_layout)
            layout.addWidget(group_piezo)
        else:
            self.piezo_select = MultiSelectComboBox([])


        #  Group 5: Lag range
        group_lag = QGroupBox("Lag Range (years)")
        group_lag.setStyleSheet(_GROUP_BOX_STYLE)

        lag_layout = QHBoxLayout()
        lbl_min = QLabel("Min lag:")
        lbl_min.setStyleSheet("font-size: 14px; font-weight: bold;")
        lbl_max = QLabel("Max lag:")
        lbl_max.setStyleSheet("font-size: 14px; font-weight: bold;")
        lag_layout.addWidget(lbl_min)
        lag_layout.addWidget(self.spin_lag_min)
        lag_layout.addSpacing(20)
        lag_layout.addWidget(lbl_max)
        lag_layout.addWidget(self.spin_lag_max)
        lag_layout.addStretch()

        # Help text
        lag_help = QLabel(
            "Lag = 0 → same year.  Positive lag → environment leads tree "
            "(e.g. lag=2 means rainfall from 2 years earlier is compared "
            "to tree chemistry of the current year).\n"
            "Negative lags (tree leading environment) are disabled: no "
            "causal mechanism supports them.\n"
            "Note: with many lags, read p-values cautiously (multiple "
            "testing) — the best lag is exploratory, not confirmatory."
        )
        lag_help.setStyleSheet("font-size: 11px; color: gray;")
        lag_help.setWordWrap(True)

        lag_v = QVBoxLayout()
        lag_v.addLayout(lag_layout)
        lag_v.addWidget(lag_help)
        group_lag.setLayout(lag_v)
        layout.addWidget(group_lag)


        #  Group 6: Correlation Method
        group_method = QGroupBox("Correlation Method")
        group_method.setStyleSheet(_GROUP_BOX_STYLE)

        method_layout = QHBoxLayout()
        method_layout.addWidget(self.rb_pearson)
        method_layout.addWidget(self.rb_spearman)

        method_help = QLabel(
            "Pearson: linear relationship, sensitive to outliers.\n"
            "Spearman: monotonic relationship, robust to outliers "
            "(recommended for dendrochemistry)."
        )
        method_help.setStyleSheet("font-size: 11px; color: gray;")
        method_help.setWordWrap(True)

        method_v = QVBoxLayout()
        method_v.addLayout(method_layout)
        method_v.addWidget(method_help)
        group_method.setLayout(method_v)
        layout.addWidget(group_method)


        #  Buttons (centered, bottom)
        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.compute_button)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.close_button)
        bottom_layout.addStretch()
        layout.addLayout(bottom_layout)

        self.setLayout(layout)
        self.setWindowTitle("Lagged Correlation")
        self.resize(700, 1050)

        self.compute_button.clicked.connect(self.run_lagged_correlation)
        self.select_all_button.clicked.connect(self.sample_select.toggle_all)
        self.select_all_elements_button.clicked.connect(
            self.element_select.toggle_all
        )
        self.close_button.clicked.connect(self.closed)

    def closed(self):
        self.close()

    def _toggle_method(self, active_btn, inactive_btn):
        active_btn.setChecked(True)
        inactive_btn.setChecked(False)

    def _toggle_window_inputs(self):
        enabled = self.cb_window.isChecked()
        for w in (self.dist1_input, self.dist2_input,
                  self.year_start_input, self.year_end_input):
            w.setEnabled(enabled)
        if enabled:
            self._update_window_placeholders()

    def _update_window_placeholders(self):
        """Update placeholder text with min/max distances and years
        for selected samples."""
        selected = self.sample_select.get_selected_items()

        if not selected:
            self.dist1_input.setPlaceholderText("Select samples first")
            self.dist2_input.setPlaceholderText("Select samples first")
            self.year_start_input.setPlaceholderText("Select samples first")
            self.year_end_input.setPlaceholderText("Select samples first")
            return

        all_dists = []
        all_years = []

        for item in selected:
            if item.endswith("_XRF"):
                sample_name = item[:-4]
                raw = self.sample_raw_XRF.get(sample_name)
            elif item.endswith("_LA-ICP-MS"):
                sample_name = item[:-10]
                raw = self.sample_raw_LAICPMS.get(sample_name)
            else:
                continue

            if raw is not None and "distance(mm)" in raw.columns:
                all_dists.extend([
                    raw["distance(mm)"].min(),
                    raw["distance(mm)"].max()
                ])

            dating = self.load_dating(sample_name)
            if not dating.empty:
                all_years.extend([
                    dating["Year"].min(),
                    dating["Year"].max()
                ])

        if all_dists:
            d_min, d_max = min(all_dists), max(all_dists)
            self.dist1_input.setPlaceholderText(f"Min: {d_min:.2f} mm")
            self.dist2_input.setPlaceholderText(f"Max: {d_max:.2f} mm")
        else:
            self.dist1_input.setPlaceholderText("Distance 1 (mm)")
            self.dist2_input.setPlaceholderText("Distance 2 (mm)")

        if all_years:
            y_min, y_max = int(min(all_years)), int(max(all_years))
            self.year_start_input.setPlaceholderText(f"Min: {y_min}")
            self.year_end_input.setPlaceholderText(f"Max: {y_max}")
        else:
            self.year_start_input.setPlaceholderText("No dating file")
            self.year_end_input.setPlaceholderText("No dating file")

    def _get_windowed_sample(self, sample_name, kind, window_params):
        """
        Return the per-year mean data of a sample, with the data window
        applied if one is active.

        Priority (same as CorrelMatrix and PCA): year window if both
        year fields are filled, otherwise distance window.
        """
        if kind == "XRF":
            default = self.sample_moy_XRF.get(sample_name)
            raw = self.sample_raw_XRF.get(sample_name)
        else:
            default = self.sample_moy_LAICPMS.get(sample_name)
            raw = self.sample_raw_LAICPMS.get(sample_name)

        if default is None:
            return None

        if not window_params:
            return default

        ys = window_params.get('year_start')
        ye = window_params.get('year_end')
        d1 = window_params.get('distance1')
        d2 = window_params.get('distance2')

        # Temporal window: filter directly on the year index
        if ys and ye:
            y1, y2 = float(ys), float(ye)
            if y1 > y2:
                y1, y2 = y2, y1
            result = default[(default.index >= y1) & (default.index <= y2)]
            if result.empty:
                print(f"[{sample_name}] No years in [{y1:.0f}; {y2:.0f}], "
                      f"skipping.")
                return None
            return result

        # Spatial window: filter raw distances, then rebuild years
        if d1 and d2:
            if raw is None:
                return default
            dd1, dd2 = float(d1), float(d2)
            if dd1 > dd2:
                dd1, dd2 = dd2, dd1
            filtered = raw[
                (raw["distance(mm)"] >= dd1) &
                (raw["distance(mm)"] <= dd2)
            ]
            if filtered.empty:
                print(f"[{sample_name}] No data in [{dd1}; {dd2}] mm, "
                      f"skipping.")
                return None
            dating_df = self.load_dating(sample_name)
            if dating_df.empty:
                return None
            return self._year_mean(self._assign_years(filtered, dating_df))

        return default

    #  Core computation

    def _get_corr_func(self):
        """Return the appropriate correlation function based on radio selection."""
        if self.rb_pearson.isChecked():
            return pearsonr, "Pearson"
        else:
            return spearmanr, "Spearman"

    def _build_element_matrix(self, selected, selected_elements, window_params=None):
        """
        Build a year-indexed DataFrame of selected elements, averaged
        across selected samples, with the data window applied per sample.
        Same logic as PCA.run_pca.
        """
        xrf_dfs = []
        la_dfs = []

        for item in selected:
            if item.endswith("_XRF"):
                sample_name = item[:-4]
                df = self._get_windowed_sample(sample_name, "XRF",
                                               window_params)
                if df is not None and not df.empty:
                    xrf_dfs.append(df)
            elif item.endswith("_LA-ICP-MS"):
                sample_name = item[:-10]
                df = self._get_windowed_sample(sample_name, "LA-ICP-MS",
                                               window_params)
                if df is not None and not df.empty:
                    la_dfs.append(df)

        combined_parts = []
        if xrf_dfs:
            xrf_merged = pd.concat(xrf_dfs, axis=1)
            xrf_merged = xrf_merged.T.groupby(level=0).mean().T
            xrf_merged.columns = [f"{c}_XRF" for c in xrf_merged.columns]
            combined_parts.append(xrf_merged)
        if la_dfs:
            la_merged = pd.concat(la_dfs, axis=1)
            la_merged = la_merged.T.groupby(level=0).mean().T
            la_merged.columns = [f"{c}_LA-ICP-MS" for c in la_merged.columns]
            combined_parts.append(la_merged)
        if not combined_parts:
            return None

        merged = pd.concat(combined_parts, axis=1)

        # Filter to selected elements only
        cols_to_keep = []
        for elem in selected_elements:
            matching = [c for c in merged.columns if c.startswith(elem)]
            cols_to_keep.extend(matching)
        if not cols_to_keep:
            return None
        seen = set()
        cols_to_keep = [c for c in cols_to_keep if not (c in seen or seen.add(c))]
        merged = merged[cols_to_keep]

        # Drop years with missing element values
        merged = merged.dropna()
        return merged

    def _build_env_matrix(self, merged_index):
        """
        Build a year-indexed DataFrame of selected environmental variables.
        NOT restricted to the data window: env values from years before the
        window start are needed for positive lags. Returns
        (env_df, env_col_labels) or (None, []) if nothing selected.
        """
        env_dfs = []
        env_labels = []

        if self.cb_rainfall.isEnabled() and self.cb_rainfall.isChecked():
            env_dfs.append(self.env_data["rainfall"])
            env_labels.append("Rainfall")

        if self.cb_temp.isEnabled() and self.cb_temp.isChecked():
            env_dfs.append(self.env_data["temperature"])
            env_labels.append("Temperature_C")

        if self.piezo_select.isVisible():
            selected_piezo = self.piezo_select.get_selected_items()
            if selected_piezo:
                piezo_dfs = []
                for station in selected_piezo:
                    df = self.env_data["piezo_raw"][station]
                    if isinstance(df, pd.DataFrame):
                        year_col = [c for c in df.columns
                                    if c.lower() in ("year", "année", "annee")][0]
                        df = df.set_index(year_col)
                        df.columns = [f"Piezo_{station}_{c}" for c in df.columns]
                        piezo_dfs.append(df)
                if piezo_dfs:
                    piezo_merged = pd.concat(piezo_dfs, axis=1)
                    env_dfs.append(piezo_merged)
                    env_labels.extend(piezo_merged.columns.tolist())

        if self.cb_ring.isEnabled() and self.cb_ring.isChecked():
            env_dfs.append(self.env_data["ring"])
            env_labels.append("RingWidth")

        if not env_dfs:
            return None, []

        env_df = pd.concat(env_dfs, axis=1)
        env_df = env_df.dropna()
        return env_df, env_labels

    @staticmethod
    def _shift_env_by_years(env_series, elem_index, lag):
        """
        Return the env series realigned on elem_index, where the value at
        year t is the env value of year (t - lag).

        Uses exact year arithmetic (dict lookup) instead of positional
        shift(), so missing years in the env series do not distort the lag.
        """
        env_map = dict(zip(env_series.index, env_series.values))
        shifted = [
            env_map.get(y - lag, np.nan)
            for y in elem_index
        ]
        return pd.Series(shifted, index=elem_index)

    def run_lagged_correlation(self):
        """
        Compute lagged Pearson or Spearman correlations between each
        selected element and each selected environmental variable, over
        the user-specified lag range (>= 0), with an optional data window.
        Displays a heatmap and a text summary.
        """
        #Validate selections
        selected = self.sample_select.get_selected_items()
        if not selected:
            QMessageBox.warning(self, "Warning", "Please select at least one sample.")
            return

        selected_elements = self.element_select.get_selected_items()
        if not selected_elements:
            QMessageBox.warning(self, "Warning", "Please select at least one element.")
            return

        lag_min = self.spin_lag_min.value()
        lag_max = self.spin_lag_max.value()
        if lag_min > lag_max:
            QMessageBox.warning(self, "Warning", "Min lag must be ≤ Max lag.")
            return

        #Check at least one env variable is selected
        env_any = (
            (self.cb_rainfall.isEnabled() and self.cb_rainfall.isChecked())
            or (self.cb_temp.isEnabled() and self.cb_temp.isChecked())
            or (self.cb_ring.isEnabled() and self.cb_ring.isChecked())
            or (self.piezo_select.isVisible()
                and self.piezo_select.get_selected_items())
        )
        if not env_any:
            QMessageBox.warning(
                self, "Warning",
                "Please select at least one environmental variable."
            )
            return

        #Get correlation function
        corr_func, method_name = self._get_corr_func()

        # Read window parameters if a window is active
        use_window = self.cb_window.isChecked()
        window_params = None
        n_years_selected = None   # years available BEFORE window filtering
        if use_window:
            window_params = {
                'distance1': self.dist1_input.text(),
                'distance2': self.dist2_input.text(),
                'year_start': self.year_start_input.text(),
                'year_end': self.year_end_input.text(),
            }
            # Count years available before the window, for diagnostics
            ys = window_params['year_start']
            ye = window_params['year_end']
            if ys and ye:
                n_years_selected = 0
                for item in selected:
                    if item.endswith("_XRF"):
                        df = self.sample_moy_XRF.get(item[:-4])
                    elif item.endswith("_LA-ICP-MS"):
                        df = self.sample_moy_LAICPMS.get(item[:-10])
                    else:
                        continue
                    if df is not None:
                        n_years_selected = max(n_years_selected, len(df))

        #Build element matrix (window applied per sample)
        elem_df = self._build_element_matrix(selected, selected_elements,
                                             window_params)
        n_elem_years = len(elem_df) if elem_df is not None else 0
        if elem_df is None or n_elem_years < 3:
            if use_window:
                ys = window_params['year_start']
                ye = window_params['year_end']
                d1 = window_params['distance1']
                d2 = window_params['distance2']
                if n_elem_years == 0:
                    if ys and ye:
                        msg = (f"Empty time window: no tree data "
                               f"between {ys} and {ye}.\n"
                               f"Check that these years exist in your "
                               f"dating files.")
                    elif d1 and d2:
                        msg = (f"Empty spatial window: no data between "
                               f"{d1} and {d2} mm.\n"
                               f"Check the actual distances of the "
                               f"selected samples.")
                    else:
                        msg = ("Incomplete window: fill in either both "
                               "years or both distances.")
                elif ys and ye and n_years_selected is not None \
                        and n_years_selected < 3:
                    msg = (f"Window too narrow: only "
                           f"{n_years_selected} year(s) available "
                           f"between {ys} and {ye} (3 minimum for a "
                           f"correlation).\n"
                           f"Widen the period or use "
                           f"'Complete Data'.")
                else:
                    msg = (f"Period too short or NaN: {n_elem_years} "
                           f"complete year(s) after the window.\n"
                           f"At least 3 complete years are needed "
                           f"(some years were removed because of "
                           f"missing values).")
            else:
                msg = (f"Not enough complete years for the elements "
                       f"({n_elem_years} found, 3 minimum).\n"
                       f"Years may have been removed because of missing "
                       f"values (NaN): check that the selected samples "
                       f"overlap in time.")
            QMessageBox.warning(self, "Warning", msg)
            return

        # CLR on compositional data
        elem_clr = clr_transform(elem_df)

        #Build env matrix (NOT window-restricted: lags need earlier years)
        env_df, env_labels = self._build_env_matrix(elem_clr.index)
        if env_df is None or len(env_df) < 3:
            QMessageBox.warning(
                self, "Warning",
                "Not enough environmental data for correlation "
                "(3 years minimum, common to the selected variables)."
            )
            return

        #Compute lagged correlations
        lags = list(range(lag_min, lag_max + 1))
        elem_cols = list(elem_clr.columns)
        env_cols = list(env_df.columns)

        # Results: dict[(element, env_var)] = {lag: (r, p, n)}
        results = {}
        for elem in elem_cols:
            for env in env_cols:
                results[(elem, env)] = {}
                for lag in lags:
                    # Positive lag: env value of year (t - lag) paired
                    #   with tree element of year t (exact year lookup,
                    #   robust to missing years in the env series).
                    env_shifted = self._shift_env_by_years(
                        env_df[env], elem_clr.index, lag
                    )
                    paired = pd.DataFrame({
                        'elem': elem_clr[elem],
                        'env': env_shifted
                    }).dropna()
                    n = len(paired)
                    if n < 3:
                        results[(elem, env)][lag] = (np.nan, np.nan, n)
                        continue
                    r, p = corr_func(paired['elem'].values, paired['env'].values)
                    results[(elem, env)][lag] = (r, p, n)

        #Build heatmap matrix (rows = element×env pairs, cols = lags)
        row_labels = [f"{e}  vs  {v}" for (e, v) in results.keys()]
        r_matrix = np.full((len(row_labels), len(lags)), np.nan)
        p_matrix = np.full((len(row_labels), len(lags)), np.nan)

        for i, (key, lag_dict) in enumerate(results.items()):
            for j, lag in enumerate(lags):
                r, p, n = lag_dict[lag]
                r_matrix[i, j] = r
                p_matrix[i, j] = p

        #Plot heatmap
        fig, ax = plt.subplots(figsize=(max(8, len(lags) * 0.8 + 2),
                                        max(6, len(row_labels) * 0.4 + 2)))
        vmax = max(abs(np.nanmin(r_matrix)), abs(np.nanmax(r_matrix)), 0.01)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        im = ax.imshow(r_matrix, aspect='auto', cmap='RdBu_r', norm=norm)

        ax.set_xticks(range(len(lags)))
        ax.set_xticklabels([str(l) for l in lags])
        ax.set_xlabel("Lag (years)", fontsize=12)

        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=9)

        # Annotate each cell with r value and significance marker
        for i in range(len(row_labels)):
            for j in range(len(lags)):
                r_val = r_matrix[i, j]
                p_val = p_matrix[i, j]
                if np.isnan(r_val):
                    txt = "—"
                else:
                    marker = ""
                    if not np.isnan(p_val):
                        if p_val < 0.001:
                            marker = "***"
                        elif p_val < 0.01:
                            marker = "**"
                        elif p_val < 0.05:
                            marker = "*"
                    txt = f"{r_val:.2f}{marker}"
                color = "white" if abs(r_val) > vmax * 0.6 else "black"
                ax.text(j, i, txt, ha='center', va='center',
                        fontsize=7, color=color)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(f"{method_name} r", fontsize=11)

        # Title includes the data window when one is active
        if window_params:
            ys = window_params['year_start']
            ye = window_params['year_end']
            d1 = window_params['distance1']
            d2 = window_params['distance2']
            if ys and ye:
                window_txt = f"window: years {ys}-{ye}"
            elif d1 and d2:
                window_txt = f"window: {d1}-{d2} mm"
            else:
                window_txt = "window: (incomplete)"
        else:
            window_txt = "window: none"

        ax.set_title(
            f"Lagged Correlation ({method_name}) — tree chemistry vs environment\n"
            f"{window_txt}   * p<0.05  ** p<0.01  *** p<0.001",
            fontsize=12
        )
        plt.tight_layout()
        plt.show()

        #Summary window
        summary_lines = []
        summary_lines.append("=" * 70)
        summary_lines.append(f"Lagged Correlation Summary ({method_name})")
        summary_lines.append("=" * 70)
        summary_lines.append(f"Method: {method_name}")
        summary_lines.append(f"Samples: {len(selected)}")
        summary_lines.append(f"Elements: {len(elem_cols)}")
        summary_lines.append(f"Env variables: {len(env_cols)}")
        summary_lines.append(f"Lag range: {lag_min} to {lag_max} ({len(lags)} lags)")

        # Data window info
        if window_params:
            ys = window_params['year_start']
            ye = window_params['year_end']
            d1 = window_params['distance1']
            d2 = window_params['distance2']
            if ys and ye:
                summary_lines.append(
                    f"Data window (temporal): years {ys} - {ye}"
                )
            elif d1 and d2:
                summary_lines.append(
                    f"Data window (spatial): {d1} - {d2} mm"
                )
            else:
                summary_lines.append("Data window: (incomplete)")
        else:
            summary_lines.append("Data window: none (complete data)")

        summary_lines.append(f"Tree years used: {len(elem_df)}")
        summary_lines.append("")

        # For each element×env pair, find the best lag
        summary_lines.append("Best lag per element × env pair (by |r|):")
        summary_lines.append("-" * 70)
        for (elem, env), lag_dict in results.items():
            best_lag = None
            best_r = 0
            best_p = 1
            best_n = 0
            for lag, (r, p, n) in lag_dict.items():
                if np.isnan(r):
                    continue
                if abs(r) > abs(best_r):
                    best_r = r
                    best_lag = lag
                    best_p = p
                    best_n = n
            if best_lag is not None:
                sig = ""
                if best_p < 0.001:
                    sig = "***"
                elif best_p < 0.01:
                    sig = "**"
                elif best_p < 0.05:
                    sig = "*"
                summary_lines.append(
                    f"  {elem:25s} vs {env:25s}  "
                    f"lag={best_lag:+d}  r={best_r:+.3f}  p={best_p:.4f}  "
                    f"n={best_n}  {sig}"
                )
            else:
                summary_lines.append(
                    f"  {elem:25s} vs {env:25s}  (no valid data)"
                )

        summary_lines.append("")
        summary_lines.append("Full correlation table (r values):")
        summary_lines.append("-" * 70)
        header = f"{'Element × Env':45s}  " + "  ".join(f"{l:+d}".rjust(6) for l in lags)
        summary_lines.append(header)
        for i, (key, lag_dict) in enumerate(results.items()):
            label = f"{key[0]} vs {key[1]}"
            vals = []
            for lag in lags:
                r, p, n = lag_dict[lag]
                vals.append(f"{r:+.3f}" if not np.isnan(r) else "  n/a ")
            summary_lines.append(f"  {label:43s}  " + "  ".join(v.rjust(6) for v in vals))

        summary_lines.append("=" * 70)

        summary_text = "\n".join(summary_lines)

        self._summary_window = QDialog()
        self._summary_window.setWindowTitle(f"Lagged Correlation Summary ({method_name})")
        self._summary_window.resize(700, 800)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        summary_textedit = QTextEdit()
        summary_textedit.setReadOnly(True)
        summary_textedit.setPlainText(summary_text)
        summary_textedit.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px;"
        )
        scroll.setWidget(summary_textedit)

        summary_layout = QVBoxLayout(self._summary_window)
        summary_layout.addWidget(scroll)
        self._summary_window.show()