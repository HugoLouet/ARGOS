# -*- coding: utf-8 -*-
"""
PCA analysis tool for dendrochemistry data.
Created on Mon Aug 31 10:20:11 2026
Author: louet

Description:

Loads XRF and/or LA-ICP-MS averaged concentration data, matches each
sample with its dating file, assigns years to distance rows, computes
mean concentrations per year, and runs a PCA with optional environmental
variables (rainfall, temperature, piezometry, ring width).

An optional data window (spatial: distance in mm, or temporal: year
range) can be applied before computing the yearly means, like in the
CorrelMatrix tool.

"""

import numpy as np
import pandas as pd
import glob
import os
import re
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pathlib import Path
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListView, QWidget, QMessageBox, QTextEdit, QCheckBox,
    QGroupBox, QLineEdit
)
from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtCore import Qt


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

_CHECKBOX_STYLE = '''
    QCheckBox {
        font-size: 14px;
        font-weight: bold;
        spacing: 8px;
    }
'''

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


class PCA_trait(QDialog):
    """
    Dialog for computing and visualising mean concentrations per year.

    Loads XRF and/or LA-ICP-MS averaged data, matches each sample with
    its dating file, assigns years to distance rows, computes mean
    concentrations per year, and provides interactive PCA analysis
    with optional environmental variables.

    A data window can be applied: either spatial (distance range in mm,
    applied to the raw distance-indexed data before yearly averaging)
    or temporal (year range, applied to the year index).
    """

    def load_datation(self, sample):
        """
        Load the dating Excel file matching the given sample name.

        Uses a cached folder listing (self._dating_files_cache) to
        avoid repeated glob scans.
        """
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
        if suffix:
            result_key = f"{base}_{suffix}"
        else:
            result_key = base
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

    @staticmethod
    def _assign_years(df, datation_df):
        """Assign a Year to each distance row of df using the dating table."""
        datation_df = datation_df.sort_values("Distance").reset_index(drop=True)

        distances_sorted = datation_df["Distance"].values
        years_sorted = datation_df["Year"].values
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

        self._MERGE_RE = re.compile(
            r'_(?:merge[d]?|fusion)_?(.*)$', re.IGNORECASE
        )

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
                datation_df = self.load_datation(spl)
                if datation_df.empty:
                    continue

                raw = average_XRF[spl]["Mean"]
                self.sample_raw_XRF[spl] = raw.copy()
                self.sample_moy_XRF[spl] = self._year_mean(
                    self._assign_years(raw, datation_df)
                )

        #Process LA-ICP-MS data
        if average_LAICPMS:
            average_LAICPMS = self.get_merged_samples(average_LAICPMS)
            for spl in average_LAICPMS:
                datation_df = self.load_datation(spl)
                if datation_df.empty:
                    continue

                raw = average_LAICPMS[spl]["Mean"]
                self.sample_raw_LAICPMS[spl] = raw.copy()
                self.sample_moy_LAICPMS[spl] = self._year_mean(
                    self._assign_years(raw, datation_df)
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

    def _build_ui(self):
        """Create widgets, apply styles, and assemble the dialog layout."""
        self.element_select = MultiSelectComboBox(self.element_names)
        self.element_select.setStyleSheet(_LIST_VIEW_STYLE)

        self.sample_select = MultiSelectComboBox(self.samples_list)
        self.sample_select.setStyleSheet(_LIST_VIEW_STYLE)

        #Main PCA button
        self.pca_button = QPushButton("PCA")
        self.pca_button.setStyleSheet(_BUTTON_STYLE)
        self.pca_button.setFixedSize(200, 80)

        self.close_button = QPushButton("Close")
        self.close_button.setStyleSheet(_BUTTON_CLOSE_STYLE)
        self.close_button.setFixedSize(200, 80)

        #"Select all" buttons (under each list, smaller)
        self.select_all_button = QPushButton("Select all samples")
        self.select_all_elements_button = QPushButton("Select all elements")
        self.select_all_button.setStyleSheet(_SELECT_ALL_STYLE)
        self.select_all_elements_button.setStyleSheet(_SELECT_ALL_STYLE)
        self.select_all_button.setFixedHeight(30)
        self.select_all_elements_button.setFixedHeight(30)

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
        self.cb_temperature = QCheckBox("Temperature")
        self.cb_ring = QCheckBox("Ring width")
        self.cb_rainfall.setEnabled("rainfall" in self.env_data)
        self.cb_temperature.setEnabled("temperature" in self.env_data)
        self.cb_ring.setEnabled("ring" in self.env_data)
        for cb in [self.cb_rainfall, self.cb_temperature, self.cb_ring]:
            cb.setStyleSheet(_CHECKBOX_STYLE)

        env_layout = QVBoxLayout()
        env_checks_layout = QHBoxLayout()
        env_checks_layout.addWidget(self.cb_rainfall)
        env_checks_layout.addWidget(self.cb_temperature)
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


        #  PCA button (centered, bottom)
        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.pca_button)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.close_button)
        bottom_layout.addStretch()
        layout.addLayout(bottom_layout)

        self.setLayout(layout)
        self.setWindowTitle("PCA")
        self.resize(700, 900)

        self.pca_button.clicked.connect(self.run_pca)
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

            datation = self.load_datation(sample_name)
            if not datation.empty:
                all_years.extend([
                    datation["Year"].min(),
                    datation["Year"].max()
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
            df.columns = ["Year", "temperature"]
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

    def sort_key(self, k):
        return tuple(int(x) for x in re.findall(r'\d+', k))

    def get_zone(self, name):
        nums = re.findall(r'\d+', name)
        return int(nums[0]) if nums else 0

    def get_part(self, name):
        nums = re.findall(r'\d+', name)
        return int(nums[1]) if len(nums) > 1 else 0

    def _get_windowed_sample(self, sample_name, kind, window_params):
        """
        Return the per-year mean data of a sample, with the data window
        applied if one is active.

        Priority (same as CorrelMatrix): year window if both year fields
        are filled, otherwise distance window.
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

        # --- Temporal window: filter directly on the year index ---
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

        # --- Spatial window: filter raw distances, then rebuild years ---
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
            datation_df = self.load_datation(sample_name)
            if datation_df.empty:
                return None
            return self._year_mean(self._assign_years(filtered, datation_df))

        return default

    def run_pca(self):
        """
        Run a PCA on selected samples, elements, and optional environmental
        variables (rainfall, temperature, piezo, ring width), averaged by
        year, with an optional spatial (distance) or temporal (year) data
        window. CLR is applied only to compositional data. Results are
        shown with scree plot, scores plot, and a colour-coded biplot.
        """
        selected = self.sample_select.get_selected_items()
        if not selected:
            QMessageBox.warning(self, "Warning", "Please select at least one sample.")
            return

        selected_elements = self.element_select.get_selected_items()
        if not selected_elements:
            QMessageBox.warning(self, "Warning", "Please select at least one element.")
            return

        # --- Read window parameters if a window is active ---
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

        #Separate selected samples by data type (window applied here)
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

        #Average across samples per year, per data type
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
            QMessageBox.warning(self, "Warning", "No data found for selected samples.")
            return

        merged = pd.concat(combined_parts, axis=1)

        #Filter to selected elements only
        cols_to_keep = []
        for elem in selected_elements:
            matching = [c for c in merged.columns if c.startswith(elem)]
            cols_to_keep.extend(matching)
        if not cols_to_keep:
            QMessageBox.warning(
                self, "Warning",
                f"No matching columns found for selected elements.\n"
                f"Available: {list(merged.columns)}"
            )
            return
        seen = set()
        cols_to_keep = [c for c in cols_to_keep if not (c in seen or seen.add(c))]
        merged = merged[cols_to_keep]

        #Drop years with missing values (elements only)
        n_before = len(merged)
        merged = merged.dropna()
        n_after = len(merged)
        if n_after < 3:
            if use_window:
                ys = window_params['year_start']
                ye = window_params['year_end']
                d1 = window_params['distance1']
                d2 = window_params['distance2']
                if n_after == 0:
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
                           f"between {ys} and {ye} (3 minimum for a PCA).\n"
                           f"Widen the period or use "
                           f"'Complete Data'.")
                else:
                    msg = (f"Period too short or NaN: {n_after} complete "
                           f"year(s) after the window ({n_before - n_after} "
                           f"year(s) removed because of missing values).\n"
                           f"At least 3 complete years are needed.")
            else:
                msg = (f"Not enough complete years for the PCA "
                       f"({n_after} found, 3 minimum).\n"
                       f"{n_before - n_after} year(s) removed because of "
                       f"missing values (NaN).")
            QMessageBox.warning(self, "Warning", msg)
            return
        if n_before - n_after > 0:
            print(f"PCA: {n_before - n_after} year(s) dropped due to missing values (elements).")

        # Add environmental variables if checked
        env_cols_added = []
        piezo_cols = []

        if self.cb_rainfall.isEnabled() and self.cb_rainfall.isChecked():
            rainfall = self.env_data["rainfall"]
            merged = merged.join(rainfall, how="inner")
            env_cols_added.append("Rainfall")

        if self.cb_temperature.isEnabled() and self.cb_temperature.isChecked():
            temperature = self.env_data["temperature"]
            merged = merged.join(temperature, how="inner")
            env_cols_added.append("temperature_C")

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
                    merged = merged.join(piezo_merged, how="inner")
                    piezo_cols = piezo_merged.columns.tolist()
                    env_cols_added.extend(piezo_cols)

        if self.cb_ring.isEnabled() and self.cb_ring.isChecked():
            ring = self.env_data["ring"]
            merged = merged.join(ring, how="inner")
            env_cols_added.append("RingWidth")

        n_before_env = len(merged)
        merged = merged.dropna()
        n_after_env = len(merged)
        if n_before_env - n_after_env > 0:
            print(f"PCA: {n_before_env - n_after_env} year(s) dropped after env merge.")
        if n_after_env < 3:
            env_names = ", ".join(env_cols_added) if env_cols_added else "none"
            msg = (f"Not enough overlap after adding the environmental "
                   f"variables: {n_after_env} common year(s) "
                   f"({n_before_env} before).\n"
                   f"Variables added: {env_names}.\n"
                   f"Only the years present BOTH in the trees and in the "
                   f"environmental variables are kept: untick one of them "
                   f"or widen the window.")
            QMessageBox.warning(self, "Warning", msg)
            return

        #Identify compositional vs non-compositional columns
        non_comp_cols = set()
        if "Rainfall" in merged.columns:
            non_comp_cols.add("Rainfall")
        if "temperature_C" in merged.columns:
            non_comp_cols.add("temperature_C")
        if "RingWidth" in merged.columns:
            non_comp_cols.add("RingWidth")

        comp_cols = [c for c in merged.columns if c not in non_comp_cols]
        non_comp_list = [c for c in merged.columns if c in non_comp_cols]

        #CLR on compositional columns only
        merged_transformed = merged.copy()
        if comp_cols:
            merged_transformed[comp_cols] = clr_transform(merged[comp_cols])

        #Standardise everything
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(merged_transformed.values)

        #Run PCA
        pca = PCA()
        scores = pca.fit_transform(X_scaled)
        loadings = pca.components_.T

        var_explained = pca.explained_variance_ratio_
        cumvar = np.cumsum(var_explained)

        #Plot: 3 panels
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # Panel 1: Scree plot
        n_pc = len(var_explained)
        axes[0].bar(
            range(1, n_pc + 1), var_explained * 100,
            color='steelblue', edgecolor='black', alpha=0.8
        )
        ax0_twin = axes[0].twinx()
        ax0_twin.plot(
            range(1, n_pc + 1), cumvar * 100,
            'ro-', linewidth=2, markersize=6
        )
        ax0_twin.set_ylabel("Cumulative variance (%)", color='red')
        ax0_twin.tick_params(axis='y', labelcolor='red')
        ax0_twin.set_ylim(0, 105)
        axes[0].set_xlabel("Principal Component")
        axes[0].set_ylabel("Explained variance (%)")
        axes[0].set_title("Scree Plot")
        axes[0].set_xticks(range(1, min(n_pc + 1, 21)))

        # Panel 2: Scores plot
        years = merged.index.values
        scatter = axes[1].scatter(
            scores[:, 0], scores[:, 1],
            c=years, cmap='viridis', s=60, edgecolors='black', linewidth=0.5
        )
        axes[1].set_xlabel(f"PC1 ({var_explained[0]:.1%})")
        axes[1].set_ylabel(f"PC2 ({var_explained[1]:.1%})")
        axes[1].set_title("Scores Plot (by year)")
        axes[1].axhline(0, color='grey', linestyle='--', linewidth=0.5)
        axes[1].axvline(0, color='grey', linestyle='--', linewidth=0.5)
        cbar = plt.colorbar(scatter, ax=axes[1])
        cbar.set_label("Year")

        # Panel 3: Biplot
        axes[2].scatter(
            scores[:, 0], scores[:, 1],
            c=years, cmap='viridis', s=60, alpha=0.5, edgecolors='none'
        )
        scale_factor = np.max(np.abs(scores[:, :2])) / np.max(np.abs(loadings[:, :2]))
        for i, col in enumerate(merged.columns):
            x_load = loadings[i, 0] * scale_factor
            y_load = loadings[i, 1] * scale_factor
            if col in non_comp_cols:
                arrow_color = 'blue'
            elif col.startswith("Piezo_"):
                arrow_color = 'green'
            else:
                arrow_color = 'red'
            axes[2].annotate(
                col, (x_load, y_load),
                fontsize=7, ha='center', va='center',
                color=arrow_color,
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7)
            )
            axes[2].arrow(
                0, 0, x_load, y_load,
                color=arrow_color, alpha=0.6, head_width=0.02,
                length_includes_head=True
            )

        legend_elements = [
            Line2D([0], [0], color='red', lw=2, label='Tree elements (CLR)'),
            Line2D([0], [0], color='green', lw=2, label='Piezo chemistry (CLR)'),
            Line2D([0], [0], color='blue', lw=2, label='Environmental (raw)'),
        ]
        axes[2].legend(handles=legend_elements, loc='upper left', fontsize=8)

        axes[2].set_xlabel(f"PC1 ({var_explained[0]:.1%})")
        axes[2].set_ylabel(f"PC2 ({var_explained[1]:.1%})")
        axes[2].set_title("Biplot (scores + loadings)")
        axes[2].axhline(0, color='grey', linestyle='--', linewidth=0.5)
        axes[2].axvline(0, color='grey', linestyle='--', linewidth=0.5)

        plt.tight_layout()
        plt.show()

        #Summary window
        n_tree = len([c for c in comp_cols if not c.startswith("Piezo_")])
        n_piezo = len(piezo_cols)
        n_env = len(non_comp_list)

        summary_lines = []
        summary_lines.append("=" * 60)
        summary_lines.append("PCA Summary")
        summary_lines.append("=" * 60)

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
            summary_lines.append("Data window: none (complete data)")

        summary_lines.append(
            f"Years: {n_after_env} | Tree elements: {n_tree} | "
            f"Piezo: {n_piezo} | Env: {n_env}"
        )
        summary_lines.append(f"Samples: {len(selected)}")
        summary_lines.append(
            f"Tree elements (CLR): "
            f"{[c for c in comp_cols if not c.startswith('Piezo_')]}"
        )
        summary_lines.append(f"Piezo chemistry (CLR): {piezo_cols}")
        summary_lines.append(f"Environmental (raw): {non_comp_list}")
        summary_lines.append("")
        summary_lines.append("Explained variance:")
        for i, (v, cv) in enumerate(zip(var_explained, cumvar)):
            summary_lines.append(f"  PC{i+1}: {v:.1%} (cumulative: {cv:.1%})")

        summary_lines.append("")
        summary_lines.append("Top loadings on PC1:")
        pc1_loadings = pd.Series(loadings[:, 0], index=merged.columns)
        for elem, val in pc1_loadings.abs().sort_values(ascending=False).head(10).items():
            sign = "+" if pc1_loadings[elem] >= 0 else "-"
            summary_lines.append(f"  {sign} {elem:25s} {val:.4f}")

        summary_lines.append("")
        summary_lines.append("Top loadings on PC2:")
        pc2_loadings = pd.Series(loadings[:, 1], index=merged.columns)
        for elem, val in pc2_loadings.abs().sort_values(ascending=False).head(10).items():
            sign = "+" if pc2_loadings[elem] >= 0 else "-"
            summary_lines.append(f"  {sign} {elem:25s} {val:.4f}")

        summary_lines.append("")
        summary_lines.append("Top loadings on PC3:")
        if len(var_explained) > 2:
            pc3_loadings = pd.Series(loadings[:, 2], index=merged.columns)
            for elem, val in pc3_loadings.abs().sort_values(ascending=False).head(10).items():
                sign = "+" if pc3_loadings[elem] >= 0 else "-"
                summary_lines.append(f"  {sign} {elem:25s} {val:.4f}")
        summary_lines.append("=" * 60)

        summary_text = "\n".join(summary_lines)

        self._summary_window = QDialog()
        self._summary_window.setWindowTitle("PCA Summary")
        self._summary_window.resize(500, 700)
        summary_layout = QVBoxLayout(self._summary_window)
        summary_textedit = QTextEdit()
        summary_textedit.setReadOnly(True)
        summary_textedit.setPlainText(summary_text)
        summary_textedit.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        summary_layout.addWidget(summary_textedit)
        self._summary_window.show()