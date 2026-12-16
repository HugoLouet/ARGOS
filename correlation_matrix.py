# -*- coding: utf-8 -*-
"""
Created on Tue Oct 24 10:41:34 2023
Author: louet

Correlation Analysis Tool for dendrochemistry data (multi-sample).

Loads XRF and/or LA-ICP-MS averaged concentration data, selects samples
and elements via interactive multi-select dialogs, and computes
Spearman/Pearson correlation matrices per sample (one window each),
with optional global pooled matrix and Mantel test.

Data transformation (option):
  - Default: concentrations / intensities as measured (min-max scaled
    per sample, which does not change the correlations but puts all
    samples on the same scale for the pooled matrix).
  - CLR (centred log-ratio): relative (compositional) correlations, as
    in the lagged correlation tool.
A "Help" button explains every option.

Optional features:
  - Individual matrices (one correlation matrix per sample) — optional,
    can be disabled to run only Mantel / pooled / inter-sample
  - Global pooled matrix (all samples concatenated)
  - Mantel test (pairwise comparison of correlation matrices)
  - Inter-sample correlation per element: behaviour of each element
    across the selected samples. If at least two samples are dated,
    profiles are aligned on a common YEAR grid (each sample using its
    own dating file); otherwise on a common distance grid.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
import glob
import itertools

from PyQt5.QtWidgets import (
    QWidget, QPushButton, QHBoxLayout, QLabel,
    QDialog, QVBoxLayout, QLineEdit,
    QListView, QMessageBox, QCheckBox,
    QGroupBox, QTextBrowser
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


_HELP_BUTTON_STYLE = '''
    QPushButton {
        background-color: #4a90d9;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        padding: 8px;
        font-size: 14px;
    }
    QPushButton:hover {
        background-color: #357abd;
    }
'''

_HELP_HTML = """
<h2>Correlation analysis &mdash; options</h2>

<p>Each correlation matrix is computed on the measurement points of one
sample (one line per point along the profile), for the selected
elements. Values are in the units of the input data (ppm for quantified
LA-ICP-MS data, cps for raw intensities).</p>

<h3>Correlation method</h3>
<table cellpadding="3">
<tr><td><b>Spearman</b><br>(default)</td><td>Rank correlation: measures
  whether two elements increase and decrease <i>together</i>, whatever
  the shape of the relation (monotonic). Robust to peaks and skewed
  distributions, which are frequent along dendrochemical profiles.
  Recommended in most cases.</td></tr>
<tr><td><b>Pearson</b></td><td>Linear correlation: measures how well the
  two elements follow a straight line. Sensitive to isolated peaks: a few
  extreme points can create or hide a correlation. Use it when the
  relation is expected to be linear and the data have no strong
  peaks.</td></tr>
</table>
<p>Both range from &minus;1 (one element rises when the other falls) to
+1 (they rise and fall together); 0 means no relation.</p>

<h3>Data transformation</h3>
<table cellpadding="3">
<tr><td><b>Default</b><br>(CLR unchecked)</td><td>Correlations between the
  concentrations (or intensities) <b>as measured</b>. Question answered:
  <i>do the amounts of these two elements vary together?</i><br>
  Each sample is min-max scaled (0&ndash;1); this does not change the
  correlation of a sample, it only puts the samples on the same scale
  before they are concatenated in the global pooled matrix.<br>
  Appropriate for quantified trace elements in wood: the measured
  elements are a tiny part of the wood, so the constant-sum constraint
  (closure) has little effect.</td></tr>
<tr><td><b>CLR</b><br>(centred log-ratio)</td><td>For each point, every
  value is log-transformed and the mean of the logs over the selected
  elements is subtracted: CLR(x) = ln(x / g), where g is the geometric
  mean of the point. Question answered: <i>does an element vary together
  with another one relative to the rest of the selected
  elements?</i><br>
  Removes the closure effect and any factor that multiplies all elements
  at once (wood density, ablation yield, signal drift). Useful for raw
  intensities (cps), for elements that make up a large share of the
  composition, and before comparing correlation structures (Mantel
  test). The same transformation is used in the lagged correlation
  tool.</td></tr>
</table>
<p><b>CLR cautions.</b> The result depends on the selected elements: adding
or removing one element changes every CLR value, so keep the same
selection when comparing samples and report it. Zeros are replaced by a
tiny value (10<sup>&minus;6</sup>) before the log: many values below the
detection limit can weigh on the result. With a single element the CLR
has no meaning and is not applied. For the pooled matrix, the CLR data of
each sample are centred on their own mean before concatenation, so that
differences in level between samples do not create correlations.</p>

<h3>Data window</h3>
<p><b>Complete Data</b> uses the whole profile. <b>Select Data Window</b>
restricts each sample to a year range (if both years are filled and a
dating file exists) or else to a distance range in mm.</p>

<h3>Outputs</h3>
<table cellpadding="3">
<tr><td><b>Individual matrices</b></td><td>One element &times; element
  matrix per sample, each in its own window.</td></tr>
<tr><td><b>Global pooled matrix</b></td><td>All selected samples
  concatenated, then one matrix. Shows the relations shared by the
  samples; it can hide relations that differ from one sample to
  another.</td></tr>
<tr><td><b>Mantel test</b></td><td>Compares the correlation matrices of
  each pair of samples: Mantel r close to 1 means the two samples share
  the same correlation structure. The p-value comes from 999 random
  permutations of the elements; green = significant.</td></tr>
<tr><td><b>Inter-sample correlation</b></td><td>For each element, compares
  its profile between samples (sample &times; sample matrix). Profiles are
  aligned on a common year grid when at least two samples are dated,
  otherwise on a common distance grid. Uses the values as measured, whatever
  the transformation option.</td></tr>
</table>

<h3>Cautions</h3>
<p><b>Common trends.</b> Two elements that follow the same long-term trend
(tree age, sapwood/heartwood boundary, radial migration) are strongly
correlated even if their year-to-year variations are unrelated. Look at
the profiles before interpreting a strong correlation, or restrict the
data window to a homogeneous zone.</p>
<p><b>Correlation is not causation.</b> A strong correlation shows that two
elements vary together, not that one controls the other.</p>
"""


def clr_transform(df):
    """
    Centred log-ratio (CLR) transformation of compositional data.

    Each row is log-transformed and centred on its own mean, so that
    correlations are no longer biased by the constant-sum constraint.
    A small offset (1e-6) avoids log(0) for values below detection.
    Same implementation as in Lagged_Correlation.
    """
    data = df.values.astype(float) + 1e-6
    log_data = np.log(data)
    clr = log_data - log_data.mean(axis=1, keepdims=True)
    return pd.DataFrame(clr, index=df.index, columns=df.columns)


class MultiSelectComboBox(QWidget):
    """Widget allowing multiple item selection via checkboxes."""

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


class CorrelMatrix(QDialog):
    """
    Dialog for computing and displaying correlation matrices.

    Loads XRF and/or LA-ICP-MS averaged data from NPY files, lets the
    user select samples and elements via multi-select combo boxes,
    optionally filters by distance or year, and computes one
    correlation matrix per selected sample (one window each).

    Optional features:
      - Individual matrices (one per sample) — can be disabled to run
        only Mantel / pooled / inter-sample without opening all windows
      - Global pooled matrix (all samples concatenated)
      - Mantel test (pairwise comparison of correlation matrices)
      - Inter-sample correlation per element (each selected element's
        profile correlated across the selected samples). Aligns on a
        common YEAR grid when at least two samples are dated, else on a
        common distance grid.
    """

    def __init__(self, parameter_list):
        super().__init__()
        self.list_parametre = parameter_list

        self.sample_moy_XRF = {}
        self.sample_moy_LAICPMS = {}

        self._MERGE_RE = re.compile(
            r'_(?:merge[d]?|fusion)_?(.*)$', re.IGNORECASE
        )

        # Load raw data from NPY files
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

        # Process XRF data
        if average_XRF:
            average_XRF = self.get_merged_samples(average_XRF)
            for spl in average_XRF:
                df = average_XRF[spl]["Mean"]
                self.sample_moy_XRF[spl] = df

        # Process LA-ICP-MS data
        if average_LAICPMS:
            average_LAICPMS = self.get_merged_samples(average_LAICPMS)
            for spl in average_LAICPMS:
                df = average_LAICPMS[spl]["Mean"]
                self.sample_moy_LAICPMS[spl] = df

        # Sort dictionaries by sample name
        self.sample_moy_XRF = {
            k: self.sample_moy_XRF[k]
            for k in sorted(self.sample_moy_XRF, key=self.sort_key)
        }
        self.sample_moy_LAICPMS = {
            k: self.sample_moy_LAICPMS[k]
            for k in sorted(self.sample_moy_LAICPMS, key=self.sort_key)
        }

        # Collect element names and sample lists
        self.element_names = []
        self.samples_list = []

        if self.sample_moy_XRF:
            self.first_sample_XRF = next(iter(self.sample_moy_XRF.values()))
            self.element_names_XRF = list(self.first_sample_XRF.columns)
            self.element_names_XRF.remove("distance(mm)")
            for key in self.sample_moy_XRF.keys():
                self.samples_list.append(key + "_XRF")
            for elt in self.element_names_XRF:
                self.element_names.append(elt + "_XRF")

        if self.sample_moy_LAICPMS:
            self.first_sample_laser = next(
                iter(self.sample_moy_LAICPMS.values())
            )
            self.element_names_laser = list(self.first_sample_laser.columns)
            self.element_names_laser.remove("distance(mm)")
            for key in self.sample_moy_LAICPMS.keys():
                self.samples_list.append(key + "_LA-ICP-MS")
            for elt in self.element_names_laser:
                self.element_names.append(elt + "_LA-ICP-MS")

        # Build UI
        self._build_ui()


    def get_base_and_suffix(self, name):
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


    def load_dating(self, sample):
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
            if_dates = 1 if not df.empty else 0
        except (FileNotFoundError, OSError):
            df = pd.DataFrame()
            if_dates = 0

        return df, if_dates


    def _build_ui(self):
        self.element_select = MultiSelectComboBox(self.element_names)
        self.element_select.setStyleSheet(_LIST_VIEW_STYLE)

        self.sample_select = MultiSelectComboBox(self.samples_list)
        self.sample_select.setStyleSheet(_LIST_VIEW_STYLE)

        # Main correlation button
        self.correl_button = QPushButton("Correlation")
        self.correl_button.setStyleSheet(_BUTTON_STYLE)
        self.correl_button.setFixedSize(200, 80)

        self.close_button = QPushButton("Close")
        self.close_button.setStyleSheet(_BUTTON_CLOSE_STYLE)
        self.close_button.setFixedSize(200, 80)

        # Help button (non-blocking help window)
        self.help_button = QPushButton("Help")
        self.help_button.setStyleSheet(_HELP_BUTTON_STYLE)
        self.help_button.setFixedSize(100, 80)
        self._help_window = None

        # "Select all" buttons (under each list, smaller)
        self.select_all_button = QPushButton("Select all samples")
        self.select_all_elements_button = QPushButton("Select all elements")
        self.select_all_button.setStyleSheet(_SELECT_ALL_STYLE)
        self.select_all_elements_button.setStyleSheet(_SELECT_ALL_STYLE)
        self.select_all_button.setFixedHeight(30)
        self.select_all_elements_button.setFixedHeight(30)

        layout = QVBoxLayout()


        #  Group 1: Sample + Element Selection
        group_selection = QGroupBox("Selection")
        group_selection.setStyleSheet(_GROUP_BOX_STYLE)

        horizontal_layout = QHBoxLayout()

        sample_layout = QVBoxLayout()
        sample_label = QLabel("Sample(s):")
        sample_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        sample_layout.addWidget(sample_label)
        sample_layout.addWidget(self.sample_select)
        sample_layout.addWidget(self.select_all_button)
        horizontal_layout.addLayout(sample_layout)

        element_layout = QVBoxLayout()
        element_label = QLabel("Element(s):")
        element_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        element_layout.addWidget(element_label)
        element_layout.addWidget(self.element_select)
        element_layout.addWidget(self.select_all_elements_button)
        horizontal_layout.addLayout(element_layout)

        group_selection.setLayout(horizontal_layout)
        layout.addWidget(group_selection)


        #  Group 2: Correlation Method
        group_method = QGroupBox("Correlation Method")
        group_method.setStyleSheet(_GROUP_BOX_STYLE)

        self.cb_spearman = QPushButton("Spearman")
        self.cb_pearson = QPushButton("Pearson")
        self.cb_spearman.setCheckable(True)
        self.cb_pearson.setCheckable(True)
        self.cb_spearman.setChecked(True)
        self.cb_spearman.setStyleSheet(_SMALL_BUTTON_STYLE)
        self.cb_pearson.setStyleSheet(_SMALL_BUTTON_STYLE)
        self.cb_spearman.setFixedSize(200, 40)
        self.cb_pearson.setFixedSize(200, 40)
        self.cb_spearman.clicked.connect(
            lambda: self._toggle_method(self.cb_spearman, self.cb_pearson)
        )
        self.cb_pearson.clicked.connect(
            lambda: self._toggle_method(self.cb_pearson, self.cb_spearman)
        )

        method_layout = QHBoxLayout()
        method_layout.addStretch()
        method_layout.addWidget(self.cb_spearman)
        method_layout.addStretch()
        method_layout.addWidget(self.cb_pearson)
        method_layout.addStretch()
        group_method.setLayout(method_layout)
        layout.addWidget(group_method)


        #  Group 2b: Data transformation
        group_transform = QGroupBox("Data Transformation")
        group_transform.setStyleSheet(_GROUP_BOX_STYLE)

        self.cb_clr = QCheckBox(
            "CLR transformation (centred log-ratio: relative correlations)"
        )
        self.cb_clr.setStyleSheet(_CHECKBOX_STYLE)
        self.cb_clr.setChecked(False)
        self.cb_clr.setToolTip(
            "Unchecked: correlations between the values as measured.\n"
            "Checked: correlations between log-ratios (each element relative "
            "to the selected elements).\nSee 'Help' for details."
        )

        transform_layout = QVBoxLayout()
        transform_layout.addWidget(self.cb_clr)
        group_transform.setLayout(transform_layout)
        layout.addWidget(group_transform)


        #  Group 3: Data Window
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


        #  Group 4: Options
        group_options = QGroupBox("Options")
        group_options.setStyleSheet(_GROUP_BOX_STYLE)

        self.cb_individual = QCheckBox(
            "Individual matrices (one correlation matrix per sample)"
        )
        self.cb_individual.setStyleSheet(_CHECKBOX_STYLE)
        self.cb_individual.setChecked(True)

        self.cb_global_pooled = QCheckBox(
            "Global pooled matrix (concatenate all selected samples)"
        )
        self.cb_global_pooled.setStyleSheet(_CHECKBOX_STYLE)

        self.cb_mantel = QCheckBox(
            "Mantel test (pairwise comparison of correlation matrices)"
        )
        self.cb_mantel.setStyleSheet(_CHECKBOX_STYLE)

        self.cb_intersample = QCheckBox(
            "Inter-sample correlation per element "
            
        )
        self.cb_intersample.setStyleSheet(_CHECKBOX_STYLE)

        options_layout = QVBoxLayout()
        options_layout.addWidget(self.cb_individual)
        options_layout.addWidget(self.cb_global_pooled)
        options_layout.addWidget(self.cb_mantel)
        options_layout.addWidget(self.cb_intersample)
        group_options.setLayout(options_layout)
        layout.addWidget(group_options)


        #  Correlation button (centered, bottom)
        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.correl_button)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.help_button)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.close_button)
        bottom_layout.addStretch()
        layout.addLayout(bottom_layout)

        self.setLayout(layout)
        self.setWindowTitle("Correlation Analysis")
        self.resize(700, 800)

        self.correl_button.clicked.connect(self.run_correlation)
        self.select_all_button.clicked.connect(self.sample_select.toggle_all)
        self.select_all_elements_button.clicked.connect(
            self.element_select.toggle_all
        )
        self.close_button.clicked.connect(self.closed)
        self.help_button.clicked.connect(self.show_help)

    def closed(self):
        self.close()

    def show_help(self):
        """
        Show a scrollable, non-blocking help window (same behaviour as
        in Year_window_statistics): created once, brought back to the
        front on later clicks, closed with the main dialog.
        """
        if self._help_window is None:
            window = QWidget(self, Qt.Window)
            window.setWindowTitle("Help — Correlation options")
            window.resize(650, 650)

            browser = QTextBrowser()
            browser.setHtml(_HELP_HTML)

            close_button = QPushButton("Close")
            close_button.setStyleSheet(_BUTTON_CLOSE_STYLE)
            close_button.clicked.connect(window.close)

            help_layout = QVBoxLayout(window)
            help_layout.addWidget(browser)
            help_layout.addWidget(close_button)
            self._help_window = window

        self._help_window.show()
        self._help_window.raise_()
        self._help_window.activateWindow()

    def hideEvent(self, event):
        """Close the help window when the main dialog is closed/hidden."""
        if self._help_window is not None:
            self._help_window.close()
        super().hideEvent(event)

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
        """Update placeholder text with min/max distances and dates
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
                df = self.sample_moy_XRF.get(sample_name)
            elif item.endswith("_LA-ICP-MS"):
                sample_name = item[:-10]
                df = self.sample_moy_LAICPMS.get(sample_name)
            else:
                continue

            if df is None or "distance(mm)" not in df.columns:
                continue

            all_dists.extend([
                df["distance(mm)"].min(),
                df["distance(mm)"].max()
            ])

            dating, if_dates = self.load_dating(sample_name)
            if if_dates == 1 and not dating.empty:
                year_col = dating.iloc[:, 0]
                all_years.extend([year_col.min(), year_col.max()])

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


    #  Main computation
    def run_correlation(self):
        selected = self.sample_select.get_selected_items()
        if not selected:
            QMessageBox.warning(self, "Warning",
                                "Please select at least one sample.")
            return

        selected_elements = self.element_select.get_selected_items()
        if not selected_elements:
            QMessageBox.warning(self, "Warning",
                                "Please select at least one element.")
            return

        # Guard: at least one output option must be checked
        if (not self.cb_individual.isChecked()
                and not self.cb_global_pooled.isChecked()
                and not self.cb_mantel.isChecked()
                and not self.cb_intersample.isChecked()):
            QMessageBox.warning(
                self, "Warning",
                "No output option selected: nothing will be displayed.\n"
                "Check at least one option (individual matrices, "
                "global pooled matrix, Mantel test, "
                "inter-sample correlation)."
            )
            return

        method = 'spearman' if self.cb_spearman.isChecked() else 'pearson'
        use_clr = self.cb_clr.isChecked()
        transform_label = "CLR-transformed data" if use_clr \
            else "values as measured"

        use_window = self.cb_window.isChecked()
        window_params = None
        if use_window:
            window_params = {
                'distance1': self.dist1_input.text(),
                'distance2': self.dist2_input.text(),
                'year_start': self.year_start_input.text(),
                'year_end': self.year_end_input.text(),
            }

        do_individual = self.cb_individual.isChecked()
        do_global = self.cb_global_pooled.isChecked()
        do_mantel = self.cb_mantel.isChecked()
        do_intersample = self.cb_intersample.isChecked()

        # Prepare normalized data per sample
        processed_data = {}
        correlation_matrices = {}
        windowed_full = {}        # windowed data WITH distance column,
                                  # for inter-sample correlation
        sample_datings = {}      # dating file per sample
                                  # (None if absent), for year alignment

        for item in selected:
            if item.endswith("_XRF"):
                sample_name = item[:-4]
                df = self.sample_moy_XRF.get(sample_name)
            elif item.endswith("_LA-ICP-MS"):
                sample_name = item[:-10]
                df = self.sample_moy_LAICPMS.get(sample_name)
            else:
                continue

            if df is None:
                continue

            sample_cor = df.copy()

            # Load dating once, reused by window and inter-sample
            dating, if_dates = (None, 0)
            if do_intersample:
                dating, if_dates = self.load_dating(sample_name)
                sample_datings[item] = (
                    dating if if_dates == 1 and not dating.empty else None
                )

            # Apply window if requested
            if use_window:
                if not do_intersample:
                    dating, if_dates = self.load_dating(sample_name)

                if (if_dates == 1 and window_params['year_start']
                        and window_params['year_end']):
                    date_start = float(window_params['year_start'])
                    date_end = float(window_params['year_end'])
                    result = dating.loc[
                        dating.iloc[:, 0].isin([date_start, date_end]),
                        dating.columns[1]
                    ].tolist()
                    if len(result) >= 2:
                        Data = sample_cor[
                            (sample_cor["distance(mm)"] >= min(result)) &
                            (sample_cor["distance(mm)"] <= max(result))
                        ].copy()
                    else:
                        print(f"[{sample_name}] Could not find dating years "
                              f"{date_start}/{date_end}, using full data.")
                        Data = sample_cor.copy()
                elif (window_params['distance1']
                      and window_params['distance2']):
                    d1 = float(window_params['distance1'])
                    d2 = float(window_params['distance2'])
                    Data = sample_cor[
                        (sample_cor["distance(mm)"] >= d1) &
                        (sample_cor["distance(mm)"] <= d2)
                    ].copy()
                else:
                    print(f"[{sample_name}] No usable window parameters "
                          f"(no dating years, no distances), "
                          f"using full data.")
                    Data = sample_cor.copy()
            else:
                Data = sample_cor.copy()

            if len(Data) < 3:
                print(f"[{sample_name}] Not enough data points ({len(Data)}), "
                      f"skipping.")
                continue

            # Keep windowed data (with distance) for inter-sample
            windowed_full[item] = Data.copy()

            # Filter to selected elements
            cols_to_keep = []
            for elem in selected_elements:
                if elem.endswith("_XRF"):
                    raw_elem = elem[:-4]
                elif elem.endswith("_LA-ICP-MS"):
                    raw_elem = elem[:-10]
                else:
                    raw_elem = elem
                if raw_elem in Data.columns:
                    cols_to_keep.append(raw_elem)

            if not cols_to_keep:
                print(f"[{sample_name}] No matching element columns, "
                      f"skipping.")
                continue

            Data = Data[cols_to_keep].copy()

            if use_clr and Data.shape[1] >= 2:
                # CLR transformation (relative correlations)
                # Same transformation as in Lagged_Correlation. With a
                # single element the CLR is constant (always 0): not applied.
                Data = clr_transform(Data)
            else:
                # Min-Max scaling (values as measured)
                # Does not change the correlations of a sample; puts all
                # samples on the same scale for the pooled matrix.
                mins = Data.min()
                maxs = Data.max()
                ranges = (maxs - mins).replace(0, 1)
                Data = (Data - mins) / ranges

            processed_data[item] = Data
            correlation_matrices[item] = Data.corr(method=method)

        if not correlation_matrices:
            QMessageBox.warning(
                None, "Warning",
                "No valid correlation matrices could be computed."
            )
            return

        # Plot individual matrices (one window each, optional)
        if do_individual:
            for key, corr in correlation_matrices.items():
                self._plot_single_matrix(corr, key, method, transform_label)
        else:
            print("\nIndividual matrices computed (needed for Mantel) "
                  "but not displayed.")
            print("Use option 'Individual matrices' to display them.\n")

        # Global pooled matrix
        if do_global and len(processed_data) > 1:
            parts = list(processed_data.values())
            if use_clr:
                # Centre each sample on its own mean so that differences
                # in level between samples do not create correlations
                parts = [d - d.mean() for d in parts]
            pooled = pd.concat(parts, axis=0, ignore_index=True)
            global_corr = pooled.corr(method=method)
            self._plot_single_matrix(
                global_corr,
                "GLOBAL POOLED (all selected samples)",
                method, transform_label
            )

        # Mantel test
        if do_mantel and len(correlation_matrices) >= 2:
            self._run_mantel_tests(correlation_matrices, method)

        # Inter-sample correlation, element by element
        if do_intersample and len(windowed_full) > 1:
            self._run_intersample_correlation(
                windowed_full, selected_elements, method, sample_datings
            )
        elif do_intersample:
            print("\nInter-sample correlation: fewer than 2 valid "
                  "samples, nothing to compute.")


    @staticmethod
    def _strip_element_suffix(elem):
        """Remove the _XRF / _LA-ICP-MS technique suffix from an
        element name."""
        if elem.endswith("_XRF"):
            return elem[:-4]
        if elem.endswith("_LA-ICP-MS"):
            return elem[:-10]
        return elem


    @staticmethod
    def _run_intersample_correlation(sample_data, selected_elements,
                                     method, datings=None):
        """
        Correlation between selected samples, element by element.

        If at least two samples have a dating file, each profile is
        converted to a year axis (distance -> year via the dating
        file), restricted to the dated distance range, interpolated
        onto a common YEAR grid and correlated -> samples x samples
        matrix, one window per element. Undated samples are excluded
        from this alignment.

        Otherwise, falls back to alignment on a common distance (mm)
        grid (intersection of sample distance ranges).
        """
        if datings is None:
            datings = {}

        for elem in selected_elements:
            raw = CorrelMatrix._strip_element_suffix(elem)

            profiles = {}
            for item, df in sample_data.items():
                # Element suffix must match the sample's technique
                if item.endswith("_XRF") and not elem.endswith("_XRF"):
                    continue
                if item.endswith("_LA-ICP-MS") \
                        and not elem.endswith("_LA-ICP-MS"):
                    continue
                if raw not in df.columns or "distance(mm)" not in df.columns:
                    continue
                s = df[["distance(mm)", raw]].dropna()
                s = s.sort_values("distance(mm)")
                if len(s) < 3 or s[raw].nunique() < 2:
                    print(f"[{item} — {elem}] Constant or too short "
                          f"profile, excluded from inter-sample "
                          f"correlation.")
                    continue
                profiles[item] = s

            if len(profiles) < 2:
                print(f"\n[{elem}] Fewer than 2 samples with this element, "
                      f"skipping inter-sample correlation.")
                continue

            # Decide alignment axis: years if possible, else distance
            dated_items = [
                it for it in profiles
                if datings.get(it) is not None
            ]

            if len(dated_items) >= 2:
                if len(dated_items) < len(profiles):
                    undated = [it for it in profiles if it not in dated_items]
                    print(f"\n[{elem}] Year alignment: undated samples "
                          f"excluded: {', '.join(undated)}")
                profiles = {it: profiles[it] for it in dated_items}

                # Convert each profile to a year axis
                year_profiles = {}
                for item, s in profiles.items():
                    dating = datings[item]
                    d_year = dating.iloc[:, 0].astype(float).values
                    d_dist = dating.iloc[:, 1].astype(float).values

                    # Restrict to the distance range covered by dating
                    s_ok = s[
                        (s["distance(mm)"] >= d_dist.min()) &
                        (s["distance(mm)"] <= d_dist.max())
                    ]
                    if len(s_ok) < 3:
                        print(f"[{item} — {elem}] Profile outside dated "
                              f"distance range, excluded from year "
                              f"alignment.")
                        continue

                    order = np.argsort(d_dist)
                    years_at_pts = np.interp(
                        s_ok["distance(mm)"].values,
                        d_dist[order], d_year[order]
                    )
                    tmp = pd.DataFrame({
                        "year": years_at_pts,
                        "value": s_ok[raw].values
                    }).sort_values("year")

                    if tmp["year"].nunique() < 3:
                        print(f"[{item} — {elem}] Less than 3 distinct "
                              f"years after conversion, excluded.")
                        continue
                    year_profiles[item] = tmp

                if len(year_profiles) < 2:
                    print(f"\n[{elem}] Fewer than 2 usable dated profiles, "
                          f"skipping inter-sample correlation.")
                    continue

                # Common YEAR grid: intersection of year ranges
                y_lo = max(t["year"].min() for t in year_profiles.values())
                y_hi = min(t["year"].max() for t in year_profiles.values())
                if y_hi <= y_lo:
                    print(f"\n[{elem}] No common year range between "
                          f"samples, skipping.")
                    continue

                grid = np.arange(np.ceil(y_lo), np.floor(y_hi) + 0.5, 1.0)

                grid_df = pd.DataFrame({"year": grid})
                for item, t in year_profiles.items():
                    grid_df[item] = np.interp(
                        grid, t["year"].values, t["value"].values
                    )
                axis_label = (f"year alignment "
                              f"{np.ceil(y_lo):.0f}–{np.floor(y_hi):.0f}")

            else:
                # Fallback: common distance grid
                d_min = max(s["distance(mm)"].min() for s in profiles.values())
                d_max = min(s["distance(mm)"].max() for s in profiles.values())
                if d_max <= d_min:
                    print(f"\n[{elem}] No common distance range between "
                          f"samples, skipping.")
                    continue

                steps = [np.median(np.diff(s["distance(mm)"].values))
                         for s in profiles.values()]
                step = max(float(np.median(steps)), 1e-6)
                grid = np.arange(d_min, d_max + step / 2, step)

                grid_df = pd.DataFrame({"distance(mm)": grid})
                for item, s in profiles.items():
                    grid_df[item] = np.interp(
                        grid, s["distance(mm)"].values, s[raw].values
                    )
                axis_label = f"distance alignment {d_min:.1f}–{d_max:.1f} mm"

            prof = grid_df.drop(columns=grid_df.columns[0])
            corr = prof.corr(method=method)

            # Print pairwise results
            print("\n" + "=" * 60)
            print(f"INTER-SAMPLE CORRELATION — {elem}")
            print(f"({axis_label}, {len(prof)} points)")
            print("=" * 60)
            for a, b in itertools.combinations(corr.columns, 2):
                print(f"  {a}  vs  {b}:  r = {corr.loc[a, b]:.4f}")
            print("=" * 60)

            # Heatmap (samples x samples)
            n = len(corr.columns)
            fig, ax = plt.subplots(
                figsize=(max(5, 0.8 * n), max(4, 0.6 * n))
            )
            sns.heatmap(
                corr, annot=True, fmt=".2f", cmap='coolwarm',
                vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax
            )
            ax.set_title(
                f'Inter-sample correlation — {elem}\n'
                f'({method}, {axis_label})',
                fontsize=12, pad=15
            )
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.show()


    @staticmethod
    def _plot_single_matrix(corr, title, method,
                            transform_label="values as measured"):
        """Display a single correlation heatmap in its own window."""
        n_elements = len(corr.columns)

        fig_w = min(10, max(5, n_elements * 0.6))
        fig_h = min(7, max(4, n_elements * 0.35))

        if n_elements <= 8:
            font_size = 10
        elif n_elements <= 15:
            font_size = 8
        elif n_elements <= 25:
            font_size = 6
        else:
            font_size = 5

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        sns.heatmap(
            corr, annot=True, fmt=".2f",
            cmap='coolwarm', vmin=-1, vmax=1, ax=ax,
            annot_kws={"size": font_size},
            linewidths=0.5
        )
        ax.set_title(
            f'{title}\n({method} correlation, {transform_label})',
            fontsize=12, pad=15
        )
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()


    @staticmethod
    def _run_mantel_tests(matrices, method):
        """
        Compute pairwise Mantel statistics between correlation matrices.

        For each pair (A, B):
          1. Extract upper triangle (excluding diagonal) from each matrix
          2. Compute Pearson correlation between the two vectors
          3. Permute rows/columns of matrix B (999 times) to get p-value

        Results are displayed as a heatmap of Mantel r values and
        printed to console with p-values.
        """
        keys = list(matrices.keys())
        n = len(keys)

        def upper_triangle(mat):
            """Return the upper triangle values (excluding diagonal)
            as array."""
            vals = mat.values
            idx = np.triu_indices(vals.shape[0], k=1)
            return vals[idx]

        vectors = {k: upper_triangle(matrices[k]) for k in keys}

        mantel_r = np.full((n, n), np.nan)
        mantel_p = np.full((n, n), np.nan)

        n_perms = 999

        for i, j in itertools.combinations(range(n), 2):
            v_a = vectors[keys[i]]
            v_b = vectors[keys[j]]

            r_obs = np.corrcoef(v_a, v_b)[0, 1]

            mat_b = matrices[keys[j]].values.copy()
            count_ge = 0

            for _ in range(n_perms):
                perm = np.random.permutation(mat_b.shape[0])
                mat_b_perm = mat_b[perm][:, perm]
                v_b_perm = mat_b_perm[
                    np.triu_indices(mat_b_perm.shape[0], k=1)
                ]
                r_perm = np.corrcoef(v_a, v_b_perm)[0, 1]
                if r_perm >= r_obs:
                    count_ge += 1

            p_val = (count_ge + 1) / (n_perms + 1)

            mantel_r[i][j] = r_obs
            mantel_r[j][i] = r_obs
            mantel_p[i][j] = p_val
            mantel_p[j][i] = p_val

        np.fill_diagonal(mantel_r, 1.0)
        np.fill_diagonal(mantel_p, 0.0)

        # Print results to console
        print("\n" + "=" * 60)
        print("MANTEL TEST RESULTS")
        print("=" * 60)
        for i, j in itertools.combinations(range(n), 2):
            print(f"  {keys[i]}  vs  {keys[j]}")
            print(f"    Mantel r = {mantel_r[i][j]:.4f}")
            print(f"    p-value  = {mantel_p[i][j]:.4f}")
            sig = "***" if mantel_p[i][j] < 0.001 else \
                  "**" if mantel_p[i][j] < 0.01 else \
                  "*" if mantel_p[i][j] < 0.05 else "ns"
            print(f"    significance: {sig}")
            print()
        print("=" * 60)

        # Plot Mantel r heatmap
        fig, ax = plt.subplots(figsize=(8, 6))
        mantel_r_df = pd.DataFrame(mantel_r, index=keys, columns=keys)
        sns.heatmap(
            mantel_r_df, annot=True, fmt=".2f",
            cmap='coolwarm', vmin=-1, vmax=1, ax=ax,
            square=True, linewidths=0.5
        )
        ax.set_title(
            f'Mantel Test — Pairwise Matrix Correlation\n'
            f'({method}, {n_perms} permutations)', fontsize=12, pad=15
        )
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

        # Plot Mantel p-value heatmap
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        mantel_p_df = pd.DataFrame(mantel_p, index=keys, columns=keys)
        sns.heatmap(
            mantel_p_df, annot=True, fmt=".3f",
            cmap='RdYlGn_r', vmin=0, vmax=1, ax=ax2,
            square=True, linewidths=0.5
        )
        ax2.set_title(
            f'Mantel Test — p-values\n'
            f'(green = significant, red = not significant)', fontsize=12,
            pad=15
        )
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()