# -*- coding: utf-8 -*-
"""
ICP-MS Data Processing Application (ARGOS Software)
Created on Tue Mar 26 09:47:21 2024
Author: louet

Description:
    This application processes ICP-MS (Inductively Coupled Plasma Mass
    Spectrometry) data from laser ablation cartography measurements.
    It performs:
      - Data loading from CSV (ICP data) and Excel (standard concentrations)
      - Automatic detection of laser ablation start/end times
      - Interactive adjustment of ablation time boundaries
      - Background subtraction and signal extraction
      - Optional outlier removal (moving-median / MAD filter)
      - Drift correction (interpolation between standard measurements)
      - Quantification using external standard calibration with
        internal standard correction
      - Limit of Detection (LOD) calculation
      - Data visualisation and export
"""
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from PyQt5.QtWidgets import (
    QDialog, QPushButton, QLabel, QWidget,
    QFileDialog, QVBoxLayout, QHBoxLayout, QMessageBox,
    QDesktopWidget, QTableWidget, QTableWidgetItem, QComboBox, QDoubleSpinBox,
    QListWidget, QCheckBox, QSpinBox
)
from PyQt5.QtCore import Qt
from datetime import datetime, timedelta


from LAICPMS_map import Map_plotting
from LAICPMS_graph import Graph_plotting
from LAICPMS_merge import parse_line_name, sample_id, merge_lines


_WINDOW_STYLE = """
    QWidget {
        background-color: #f5f7fa;
    }
"""


def detect_header_lines(filepath, delimiter=';'):
    """
    Automatically detects the number of header lines in a CSV file.
    Returns the index of the first data line (0-based).
    """
    with open(filepath, 'r', encoding='latin-1', errors='ignore') as f:
        lines = f.readlines()
    
    for i, line in enumerate(lines):
        parts = line.strip().split(delimiter)
        if len(parts) < 2:
            continue
        # Count how many columns are numeric
        numeric_count = 0
        for part in parts:
            try:
                float(part.strip())
                numeric_count += 1
            except ValueError:
                pass
        # If more than 50% of the columns are numeric, this is a data line
        if numeric_count / len(parts) > 0.5:
            return i
    
    return 3  # Default value if nothing is detected

def base_name(line_name):
    """Return a line name without its 'part'/'line' suffix."""
    return re.split(r'[\s_-]+(?:partie|part|ligne|line)', line_name)[0]


def make_unique(names):
    """
    Add '_rep2', '_rep3'... to repeated line names.

    Lines are stored in dictionaries keyed by name: without this, a standard
    measured several times under the same name would overwrite itself.
    """
    used, result = set(names), []
    seen = set()
    for name in names:
        new, n = name, 1
        while new in seen or (n > 1 and new in used):
            n += 1
            new = f"{name}_rep{n}"
        seen.add(new)
        result.append(new)
    return result


def remove_outliers_mad(values, window=11, threshold=5.0):
    """
    Replace isolated outliers by the local median (Hampel filter).

    A point is an outlier if it deviates from the median of the surrounding
    window by more than `threshold` x 1.4826 x MAD (median absolute deviation).
    Where the MAD is zero (e.g. signal made mostly of zeros) the scatter cannot
    be estimated and the point is left unchanged.

    Parameters
    ----------
    values : np.ndarray
        1D signal of ONE ablation line.
    window : int
        Window length in points (odd).
    threshold : float
        Threshold, in scaled MAD.

    Returns
    -------
    tuple
        (cleaned signal, boolean mask of the replaced points)
    """
    values = np.asarray(values, dtype=float)
    if window % 2 == 0:
        window += 1
    if len(values) < window:
        return values.copy(), np.zeros(len(values), dtype=bool)
    padded = np.pad(values, window // 2, mode='reflect')
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    median = np.median(windows, axis=1)
    sigma = 1.4826 * np.median(np.abs(windows - median[:, None]), axis=1)
    mask = (sigma > 0) & (np.abs(values - median) > threshold * sigma)
    return np.where(mask, median, values), mask


def block_means(standard_blocks):
    """
    Mean time and mean signal of each block of standard lines.

    Parameters
    ----------
    standard_blocks : list of list of pd.DataFrame
        Standard lines measured back to back are grouped in the same block.

    Returns
    -------
    tuple
        (array of block times, DataFrame of mean signals: one row per block)
    """
    means = [pd.concat([line.mean().to_frame().T for line in block]).mean()
             for block in standard_blocks]
    means = pd.DataFrame(means).reset_index(drop=True)
    return means['Time [Sec]'].to_numpy(), means.iloc[:, 1:]


def standard_at_time(standard_blocks, time):
    """
    Standard signal linearly interpolated at a given time (one-row DataFrame).

    Before the first block / after the last one, the nearest block is used
    (no extrapolation).
    """
    times, signals = block_means(standard_blocks)
    row = {'Time [Sec]': time}
    for col in signals.columns:
        row[col] = np.interp(time, times, signals[col].to_numpy())
    return pd.DataFrame([row])


_FORBIDDEN_FILE_CHARS = re.compile(r'[\\/:*?"<>|\[\]]+')


def _safe_name(text, max_len=None):
    """File / sheet name without the characters Windows and Excel refuse."""
    text = _FORBIDDEN_FILE_CHARS.sub('_', str(text)).strip(' ._') or 'data'
    return text[:max_len] if max_len else text


def _unique_sheet(name, used):
    """Excel sheet name: 31 characters max and unique in the workbook."""
    base = _safe_name(name, 31)
    new, n = base, 1
    while new.lower() in used:
        n += 1
        suffix = f"_{n}"
        new = base[:31 - len(suffix)] + suffix
    used.add(new.lower())
    return new


def export_quantified_data(data_dict, folder, fmt='xlsx', include_merged=True,
                           lod=None, info=None):
    """
    Export quantified lines to Excel or CSV, grouped by sample.

    xlsx : one workbook per sample (sample + orientation), one sheet per
           line, plus (if include_merged) the merged lines, the mean of each
           part and the mean of all lines, and 'LOD' / 'info' sheets.
    csv  : one sub-folder per sample, one .csv file per sheet above.

    Parameters
    ----------
    data_dict : dict
        {line name: quantified DataFrame (distance(mm) + elements)}
    folder : str
        Destination folder.
    fmt : str
        'xlsx' or 'csv'.
    include_merged : bool
        Also export merged lines and means (see LAICPMS_merge).
    lod : pd.DataFrame or None
        Limits of detection, written in every sample.
    info : dict or None
        Processing parameters, written in an 'info' sheet / file.

    Returns
    -------
    list of str
        Paths of the written files.
    """
    # Raw lines, grouped by sample
    groups = {}
    for name, df in data_dict.items():
        sample, orientation, part, line = parse_line_name(name)
        sid = sample_id(sample, orientation)
        if line is None:
            # e.g. standards: no line number, keep the full name
            sheet = re.sub(r'_quanti$', '', str(name))
        elif part:
            sheet = f"part_{part}_line_{line}"
        else:
            sheet = f"line_{line}"
        groups.setdefault(sid, []).append((sheet, df))

    # Natural order: part1_line_2 before part1_line_10 before part2_line_1
    def _natural(item):
        return [int(t) if t.isdigit() else t.lower()
                for t in re.split(r'(\d+)', item[0])]
    for sid in groups:
        groups[sid].sort(key=_natural)

    # merged lines and means (only meaningful for multi-part / multi-line)
    if include_merged:
        merged = merge_lines(data_dict, strict=False)
        has_parts = {sample_id(s, o) for (s, o, p) in merged['part_means']}
        for (s, o, line), df in merged['lines'].items():
            if sample_id(s, o) in has_parts:
                groups[sample_id(s, o)].append((f"merged_line_{line}", df))
        for (s, o, part), df in sorted(merged['part_means'].items(),
                                       key=lambda kv: int(kv[0][2])):
            groups[sample_id(s, o)].append((f"mean_part_{part}", df))
        for (s, o), df in merged['sample_means'].items():
            groups[sample_id(s, o)].append(("mean_all_lines", df))

    info_df = None
    if info:
        info_df = pd.DataFrame(list(info.items()), columns=['parameter', 'value'])

    written = []
    for sid, sheets in groups.items():
        extra = []
        if lod is not None:
            extra.append(('LOD', lod))
        if info_df is not None:
            extra.append(('info', info_df))

        if fmt == 'xlsx':
            path = os.path.join(folder, f"{_safe_name(sid)}.xlsx")
            used = set()
            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                for sheet, df in sheets + extra:
                    df.to_excel(writer, sheet_name=_unique_sheet(sheet, used),
                                index=False)
            written.append(path)
        else:
            sub = os.path.join(folder, _safe_name(sid))
            os.makedirs(sub, exist_ok=True)
            used = set()
            for sheet, df in sheets + extra:
                stem = _safe_name(f"{sid}_{sheet}")
                while stem.lower() in used:
                    stem += "_bis"
                used.add(stem.lower())
                path = os.path.join(sub, f"{stem}.csv")
                # utf-8-sig: accents read correctly when opened in Excel
                df.to_csv(path, index=False, encoding='utf-8-sig')
                written.append(path)
    return written


class ExportDialog(QDialog):
    """Choice of export format and content."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export quantified data")
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Format:"))
        self.combo_format = QComboBox()
        self.combo_format.addItem("Excel (.xlsx) - one file per sample, one sheet per line", 'xlsx')
        self.combo_format.addItem("CSV - one folder per sample, one file per line", 'csv')
        layout.addWidget(self.combo_format)

        self.chk_merged = QCheckBox("Include merged segment (multi-part cores) and means profiles")
        self.chk_merged.setChecked(True)
        layout.addWidget(self.chk_merged)

        self.chk_all = QCheckBox("Include all lines (standards too), not only samples")
        layout.addWidget(self.chk_all)
        
        
        # Apply button styling
        _BUTTON_STYLE = '''
            QPushButton {
                background-color: green;
                color: white;
                border: 1px solid black;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: orange;
            }
            QPushButton:disabled {
                background-color: #b0bec5;
                color: #eceff1;
                border-color: black;
            }
        '''

        _BUTTON_CLOSE_STYLE = """
            QPushButton {
                background-color: #CD5C5C;
                color: white;
                border: 1px solid black;
                border-radius: 8px;
                padding: 8px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: orange;
            }
            QPushButton:pressed {
                background-color: orange;
            }
        """
        
        buttons = QHBoxLayout()
        btn_ok = QPushButton("Choose folder and export")
        btn_cancel = QPushButton("Cancel")
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btn_ok.setStyleSheet(_BUTTON_STYLE)
        btn_cancel.setStyleSheet(_BUTTON_CLOSE_STYLE)
        buttons.addWidget(btn_ok)
        buttons.addWidget(btn_cancel)
        layout.addLayout(buttons)

    def options(self):
        return {
            'fmt': self.combo_format.currentData(),
            'include_merged': self.chk_merged.isChecked(),
            'all_lines': self.chk_all.isChecked(),
        }


class MainClassQuantiMap(QWidget):
    """
    Main application class for ICP-MS cartography data processing.

    Single-class architecture: the main window IS this QWidget.
    All UI, pipeline logic, and inner processing classes live here.
    """

    # Periodic table elements for the internal standard dropdown
    ELEMENTS = [
        'H1', 'Li7', 'Be9', 'B10', 'B11', 'C12', 'C13', 'N14', 'N15',
        'O16', 'O17', 'F18', 'F19', 'Ne20', 'Ne22', 'Na23', 'Mg24',
        'Al27', 'Si28', 'P31', 'S32', 'Cl35', 'Ar40', 'K39', 'Ca40',
        'Sc45', 'Ti48', 'V51', 'Cr52', 'Mn55', 'Fe56', 'Co59', 'Ni58',
        'Cu63', 'Zn64', 'Ga69', 'Ge74', 'As75', 'Se80', 'Br79', 'Kr84',
        'Rb85', 'Sr88', 'Y89', 'Zr90', 'Nb93', 'Mo98', 'Tc98', 'Ru101',
        'Rh103', 'Pd106', 'Ag107', 'Cd114', 'In115', 'Sn120', 'Sb121',
        'Te130', 'I127', 'Xe132', 'Cs133', 'Ba138', 'La139', 'Ce140',
        'Pr141', 'Nd142', 'Pm145', 'Sm152', 'Eu153', 'Gd158', 'Tb159',
        'Dy164', 'Ho165', 'Er166', 'Tm169', 'Yb174', 'Lu175', 'Hf180',
        'Ta181', 'W184', 'Re187', 'Os192', 'Ir193', 'Pt195', 'Au197',
        'Hg202', 'Tl205', 'Pb208', 'Bi209', 'Th232', 'Pa231', 'U238',
        'Np237', 'Pu244', 'Am243', 'Cm247'
    ]

    def __init__(self):
        super().__init__()
        self.csv_path = None
        self.lase_path = None
        self.excel_path = None
        # Background limits (s), set in the 'Adjust Ablation Times' window
        self.washout = 20.0
        self.pre_margin = 20.0
        self._init_ui()


    def _init_ui(self):
        """Build the full interface."""
        self.setWindowTitle("Quantification mapping setup")
        self.resize(700, 600)
        self.setStyleSheet(_WINDOW_STYLE)

        layout = QVBoxLayout(self)

        # Title
        title = QLabel("LA-ICP-MS Data Processing")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: black;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # File selection section
        file_section_label = QLabel("1. Data Files")
        file_section_label.setStyleSheet("font-size: 14px; font-weight: bold; color: black;")
        layout.addWidget(file_section_label)

        # CSV button + label
        csv_row = QHBoxLayout()
        self.btn_csv = QPushButton("Browse ICP Data (CSV)")
        self.btn_csv.clicked.connect(self._select_csv)
        self.lbl_csv = QLabel("No file selected")
        self.lbl_csv.setStyleSheet("color: gray; font-style: italic;")
        csv_row.addWidget(self.btn_csv)
        csv_row.addWidget(self.lbl_csv, stretch=1)
        layout.addLayout(csv_row)

        # LASE button + label
        lase_row = QHBoxLayout()
        self.btn_lase = QPushButton("Browse Laser File (.LASE)")
        self.btn_lase.clicked.connect(self._select_lase)
        self.lbl_lase = QLabel("No file selected")
        self.lbl_lase.setStyleSheet("color: gray; font-style: italic;")
        lase_row.addWidget(self.btn_lase)
        lase_row.addWidget(self.lbl_lase, stretch=1)
        layout.addLayout(lase_row)

        # Excel button + label
        excel_row = QHBoxLayout()
        self.btn_excel = QPushButton("Browse Standard Concentrations (Excel)")
        self.btn_excel.clicked.connect(self._select_excel)
        self.lbl_excel = QLabel("No file selected")
        self.lbl_excel.setStyleSheet("color: gray; font-style: italic;")
        excel_row.addWidget(self.btn_excel)
        excel_row.addWidget(self.lbl_excel, stretch=1)
        layout.addLayout(excel_row)

        # Adjust ablation times button
        self.btn_adjust = QPushButton("2. Adjust Ablation Times")
        self.btn_adjust.setEnabled(False)
        self.btn_adjust.clicked.connect(self._adjust_times)
        layout.addWidget(self.btn_adjust)

        # Names section
        names_section_label = QLabel("3. Sample & Standard Names")
        names_section_label.setStyleSheet("font-size: 14px; font-weight: bold; color: black;")
        layout.addWidget(names_section_label)
        
        splstd = QHBoxLayout()
        
        # Sample name
        sample_row = QVBoxLayout()
        sample_row.addWidget(QLabel("Choose sample(s):"))
        self.list_sample = QListWidget()
        self.list_sample.setSelectionMode(QListWidget.MultiSelection)
        self.list_sample.setMinimumHeight(100)
        sample_row.addWidget(self.list_sample, stretch=1)
        splstd.addLayout(sample_row)


        # Standard name
        standard_row = QVBoxLayout()
        standard_row.addWidget(QLabel("Choose external standard:"))
        self.list_standard = QListWidget()
        self.list_standard.setSelectionMode(QListWidget.MultiSelection)
        self.list_standard.setMinimumHeight(100)
        standard_row.addWidget(self.list_standard, stretch=1)
        splstd.addLayout(standard_row)
        
        layout.addLayout(splstd)

        # Internal standard section
        intern_section_label = QLabel("4. Internal Standard")
        intern_section_label.setStyleSheet("font-size: 14px; font-weight: bold; color: black;")
        layout.addWidget(intern_section_label)
        
        # Internal standard element dropdown
        elem_row = QHBoxLayout()
        elem_row.addWidget(QLabel("Internal standard element:"))
        self.combo_element = QComboBox()
        self.combo_element.addItems(self.ELEMENTS)
        idx = self.ELEMENTS.index('C13')
        self.combo_element.setCurrentIndex(idx)
        elem_row.addWidget(self.combo_element, stretch=1)
        layout.addLayout(elem_row)
        
        # Concentration
        conc_row = QHBoxLayout()
        conc_row.addWidget(QLabel("Internal standard concentration (%):"))
        self.spin_conc = QDoubleSpinBox()
        self.spin_conc.setRange(0.0, 100.0)
        self.spin_conc.setDecimals(4)
        self.spin_conc.setValue(0)
        conc_row.addWidget(self.spin_conc)
        layout.addLayout(conc_row)

        # Corrections section
        corr_section_label = QLabel("5. Outlier Removal")
        corr_section_label.setStyleSheet("font-size: 14px; font-weight: bold; color: black;")
        layout.addWidget(corr_section_label)

        outlier_row = QHBoxLayout()
        self.chk_outliers = QCheckBox("Remove outliers (moving median)")
        self.chk_outliers.setChecked(True)
        outlier_row.addWidget(self.chk_outliers, stretch=1)
        outlier_row.addWidget(QLabel("Window (points):"))
        self.spin_window = QSpinBox()
        self.spin_window.setRange(5, 101)
        self.spin_window.setSingleStep(2)
        self.spin_window.setValue(11)
        self.spin_window.setToolTip("Odd number. An even value is rounded up to the next odd one.")
        outlier_row.addWidget(self.spin_window)
        outlier_row.addWidget(QLabel("Threshold (MAD):"))
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(2.0, 50.0)
        self.spin_threshold.setDecimals(1)
        self.spin_threshold.setValue(5.0)
        self.spin_threshold.setToolTip("Higher = fewer points replaced.")
        outlier_row.addWidget(self.spin_threshold)
        layout.addLayout(outlier_row)


        # Run button
        self.btn_run = QPushButton("6. Run Processing")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.run)
        layout.addWidget(self.btn_run)

        # Close button
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.close)
        layout.addWidget(self.btn_close)

        # Status label
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #2e7d32; font-style: italic;")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.lbl_status)

        # Apply button styling
        _BUTTON_STYLE = '''
            QPushButton {
                background-color: green;
                color: white;
                border: 1px solid black;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: orange;
            }
            QPushButton:disabled {
                background-color: #b0bec5;
                color: #eceff1;
                border-color: black;
            }
        '''

        _BUTTON_CLOSE_STYLE = """
            QPushButton {
                background-color: #CD5C5C;
                color: white;
                border: 1px solid black;
                border-radius: 8px;
                padding: 8px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: orange;
            }
            QPushButton:pressed {
                background-color: orange;
            }
        """

        self.btn_csv.setStyleSheet(_BUTTON_STYLE)
        self.btn_lase.setStyleSheet(_BUTTON_STYLE)
        self.btn_excel.setStyleSheet(_BUTTON_STYLE)
        self.btn_adjust.setStyleSheet(_BUTTON_STYLE)
        self.btn_run.setStyleSheet(_BUTTON_STYLE)
        self.btn_close.setStyleSheet(_BUTTON_CLOSE_STYLE)


    def _select_csv(self):
        """Open file dialog for CSV selection."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select ICP-MS Data File", "", "CSV files (*.csv)"
        )
        if path:
            self.csv_path = path
            self.lbl_csv.setText(os.path.basename(path))
            self.lbl_csv.setStyleSheet("color: #2e7d32; font-style: normal;")
            self._check_files_loaded()

    def _select_lase(self):
        """Open file dialog for .LASE selection."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Laser File", "", "LASE files (*.lase)"
        )
        if path:
            self.lase_path = path
            self.lbl_lase.setText(os.path.basename(path))
            self.lbl_lase.setStyleSheet("color: #2e7d32; font-style: normal;")
            self._check_files_loaded()

    def _select_excel(self):
        """Open file dialog for Excel selection."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Standard Concentrations File", "", "Excel files (*.xlsx)"
        )
        if path:
            self.excel_path = path
            self.lbl_excel.setText(os.path.basename(path))
            self.lbl_excel.setStyleSheet("color: #2e7d32; font-style: normal;")
            self._check_files_loaded()

    def _check_files_loaded(self):
        """Enable the 'Adjust Times' button if all three files are loaded."""
        if self.csv_path and self.lase_path and self.excel_path:
            self.btn_adjust.setEnabled(True)
            self.lbl_status.setText("All files loaded. You can now adjust ablation times.")
        else:
            self.btn_adjust.setEnabled(False)
            self.lbl_status.setText("")


    def _adjust_times(self):
        """
        Load data, detect initial time, and open the interactive plot
        for adjusting ablation boundaries.
        """
        # Load CSV
        header_idx = detect_header_lines(self.csv_path)
        self.full_data = pd.read_csv(self.csv_path, header=header_idx, low_memory=False)
        self.full_data = self.full_data.iloc[:-1]
        self.full_data = self.full_data.astype(float)

        # Load Excel
        self.standard_concentration = pd.read_excel(self.excel_path)

        # Detect initial time
        self.initial_time = self.initialisation_time(self.full_data)
        self.full_data = self.full_data.drop(self.full_data.columns[-1], axis=1)

        # Extract characteristic times from .LASE
        self.characteristic_times = MainClassQuantiMap.data_information(self.lase_path)
        self.times_list = self.characteristic_times.extract_laser_times(self.initial_time)
        self.times_list.sort()

        # Open interactive plot
        tmin, tmax = self.full_data['Time [Sec]'].min(), self.full_data['Time [Sec]'].max()
        xlim = (tmin, tmax / 20)
        plot = MainClassQuantiMap.data_plot(
            self.full_data, self.times_list, 'Time [Sec]',
            self.combo_element.currentText(), xlim,
            washout=self.washout, pre_margin=self.pre_margin
        )
        self.times_list = plot.keep_plotting()
        # Background limits chosen on the plot -> used by the processing
        self.washout, self.pre_margin = plot.washout, plot.pre_margin

        # Populate sample & standard dropdowns with names from .LASE
        available_names = self.characteristic_times.get_dataframe().dropna()
        unique_names = list(set([base_name(name) for name in available_names]))
        unique_names.sort()
        
        
        self.list_sample.clear()
        self.list_sample.addItems(unique_names)

        self.list_standard.clear()
        self.list_standard.addItems(unique_names)
        
        self.nbr_lines = int(len(self.times_list) / 2)
        self.base_names_list = [base_name(name) for name in available_names]
        self.names_list = make_unique(available_names.tolist())
        self.speed_data = self.characteristic_times.extract_speed_line()


        # Enable run button
        self.btn_run.setEnabled(True)
        self.lbl_status.setText("Times adjusted. Fill in the fields and click 'Run Processing'.")


    def run(self):
        """Validate inputs and launch the processing pipeline."""
        sample_items = self.list_sample.selectedItems()
        sample_name = ", ".join([item.text() for item in sample_items]) if sample_items else ""
        standard_item = self.list_standard.selectedItems()
        # Several names can be selected if they are the SAME reference material
        # (e.g. "NIST612_start" and "NIST612_end")
        standard_name = [item.text() for item in standard_item]
        intern_conc = self.spin_conc.value()
        intern_elem = self.combo_element.currentText()

        if not sample_name:
            QMessageBox.warning(self, "Missing Input", "Please enter the sample name(s).")
            return
        if not standard_name:
            QMessageBox.warning(self, "Missing Input", "Please enter the standard name.")
            return

        # Run pipeline directly (same class, no parent_app needed)
        self.run_pipeline(
            self.csv_path, self.lase_path, self.excel_path,
            sample_name, standard_name, intern_conc, intern_elem,
            remove_outliers=self.chk_outliers.isChecked(),
            outlier_window=self.spin_window.value() | 1,
            outlier_threshold=self.spin_threshold.value(),
            washout=self.washout, pre_margin=self.pre_margin
        )



    def run_pipeline(self, csv_path, lase_path, excel_path,
                     sample_name, standard_name,
                     intern_stand_concentration, intern_stand_element,
                     remove_outliers=False, outlier_window=11, outlier_threshold=5.0,
                     washout=20.0, pre_margin=20.0):
        """
        Run the full processing pipeline after user has filled the setup window.
        Steps 1-4 were already done in _adjust_times(), so we reuse those results.
        """
        # Step 5: Use names from the GUI (already selected in combo boxes)
        self.standard_name = [standard_name] if isinstance(standard_name, str) else standard_name
        self.sample_name = re.split(r"[;:, ]+", sample_name)

        # Step 6: Internal standard concentration
        self.internStand_concentration = intern_stand_concentration * 10000  # % → ppm

        # Step 7: Find common elements between ICP data and standard
        self.common_cols = list(
            self.full_data.columns.intersection(self.standard_concentration['element'])
        )
        self.standard_concentration = self.standard_concentration[
            self.standard_concentration['element'].isin(self.common_cols)
        ].reset_index(drop=True)
        # Same element order as the ICP data: the quantification pairs
        # intensities and concentrations by position
        excel_cols = self.standard_concentration.columns
        self.standard_concentration = (
            self.standard_concentration.set_index('element')
            .loc[self.common_cols].reset_index()[excel_cols]
        )

        # Step 8: Process raw ICP data (background subtraction per line)
        self.all_data_dict = {}
        self.IntStd_background_tot = {}
        self.background_lines = {}
        self.outlier_count = pd.Series(0, index=self.common_cols)
        nbr_points = 0
        nbr = 0
        for i in range(0, self.nbr_lines):
            self.rslt = self.ICP_data_processing(
                self.full_data, self.standard_concentration,
                self.times_list, self.times_list[(i + nbr):(i + 2 + nbr)],
                remove_outliers, outlier_window, outlier_threshold,
                intern_element=intern_stand_element,
                washout=washout, pre_margin=pre_margin
            )
            self.outlier_count += self.rslt[3]
            self.background_sd = self.rslt[4]
            nbr_points += len(self.rslt[0])
            self.all_data_dict[self.names_list[i]] = self.rslt[0]
            self.background_tot = self.rslt[1]
            self.background_lines[self.names_list[i]] = self.rslt[1]
            self.IntStd_background_tot[self.names_list[i]] = self.rslt[2]
            nbr = nbr + 1

        # Step 9: Find the external standard data
        # Standard lines measured back to back are grouped into one block
        self.quanti_standard = None
        standard_blocks = []
        previous = None
        for i in range(0, self.nbr_lines):
            if self.base_names_list[i] in self.standard_name:
                line = self.all_data_dict[self.names_list[i]]
                if self.quanti_standard is None:
                    self.quanti_standard = line
                if previous is not None and previous == i - 1:
                    standard_blocks[-1].append(line)
                else:
                    standard_blocks.append([line])
                previous = i

        if self.quanti_standard is None:
            available = list(self.all_data_dict.keys())
            QMessageBox.critical(
                self, "Standard Not Found",
                f"Standard '{self.standard_name}' not found in data.\n"
                f"Available names:\n{available}"
            )
            return

        # Step 10: Internal standard element
        self.standard_intern_name = intern_stand_element

        # Step 10b: Drift correction (always applied when possible)
        self.standard_blocks = None
        if len(standard_blocks) >= 2:
            self.standard_blocks = standard_blocks
        else:
            QMessageBox.warning(
                self, "Drift correction not possible",
                "The external standard was measured only once (or only back to back).\n"
                "At least two measurements separated by sample lines are needed.\n\n"
                "Processing continues WITHOUT drift correction."
            )
        self.background_margins = (washout, pre_margin)
        self._report_corrections(
            remove_outliers, outlier_window, outlier_threshold, nbr_points
        )

        # Step 11: Quantification
        self.quantification_instance = MainClassQuantiMap.QuantificationClass()
        self.result = self.quantification_instance.quantification_icp(
            self.nbr_lines, self.names_list, self.sample_name, self.all_data_dict,
            self.quanti_standard, self.standard_concentration, self.standard_intern_name,
            self.internStand_concentration, self.speed_data, self.background_tot,
            self.IntStd_background_tot, self.standard_blocks,
            background_sd=self.background_sd
        )

        self.all_data_dict_quanti = self.result[0]
        self.all_data_dict_quanti_brut = self.all_data_dict_quanti.copy()
        self.quanti_sample_brut = self.result[1]
        self.quanti_sample_dict_brut = self.result[2]
        self.LOD_sample = self.result[3]

        # Step 12: Calculate mean LOD across all samples
        self.LOD_mean = pd.concat(self.LOD_sample.values(), axis=0)
        self.LOD_mean = (self.LOD_mean.mean()).to_frame().T
        self.LOD_mean = self.LOD_mean.round(3)
        self.LOD_mean.to_csv('LOD.csv', index=False)

        # Step 13: Display user choices window
        self.UserChoices = MainClassQuantiMap.UserChoices(
            self.all_data_dict, self.names_list, self.quanti_standard, self.nbr_lines,
            self.sample_name, self.standard_concentration, self.standard_intern_name,
            self.internStand_concentration, self.speed_data, self.quanti_sample_dict_brut,
            self.quanti_sample_brut, self.all_data_dict_quanti, self.LOD_mean,
            self.background_tot, self.IntStd_background_tot,
            standard_blocks=self.standard_blocks,
            background_sd=self.background_sd,
            background_info=("linear interpolation between the gaps bracketing each line "
                             f"(washout {washout:g} s, margin {pre_margin:g} s)")
        )
        self.UserChoices.show()


    def _report_corrections(self, remove_outliers, window, threshold, nbr_points):
        """Write what the corrections did to 'corrections.csv' and the status label."""
        report = pd.DataFrame({'element': self.common_cols})
        messages = []

        if remove_outliers:
            percent = 100 * self.outlier_count / max(nbr_points, 1)
            report['outliers_replaced'] = self.outlier_count.values
            report['outliers_replaced_%'] = percent.round(3).values
            messages.append(
                f"Outliers: {percent.mean():.2f}% of points replaced "
                f"(max {percent.max():.2f}%, {percent.idxmax()}; "
                f"window {window}, threshold {threshold:g})"
            )
        else:
            messages.append("Outliers: not removed")

        washout, pre_margin = self.background_margins
        messages.append(
            f"Background: linear interpolation per line "
            f"(washout {washout:g} s, margin {pre_margin:g} s)")
        if getattr(self, 'excluded_edges', None):
            messages.append(
                "Background period(s) excluded (signal not representative): "
                + ", ".join(self.excluded_edges))
        bg = pd.DataFrame(self.background_lines).T  # one row per line
        if len(bg) > 1:
            # Variation of the background along the run, in % of its mean
            report['background_variation_%'] = (
                100 * (bg.max() - bg.min()) / bg.mean().abs()
            ).round(2).reindex(self.common_cols).values

        if self.standard_blocks:
            times, signals = block_means(self.standard_blocks)
            ratios = signals.div(signals[self.standard_intern_name], axis=0)
            report['standard_drift_%'] = (
                100 * (signals.iloc[-1] / signals.iloc[0] - 1)).round(2).values
            report['standard_drift_vs_internal_standard_%'] = (
                100 * (ratios.iloc[-1] / ratios.iloc[0] - 1)).round(2).values

            outside = 0
            for name in self.names_list[:self.nbr_lines]:
                if any(sample in name for sample in self.sample_name):
                    mid_time = self.all_data_dict[name]['Time [Sec]'].mean()
                    outside += not (times[0] <= mid_time <= times[-1])
            messages.append(f"Drift: corrected with {len(times)} standard measurements")
            if outside:
                messages.append(
                    f"Warning: {outside} sample line(s) not bracketed by the standard "
                    "(nearest standard measurement used)"
                )
        else:
            messages.append("Drift: not corrected")

        report.to_csv('corrections.csv', index=False)
        self.lbl_status.setText("\n".join(messages))
        print("\n".join(messages))


    def initialisation_time(self, data_file):
        """
        Detect the initial ablation start time.

        Parameters
        ----------
        data_file : pd.DataFrame
            The ICP-MS data.

        Returns
        -------
        float
            The 'initial' ablation start time that can later be adjusted by the user.
        """
        data_file['total'] = data_file.iloc[:, 1:].sum(axis=1)
        threshold = data_file['total'].mean()
        mask = data_file['total'] > threshold
        index = mask.idxmax() if mask.any() else None
        self.init_time = data_file['Time [Sec]'][index]
        return self.init_time


    def ICP_data_processing(self, file_csv, file_concentration, time_list, time_acquisition,
                            remove_outliers=False, outlier_window=11, outlier_threshold=5.0,
                            intern_element='C13', washout=20.0, pre_margin=20.0):
        """
        Process raw ICP-MS data by subtracting background from signal.

        The background of each line is linearly interpolated in time between
        the gap just before and the gap just after the line, so that it
        follows a drift of the background during the run.

        Parameters
        ----------
        file_csv : pd.DataFrame
            The sample or standard file.
        file_concentration : pd.DataFrame
            File containing the internal standard concentrations for the external standard.
        time_list : list
            All characteristic times (start/end of ablations), sorted.
        time_acquisition : list
            Acquisition time, i.e., start to end time of the signal.
        remove_outliers : bool
            Replace outliers by the local median (see remove_outliers_mad).
        outlier_window, outlier_threshold : int, float
            Parameters of the outlier filter.
        intern_element : str
            Internal standard element (column name), e.g. 'C13'.
        washout : float
            Seconds excluded after the end of each line (signal washout).
        pre_margin : float
            Seconds excluded before the start of each line.

        Returns
        -------
        tuple
            (processed_data, mean background subtracted from this line,
             internal standard background of this line,
             number of outliers replaced per element,
             standard deviation of the background per element)
        """
        self.common_cols = list(file_csv.columns.intersection(file_concentration['element']))
        self.quanti = file_csv.loc[:, self.common_cols].copy()
        self.quanti.insert(0, 'Time [Sec]', file_csv['Time [Sec]'])
        t = self.quanti['Time [Sec]']

        # Gap k lies between line k-1 and line k (gap 0: before the first
        # line, last gap: after the last line). Line i is bracketed by
        # gaps i and i+1.
        # The periods before the first line and after the last one are
        # limited to the usual length of a gap: the end of an acquisition
        # often records something else (plasma / gas change, transients)
        inner = [time_list[i + 1] - pre_margin - (time_list[i] + washout)
                 for i in range(1, (self.nbr_lines * 2) - 1, 2)]
        inner = [d for d in inner if d > 0]
        gap_len = float(np.median(inner)) if inner else np.inf

        start = time_list[0] - pre_margin
        background_frames = [self.quanti[(t < start) & (t > start - gap_len)].copy()]
        for i in range(1, (self.nbr_lines * 2) - 1, 2):
            back = self.quanti[
                (t > (time_list[i] + washout)) &
                (t < (time_list[i + 1] - pre_margin))
            ].copy()
            background_frames.append(back)
        end = time_list[-1] + washout
        background_frames.append(self.quanti[(t > end) & (t < end + gap_len)].copy())

        # Edge periods (before the first / after the last line) are dropped
        # if they do not look like the neighbouring gap: median, over the
        # elements, of the ratio edge / neighbour beyond a factor 2
        # (e.g. gas flows shut down at the end of a run)
        self.excluded_edges = []
        inner_frames = [f for f in background_frames[1:-1] if len(f)]
        if inner_frames:
            for k, neighbour, label in ((0, inner_frames[0], 'before first line'),
                                        (-1, inner_frames[-1], 'after last line')):
                f = background_frames[k]
                if not len(f):
                    continue
                ref = neighbour.iloc[:, 1:].median()
                edge = f.iloc[:, 1:].median()
                ok = ref > 100  # elements with enough counts to compare
                if ok.sum() == 0:
                    continue
                ratio = np.log10((edge[ok] + 1) / ref[ok])
                if np.median(np.abs(ratio)) > np.log10(2):
                    background_frames[k] = f.iloc[0:0]
                    self.excluded_edges.append(label)

        background = pd.concat(background_frames)
        bg_cols = background.columns[1:]
        if background.empty:
            raise ValueError(
                "No background point left: the gaps between lines are shorter "
                "than washout + margin. Reduce these values.")
        mean_background = background[bg_cols].mean()

        # Background scatter for the LOD: standard deviation pooled WITHIN
        # each gap, so that a slow drift of the background between gaps
        # does not inflate it
        frames = [f for f in background_frames if len(f) > 1]
        dof = sum(len(f) - 1 for f in frames)
        if dof > 0:
            pooled_var = sum(f[bg_cols].var(ddof=1) * (len(f) - 1) for f in frames) / dof
            background_sd = np.sqrt(pooled_var)
        else:
            background_sd = background[bg_cols].std(ddof=1)

        self.quanti = self.quanti[
            (t > time_acquisition[0]) & (t < time_acquisition[1])
        ].copy()
        cols = self.quanti.columns[1:]

        # Index of this line in the run
        line = int(np.argmin(np.abs(np.asarray(time_list) - time_acquisition[0]))) // 2
        n_gaps = len(background_frames)
        # Nearest non-empty gap before / after the line (an empty gap
        # happens when two lines are closer than washout + margin)
        before = next((background_frames[k] for k in range(line, -1, -1)
                       if len(background_frames[k])), None)
        after = next((background_frames[k] for k in range(line + 1, n_gaps)
                      if len(background_frames[k])), None)
        anchors = [f for f in (before, after) if f is not None]
        times = np.array([f['Time [Sec]'].mean() for f in anchors])
        levels = [f[bg_cols].mean() for f in anchors]
        line_time = self.quanti['Time [Sec]'].to_numpy()
        bg_line = pd.DataFrame(
            {col: np.interp(line_time, times, [lv[col] for lv in levels])
             for col in cols},
            index=self.quanti.index)

        self.quanti.loc[:, cols] = self.quanti.loc[:, cols] - bg_line

        # Outliers are removed before clipping, which would distort the scatter
        outlier_count = pd.Series(0, index=cols)
        if remove_outliers:
            for col in cols:
                cleaned, mask = remove_outliers_mad(
                    self.quanti[col].to_numpy(), outlier_window, outlier_threshold
                )
                self.quanti[col] = cleaned
                outlier_count[col] = mask.sum()

        self.quanti.loc[:, cols] = self.quanti.loc[:, cols].clip(lower=0)

        # Background actually subtracted from this line (mean over the line)
        self.back2 = bg_line.mean() if len(bg_line) else mean_background
        # Background of the internal standard actually chosen in the GUI
        self.IntStd_background = self.back2[intern_element]

        return (self.quanti, self.back2, self.IntStd_background, outlier_count,
                background_sd)


    class data_information:
        """
        Class to extract ablation times, line names, and scan speed from .LASE file.
        """

        def __init__(self, filename):
            self.filename = filename
            self.Name = []
            self.df = MainClassQuantiMap.data_information.read_file(self)
            self.extract_names()

        def read_file(self):
            """Read and parse the .LASE file."""
            with open(self.filename, "r", encoding="latin-1", errors="ignore") as f:
                contenu = f.read()
            lines = contenu.split("\n")
            colonnes = lines[2].split(";")
            self.df = pd.DataFrame(
                [ligne.split(";") for ligne in lines[2:]],
                columns=colonnes
            )
            return self.df

        def time_to_sec(self, time_str):
            """Convert a time string to seconds."""
            time_obj = datetime.strptime(time_str, '%H:%M:%S.%f').time()
            time_in_sec = timedelta(
                hours=time_obj.hour, minutes=time_obj.minute,
                seconds=time_obj.second, microseconds=time_obj.microsecond
            ).total_seconds()
            return time_in_sec

        def extract_laser_times(self, initial_time):
            """
            Extract laser ablation start/end times.

            Parameters
            ----------
            initial_time : float
                Initial time offset for synchronization.

            Returns
            -------
            list
                List of all characteristic times (start/end of ablations).
            """
            C = pd.DataFrame()
            Times_LASER = pd.DataFrame()

            C.insert(0, 'time_start', self.df.filter(like='Spot0.Pass1.Time.LaserOn'))
            C.insert(1, 'time_end', self.df.filter(like='Spot1.Pass1.Time.LaserOff'))
            C = C.dropna()
            C = C.reset_index(drop=True)

            Times_LASER.insert(0, 'time_start', C['time_start'].str.extract(r'(\d{2}:\d{2}:\d{2}\.\d{3})'))
            Times_LASER.insert(1, 'time_end', C['time_end'].str.extract(r'(\d{2}:\d{2}:\d{2}\.\d{3})'))

            self.times_laser = Times_LASER.apply(
                lambda col: pd.to_timedelta(col).dt.total_seconds()
            )

            t_0 = self.times_laser.loc[0, 'time_start'] - initial_time
            self.times_laser['time_start'] = self.times_laser['time_start'] - t_0
            self.times_laser['time_end'] = self.times_laser['time_end'] - t_0

            A = pd.concat([self.times_laser['time_start'], self.times_laser['time_end']])
            self.times_laser_list = A.values.tolist()
            return self.times_laser_list

        def extract_line_name(self, row):
            """Extract line name from a row using regex."""
            match = re.search(r'Line,"(.+?)",', row)
            if match:
                return match.group(1)
            return None

        def extract_speed_line(self):
            """Extract laser scan speed from .LASE file."""
            speed = self.df.filter(like='ScanSpeed')
            speed = speed.dropna()
            speed['speed'] = speed.iloc[:, 1].apply(
                lambda x: float(x.split('=')[1]) if '=' in x else None
            )
            return speed['speed'].iloc[0]

        def extract_names(self):
            """Extract all line names from the .LASE file."""
            self.Name = self.df.iloc[:, 0].apply(self.extract_line_name)

        def get_dataframe(self):
            """Return the Series of line names."""
            return self.Name


    class data_plot:
        """
        Interactive plot for adjusting ablation time boundaries and the
        background intervals.

        Red lines         : start / end of each ablation line.
        Light blue areas  : signal (ablation).
        Blue dashed lines : limits of the background intervals
                            (end + washout, next start - margin).
        Green areas       : background actually used.
        """

        # (label, attribute shifted, step in s, kind)
        _CONTROLS = [
            ('Start Lines', 'start', 0.1),
            ('End Lines', 'end', 0.1),
            ('Background after end (washout)', 'washout', 0.5),
            ('Background before start (margin)', 'pre_margin', 0.5),
        ]

        def __init__(self, data_file, Times_lines, x_col, y_col, xlim,
                     washout=20.0, pre_margin=20.0):
            self.data_file = data_file
            self.Times_lines = list(Times_lines)
            self.washout = float(washout)
            self.pre_margin = float(pre_margin)
            self.x_col = x_col
            self.y_col = y_col
            self.fig, self.ax = plt.subplots()
            self.fig.subplots_adjust(top=0.80, bottom=0.12)
            self.ax.set_xlim(xlim)
            self.ax.plot(data_file[x_col], data_file[y_col], lw=0.8, color='#1f4e79')
            self.ax.set_xlabel(x_col)
            self.ax.set_ylabel(y_col)

            self.lines = [self.ax.axvline(x=t, color='r') for t in self.Times_lines]
            self.bg_lines = []
            self.bg_spans = []
            self._draw_background()
            self._add_legend()

            self.shift_timer = None
            self.shift_delay = 400      # ms before a held button starts repeating
            self.shift_interval = 120   # ms between repeats (a redraw takes ~100 ms)
            self.active = None          # (attribute, direction) while a button is held

            # Connected BEFORE the buttons are created so that it runs before
            # their own handlers: clears a mouse grab left over by a release
            # that never arrived (otherwise 'Another Axes already grabs mouse
            # input' and every click is sent to the old button)
            self.fig.canvas.mpl_connect('button_press_event', self._clear_stale_grab)

            # One row per control: '<'  label  '>'
            self.buttons = []
            self.labels = {}
            self._keep = []
            row_h, row_gap = 0.025, 0.031
            for row, (label, attr, step) in enumerate(self._CONTROLS):
                y = 0.96 - row_gap * row
                ax_l = self.fig.add_axes([0.30, y, 0.04, row_h])
                ax_c = self.fig.add_axes([0.35, y, 0.30, row_h])
                ax_r = self.fig.add_axes([0.66, y, 0.04, row_h])
                b_l = Button(ax_l, '<', color='green', hovercolor='orange')
                b_c = Button(ax_c, label, color='white', hovercolor='white')
                b_r = Button(ax_r, '>', color='green', hovercolor='orange')
                for b in (b_l, b_r):
                    b.label.set_color('white')
                    b.label.set_fontweight('bold')
                b_c.label.set_fontsize(9)
                b_l.on_clicked(lambda e, a=attr: self.shift(a, -1))
                b_r.on_clicked(lambda e, a=attr: self.shift(a, +1))
                self.buttons += [(b_l, attr, -1), (b_r, attr, +1)]
                self.labels[attr] = (b_c, label)
                self._keep += [b_l, b_c, b_r]
            self._update_labels()

            # Holding a button down shifts continuously
            self.fig.canvas.mpl_connect('button_press_event', self.on_button_press)
            self.fig.canvas.mpl_connect('button_release_event', self.on_button_release)
            # Mouse leaving the window or the window closing: stop repeating
            self.fig.canvas.mpl_connect('figure_leave_event', self.on_button_release)
            self.fig.canvas.mpl_connect('close_event', self.on_button_release)

            # Same colours as the 'Close' buttons of the application
            ax_button_close = self.fig.add_axes(
                [0.30, 0.96 - row_gap * len(self._CONTROLS), 0.40, row_h])
            self.button_close = Button(
                ax_button_close,
                'Click here when times are correctly adjusted',
                color='#CD5C5C', hovercolor='orange'
            )
            self.button_close.label.set_color('white')
            self.button_close.label.set_fontweight('bold')
            self.button_close.label.set_fontsize(9)
            self.button_close.on_clicked(self.close)

            self.fig.canvas.mpl_connect('scroll_event', self.scroll)

            self.tmin, self.tmax = self.data_file[x_col].min(), self.data_file[x_col].max()
            self.step = (self.tmax - self.tmin) / 1000

            ax_slider = self.fig.add_axes([0.1, 0.001, 0.8, 0.05])
            self.slider = Slider(ax_slider, 'X', self.tmin, self.tmax)
            self.slider.on_changed(self.update)

            try:
                figManager = plt.get_current_fig_manager()
                figManager.full_screen_toggle()
            except AttributeError:
                pass

        # background display
        def background_intervals(self):
            """List of (start, end) background intervals used by the processing."""
            t = sorted(self.Times_lines)
            intervals = []
            for i in range(1, len(t) - 1, 2):
                a, b = t[i] + self.washout, t[i + 1] - self.pre_margin
                if b > a:
                    intervals.append((a, b))
            return intervals

        def _draw_background(self):
            for artist in self.bg_lines + self.bg_spans:
                artist.remove()
            t = sorted(self.Times_lines)
            self.bg_lines = (
                [self.ax.axvline(x=t[i] + self.washout, color='b', ls='--', lw=1)
                 for i in range(1, len(t), 2)] +
                [self.ax.axvline(x=t[i] - self.pre_margin, color='b', ls='--', lw=1)
                 for i in range(0, len(t), 2)]
            )
            inner = self.background_intervals()
            # Signal (ablation) between each start and end
            self.bg_spans = [self.ax.axvspan(t[i], t[i + 1], color='#ADD8E6', alpha=0.45, lw=0)
                             for i in range(0, len(t) - 1, 2)]
            self.bg_spans += [self.ax.axvspan(a, b, color='green', alpha=0.15, lw=0)
                              for a, b in inner]
            # Before the first / after the last line: same length as a usual
            # gap; hatched because the processing drops them if they are not
            # representative (e.g. gas flows shut down at the end of the run)
            if inner and t:
                length = float(np.median([b - a for a, b in inner]))
                for a, b in ((t[0] - self.pre_margin - length, t[0] - self.pre_margin),
                             (t[-1] + self.washout, t[-1] + self.washout + length)):
                    self.bg_spans.append(self.ax.axvspan(
                        a, b, facecolor='none', edgecolor='green', hatch='//', lw=0))

        def _add_legend(self):
            from matplotlib.patches import Patch
            from matplotlib.lines import Line2D
            handles = [
                Patch(facecolor='#ADD8E6', alpha=0.45, label='Signal (ablation)'),
                Patch(facecolor='green', alpha=0.15, label='Background'),
                Patch(facecolor='none', edgecolor='green', hatch='//',
                      label='Background before first / after last line\n(used only if representative)'),
                Line2D([], [], color='r', label='Start / end of ablation'),
                Line2D([], [], color='b', ls='--', lw=1, label='Background limits'),
            ]
            self.ax.legend(handles=handles, loc='upper right', fontsize=8, framealpha=0.95)

        def _update_labels(self):
            for attr in ('washout', 'pre_margin'):
                button, label = self.labels[attr]
                button.label.set_text(f"{label}: {getattr(self, attr):.1f} s")

        # shifting
        def shift(self, attr, direction):
            """Shift all start lines, all end lines, or a background limit."""
            step = dict((a, s) for _, a, s in self._CONTROLS)[attr]
            if attr in ('start', 'end'):
                first = 0 if attr == 'start' else 1
                new_lines = self.Times_lines.copy()
                for i in range(first, len(self.lines), 2):
                    new_lines[i] += direction * step
                    self.lines[i].set_xdata([new_lines[i]])
                self.Times_lines = new_lines
            else:
                setattr(self, attr, max(0.0, getattr(self, attr) + direction * step))
                self._update_labels()
            self._draw_background()
            self.fig.canvas.draw_idle()

        # kept for compatibility with the previous interface
        def shift_start_lines_left(self, event):
            self.shift('start', -1)

        def shift_start_lines_right(self, event):
            self.shift('start', +1)

        def shift_end_lines_left(self, event):
            self.shift('end', -1)

        def shift_end_lines_right(self, event):
            self.shift('end', +1)

        def on_button_press(self, event):
            """Start continuous shifting while a '<' / '>' button is held."""
            if event.inaxes is None:
                return
            for button, attr, direction in self.buttons:
                if button.ax == event.inaxes:
                    self.active = (attr, direction)
                    self.start_shift_timer()
                    return

        def on_button_release(self, event=None):
            self.active = None
            self.stop_shift_timer()

        def _clear_stale_grab(self, event):
            """Release a mouse grab whose release event was lost."""
            self.on_button_release()
            canvas = self.fig.canvas
            grabber = getattr(canvas, 'mouse_grabber', None)
            if grabber is not None:
                canvas.release_mouse(grabber)

        def start_shift_timer(self):
            self.stop_shift_timer()
            # Single-shot first tick after a delay (a simple click is already
            # handled by on_clicked), then regular repeats
            self.shift_timer = self.fig.canvas.new_timer(
                interval=self.shift_delay,
                callbacks=[(self.shift_loop, (), {})]
            )
            self.shift_timer.start()

        def stop_shift_timer(self):
            if self.shift_timer is not None:
                self.shift_timer.stop()
                self.shift_timer = None

        @staticmethod
        def _mouse_is_down():
            """True if a mouse button is physically held (Qt), else assume yes."""
            try:
                from PyQt5.QtWidgets import QApplication
                return QApplication.mouseButtons() != Qt.NoButton
            except Exception:
                return True

        def shift_loop(self):
            # Safety net: the release event can be lost (redraw lag, release
            # outside the window...) -> stop instead of shifting forever
            if self.active is None or not self._mouse_is_down():
                self.on_button_release()
                return
            if self.shift_timer is not None and self.shift_timer.interval != self.shift_interval:
                self.shift_timer.interval = self.shift_interval
            try:
                self.shift(*self.active)
            except Exception:
                self.on_button_release()
                raise

        # navigation
        def keep_plotting(self):
            """Wait for the plot window to close and return adjusted times."""
            self.stop_shift_timer()
            plt.show(block=True)
            return self.Times_lines

        def scroll(self, event):
            """Handle mouse scroll for panning the plot."""
            x0, x1 = self.ax.get_xlim()
            if event.button == 'up':
                self.ax.set_xlim(x0 + self.step, x1 + self.step)
            elif event.button == 'down':
                self.ax.set_xlim(x0 - self.step, x1 - self.step)
            self.fig.canvas.draw_idle()
            self.slider.set_val(self.ax.get_xlim()[0])

        def update(self, val):
            """Update plot when slider is moved."""
            self.ax.set_xlim(val, val + self.data_file[self.x_col].max() / 20)
            self.fig.canvas.draw_idle()

        def close(self, event):
            """Close the plot window."""
            self.stop_shift_timer()
            plt.close(self.fig)


    class QuantificationClass:
        """Class for quantifying ICP-MS data using external standard calibration."""

        def __init__(self):
            self.all_data_dict_quanti = {}
            self.quanti_sample_dict = {}
            self.quanti_sample = []
            self.LOD = {}
            self.LOD_sample = {}

        def quantification_icp(self, nbr_lines, names_list, sample_name, all_data_dict,
                               quanti_standard, standard_concentration, standard_intern_name,
                               internStand_concentration, speed_data, background_tot,
                               IntStd_background_tot, standard_blocks=None,
                               background_sd=None):
            """
            Perform quantification for all ablation lines.

            If standard_blocks is given, the standard signal is interpolated at
            the mid-time of each line (drift correction). Otherwise
            quanti_standard is used for the whole run.

            background_sd (standard deviation of the background, per element)
            is required for the LOD (3 sigma).
            """
            if background_sd is None:
                raise ValueError("background_sd is required to compute the LOD")
            for i in range(0, nbr_lines):
                line_standard = quanti_standard
                if standard_blocks:
                    line_standard = standard_at_time(
                        standard_blocks, all_data_dict[names_list[i]]['Time [Sec]'].mean()
                    )
                self.Res = MainClassQuantiMap.QuantificationClass.Quantification_ICP(
                    self, all_data_dict[names_list[i]], line_standard,
                    standard_concentration, standard_intern_name,
                    internStand_concentration, background_tot,
                    IntStd_background_tot[names_list[i]], speed_data,
                    background_sd
                )
                # Metadata: quantified data are in ppm (read by the
                # graph / map modules to label the axes)
                self.Res[0].attrs.update({
                    'unit': 'ppm',
                    'quantified': True,
                    'data_type': 'concentration',
                })
                self.all_data_dict_quanti[names_list[i] + "_quanti"] = self.Res[0]
                self.LOD[names_list[i]] = self.Res[1]

            for key in self.all_data_dict_quanti:
                for name in sample_name:
                    if name in key:
                        self.quanti_sample.append(self.all_data_dict_quanti[key])
                        self.quanti_sample_dict[key] = self.all_data_dict_quanti[key]

            for key in self.LOD:
                for name in sample_name:
                    if name in key:
                        self.LOD_sample[key] = self.LOD[key]

            np.save('quanti_sample_temporaire_ICP.npy', np.array(self.quanti_sample, dtype=object), allow_pickle=True)
            np.save('quanti_sample_dict_temporaire_ICP.npy', self.quanti_sample_dict, allow_pickle=True)
            np.save('speed_data_temporaire.npy', speed_data)

            return (self.all_data_dict_quanti, self.quanti_sample, self.quanti_sample_dict, self.LOD_sample)

        def Quantification_ICP(self, preQuantidata, preQuantiStandard, ConcentrationStandard,
                               standard_intern_name, internStand_concentration, background_tot,
                               IntStd_background_tot, speed_data, background_sd):
            """
            Calculate quantified concentrations for sample data.

            LOD (3 sigma, Longerich et al. 1996):
                LOD_i = 3 * SD_bg,i / S_i
            with S_i the internal-standard-corrected sensitivity of the line:
                S_i = (R_std,i / C_std,i) * (R_IS,line / R_IS,std)
                      * (C_IS,std / C_IS,sample)
            R_IS,line is the mean background-subtracted internal standard
            signal of the line (not its background).
            """
            preQuantiStandard = preQuantiStandard.iloc[:, 1:].mean()

            self.standard_intern_name = standard_intern_name
            R_standard = preQuantiStandard
            C_standard = ConcentrationStandard.iloc[:, 1]
            R_intern_data = (preQuantidata.loc[:, [self.standard_intern_name]])
            R_intern_standard = (preQuantiStandard.loc[[self.standard_intern_name]])
            C_intern_standard = ConcentrationStandard.loc[
                ConcentrationStandard['element'] == self.standard_intern_name
            ]
            self.internStand_concentration = internStand_concentration

            R_standard = (R_standard.to_frame()).T
            C_standard = (C_standard.to_frame()).T
            background_tot = (background_tot.to_frame()).T

            R_intern_standard = R_intern_standard.iloc[0]
            C_intern_standard = C_intern_standard.iloc[0, 1]

            S = (R_standard.values / C_standard.values) * (
                (R_intern_data.values / R_intern_standard) *
                (C_intern_standard / self.internStand_concentration)
            )

            C = pd.DataFrame(preQuantidata.values[:, 1:] / S)
            cols = R_standard.columns.tolist()
            C.columns = cols

            col_to_insert = (preQuantidata['Time [Sec]'])
            col_to_insert = col_to_insert.reset_index(drop=True)
            col_to_insert = col_to_insert * speed_data * 0.001
            col_to_insert = col_to_insert - col_to_insert.iloc[0]
            C.insert(loc=0, column="distance(mm)", value=col_to_insert)

            C = pd.DataFrame(np.nan_to_num(C.values, nan=0.0, posinf=0.0, neginf=0.0),
                             columns=C.columns, index=C.index)

            # Mean internal standard signal of this line
            R_intern_line = float(np.nanmean(R_intern_data.values))
            sd = (background_sd.to_frame()).T[cols].values
            if R_intern_line > 0:
                LOD = pd.DataFrame(
                    3 * sd *
                    (C_standard.values / R_standard.values) *
                    (R_intern_standard / C_intern_standard) *
                    (self.internStand_concentration / R_intern_line)
                )
            else:
                # No internal standard signal: sensitivity unknown
                LOD = pd.DataFrame(np.full((1, len(cols)), np.nan))
            LOD.columns = cols

            return C, LOD


    class Save_data(QWidget):
        """Dialog for user to save quantified data."""

        def __init__(self, dictionnary):
            super().__init__()
            self.dictionnary = dictionnary
            self.initUI()

        def initUI(self):
            """Display save dialog."""
            self.setWindowTitle('Save')
            self.setGeometry(300, 300, 300, 200)
            self.setStyleSheet("font: 10pt Palatino;")
            buttonReply = QMessageBox.question(
                self, 'Save',
                "Do you want to save the quantified sample data?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )

            if buttonReply == QMessageBox.Yes:
                options = QFileDialog.Options()
                options |= QFileDialog.DontUseNativeDialog
                file_path, _ = QFileDialog.getSaveFileName(
                    self, "Save As", "./", "NPY files (*.npy)", options=options
                )
                if file_path:
                    np.save(file_path, self.dictionnary)
                    self.close()
                    print("The dataframe has been saved as: ", file_path)



    class DataFrameViewer(QDialog):
        """Dialog to display a DataFrame in a table widget."""

        def __init__(self, dataframe):
            super().__init__()
            self.setWindowTitle("DataFrame Viewer")

            self.table_widget = QTableWidget(self)
            self.table_widget.setRowCount(dataframe.shape[0])
            self.table_widget.setColumnCount(dataframe.shape[1])
            self.table_widget.setHorizontalHeaderLabels(dataframe.columns)

            for i in range(dataframe.shape[0]):
                for j in range(dataframe.shape[1]):
                    item = str(dataframe.iloc[i, j])
                    self.table_widget.setItem(i, j, QTableWidgetItem(item))

            layout = QVBoxLayout()
            layout.addWidget(self.table_widget)
            self.setLayout(layout)


    class UserChoices(QWidget):
        """Main user interface window for post-processing options."""

        # Color palette by category
        ButtonStyle = '''
            QPushButton {
                background-color: green;
                color: white;
                border: 1px solid black;
                border-radius: 8px;
                padding: 12px;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: orange; }
            QPushButton:pressed { background-color: orange; }
        '''
        
        STYLE_CLOSE = '''
            QPushButton {
                background-color: #CD5C5C;
                color: white;
                border: 1px solid black;
                border-radius: 8px;
                padding: 12px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: orange; }
            QPushButton:pressed { background-color: orange; }
        '''
        GROUP_LABEL = '''
            QLabel {
                font-size: 11px;
                font-weight: bold;
                color: black;
                padding: 2px 0px;
                border-bottom: 1px solid #E0E0E0;
            }
        '''

        def __init__(self, all_data_dict, names_list, quanti_standard, nbr_lines, sample_name,
                     standard_concentration, standard_intern_name, internStand_concentration,
                     speed_data, quanti_sample_dict_brut, quanti_sample_brut, all_data_dict_quanti,
                     LOD, background_tot, IntStd_background_tot, parent=None,
                     standard_blocks=None, background_sd=None, background_info=''):
            super().__init__(parent)
            self.graph_carto = None

            self.all_data_dict = all_data_dict
            self.names_list = names_list
            self.quanti_standard = quanti_standard
            self.nbr_lines = nbr_lines
            self.sample_name = sample_name
            self.standard_concentration = standard_concentration
            self.standard_intern_name = standard_intern_name
            self.internStand_concentration = internStand_concentration
            self.speed_data = speed_data
            self.quanti_sample_dict_brut = quanti_sample_dict_brut
            self.quanti_sample_brut = quanti_sample_brut
            self.all_data_dict_quanti = all_data_dict_quanti
            self.quanti_sample_dictio = quanti_sample_dict_brut
            self.LOD = LOD
            self.background_tot = background_tot
            self.IntStd_background_tot = IntStd_background_tot
            self.standard_blocks = standard_blocks
            self.background_sd = background_sd
            self.background_info = background_info

            self._init_ui()

        def _init_ui(self):
            """Initialize the user interface."""
            self.setWindowTitle("Post-Processing")
            self.setStyleSheet("background-color: #f5f7fa;")
            self.resize(520, 380)

            screen = QDesktopWidget().screenGeometry()
            x = (screen.width() - self.width()) // 2
            y = (screen.height() - self.height()) // 2
            self.move(x, y)

            layout = QVBoxLayout(self)
            layout.setSpacing(6)
            layout.setContentsMargins(16, 16, 16, 16)

            # Title
            title = QLabel("Post-Processing Options")
            title.setStyleSheet(
                "font-size: 16px; font-weight: bold; color: #333; "
                "padding-bottom: 4px;"
            )
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)

            # Group: visualisation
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

            # Group: Data Export
            lbl_save = QLabel("DATA EXPORT")
            lbl_save.setStyleSheet(self.GROUP_LABEL)
            layout.addWidget(lbl_save)

            row_save = QHBoxLayout()
            row_save.setSpacing(8)
            btn5 = QPushButton("Save Samples")
            btn5.setToolTip("Save sample data only (Python dictionary)")
            btn5.setStyleSheet(self.ButtonStyle)
            btn5.clicked.connect(self.on_button5_clicked)
            row_save.addWidget(btn5)

            btn6 = QPushButton("Save All")
            btn6.setToolTip("Save complete data (Python dictionary)")
            btn6.setStyleSheet(self.ButtonStyle)
            btn6.clicked.connect(self.on_button6_clicked)
            row_save.addWidget(btn6)

            btn_export = QPushButton("Export Excel / CSV")
            btn_export.setToolTip(
                "Export to .xlsx (one file per sample, one sheet per line) "
                "or .csv (one file per line), with merged lines and means")
            btn_export.setStyleSheet(self.ButtonStyle)
            btn_export.clicked.connect(self.on_export_clicked)
            row_save.addWidget(btn_export)
            layout.addLayout(row_save)

            # Group: Info
            lbl_info = QLabel("INFORMATION")
            lbl_info.setStyleSheet(self.GROUP_LABEL)
            layout.addWidget(lbl_info)

            row_info = QHBoxLayout()
            row_info.setSpacing(8)
            btn7 = QPushButton("LOD Table")
            btn7.setToolTip("Display Limit of Detection table")
            btn7.setStyleSheet(self.ButtonStyle)
            btn7.clicked.connect(self.on_button7_clicked)
            row_info.addWidget(btn7)

            # Spacer to push close button down
            row_info.addStretch()
            layout.addLayout(row_info)

            # Spacer
            layout.addStretch()

            # Close button
            btn8 = QPushButton("Close")
            btn8.setStyleSheet(self.STYLE_CLOSE)
            btn8.clicked.connect(self.on_button8_clicked)
            layout.addWidget(btn8)

            # Status bar
            self.lbl_status = QLabel("Ready.")
            self.lbl_status.setStyleSheet(
                "color: #888; font-size: 11px; font-style: italic; "
                "padding-top: 4px; border-top: 1px solid #E0E0E0;"
            )
            layout.addWidget(self.lbl_status)


        def _set_status(self, msg):
            """Update the status bar."""
            self.lbl_status.setText(msg)

        def on_button1_clicked(self):
            """Display quantified data for selected element (Elemental map)."""
            self._set_status("Opening cartography viewer…")
            graph_carto = Map_plotting()
            graph_carto.show()
            graph_carto.exec_()
            self._set_status("Ready.")

        def on_button2_clicked(self):
            """Display quantified data for selected element (line plot)."""
            self._set_status("Opening line plot viewer…")
            graph_carto_image = Graph_plotting()
            graph_carto_image.show()
            graph_carto_image.exec_()
            self._set_status("Ready.")

        def on_button5_clicked(self):
            """Save sample data only."""
            self._set_status("Opening save dialog (samples)…")
            dialog = MainClassQuantiMap.Save_data(self.quanti_sample_dictio)
            dialog.show()
            self._set_status("Ready.")

        def on_button6_clicked(self):
            """Save complete data."""
            self._set_status("Opening save dialog (all data)…")
            dialog = MainClassQuantiMap.Save_data(self.all_data_dict_quanti)
            dialog.show()
            self._set_status("Ready.")

        def on_export_clicked(self):
            """Export quantified data to Excel or CSV."""
            dialog = ExportDialog(self)
            if dialog.exec_() != QDialog.Accepted:
                return
            opts = dialog.options()
            folder = QFileDialog.getExistingDirectory(self, "Export folder", "./")
            if not folder:
                return

            data = (self.all_data_dict_quanti if opts['all_lines']
                    else self.quanti_sample_dictio)
            info = {
                'unit': 'ppm',
                'internal standard element': self.standard_intern_name,
                'internal standard concentration (ppm)': self.internStand_concentration,
                'scan speed (um/s)': self.speed_data,
                'drift correction': 'yes' if self.standard_blocks else 'no',
                'background subtraction': self.background_info,
                'LOD definition': ('3 x SD of the background (pooled within gaps) '
                                   '/ IS-corrected sensitivity, mean of sample lines'),
                'export date': datetime.now().strftime('%Y-%m-%d %H:%M'),
            }
            self._set_status("Exporting…")
            try:
                files = export_quantified_data(
                    data, folder, fmt=opts['fmt'],
                    include_merged=opts['include_merged'],
                    lod=self.LOD, info=info
                )
            except Exception as err:
                QMessageBox.critical(self, "Export failed", str(err))
                self._set_status("Export failed.")
                return
            QMessageBox.information(
                self, "Export done",
                f"{len(files)} file(s) written in:\n{folder}")
            self._set_status(f"✓ {len(files)} file(s) exported.")

        def on_button7_clicked(self):
            """Display LOD table."""
            self._set_status("Displaying LOD table…")
            viewer = MainClassQuantiMap.DataFrameViewer(self.LOD)
            viewer.exec_()
            self._set_status("Ready.")

        def on_button8_clicked(self):
            """Close the application."""
            self.close()
