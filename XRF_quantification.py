# -*- coding: utf-8 -*-
"""
µEDXRF Data Processing Module (generic version)
Supports both .txt and .xlsx file formats.
Created on Mon Jun 12 14:26:48 2023
Author: louet

.txt workflow:
  - Read CSV (no header), transpose, reverse, convert to ppm if needed,
    rename, create distance.

.xlsx workflow:
  - One file per sample (e.g. 1-1_partie_1.xlsx)
  - First column = distance, remaining columns = elements (Mg, Al, Zn, …)
  - Single-line profiles only (no cartography)
  - No transposition, no reversal
  - Distance column renamed to 'distance(mm)' with optional unit conversion
  - Distances automatically normalized to start at 0

Measurement unit (both formats):
  - The unit entered by the user is taken into account:
      * concentration units (ppm, mg/kg, µg/g, %, g/kg, ‰, ppb, …) are
        converted to ppm (this replaces the former manual scale factor);
      * 'cps' is kept as is (no conversion).
  - The result is stored in df.attrs: 'unit' ('ppm' or 'cps'), 'unit_type'
    and 'unit_input' (the unit typed by the user). The plotting modules
    (XRF_graph, XRF_map) use it to label the axes
    ("Concentration (ppm)" or "Intensity (cps)").
"""

import pandas as pd
import numpy as np
import os

from PyQt5.QtWidgets import (
    QPushButton, QLabel, QWidget, QFileDialog,
    QVBoxLayout, QHBoxLayout, QDesktopWidget, QDialog,
    QLineEdit, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QRadioButton, QButtonGroup, QCheckBox, QMessageBox
)
from PyQt5.QtCore import Qt

from XRF_map import Map_plotting
from XRF_graph import Graph_plotting
from save_XRF import Save_data_XRF
from XRF_merge import add_merged_parts

_BUTTON_STYLE = '''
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
    QPushButton:hover { background-color: orange; }
    QPushButton:pressed { background-color: orange; }
'''


# Conversion factors to mm
_TO_MM = {
    "microns": 1 / 1000,
    "mm":      1,
    "cm":      10,
    "m":       1000,
}


# Conversion factors to ppm (1 ppm = 1 mg/kg = 1 µg/g).
# Keys are normalised (lower case, no spaces, 'µ' and 'μ' -> 'u').
_TO_PPM = {
    "ppm":    1,
    "mg/kg":  1,
    "ug/g":   1,
    "%":      10000,
    "wt%":    10000,
    "g/100g": 10000,
    "‰":      1000,
    "g/kg":   1000,
    "ppb":    0.001,
    "ug/kg":  0.001,
    "ng/g":   0.001,
}

# Units offered in the drop-down list of the configuration dialog
_UNIT_CHOICES = ["cps", "ppm", "mg/kg", "µg/g", "%", "g/kg", "‰",
                 "ppb", "µg/kg", "ng/g"]


def _normalize_unit(unit):
    """Return a normalised unit string used to look up conversions."""
    return (str(unit).strip().lower().replace(" ", "")
            .replace("µ", "u").replace("μ", "u"))


def unit_to_ppm_factor(unit):
    """
    Return the factor converting ``unit`` to ppm.

    Returns
    -------
    float or None
        1.0 for 'cps' (counts are never converted), the multiplicative
        factor for a known concentration unit, None if the unit is unknown.
    """
    key = _normalize_unit(unit)
    if key == "cps":
        return 1.0
    return _TO_PPM.get(key)


def _normalize_distances_to_zero(df):
    """
    Shift the 'distance(mm)' column so that it starts at 0.
    The first distance value is subtracted from the whole column.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'distance(mm)' column
    
    Returns
    -------
    pd.DataFrame
        Modified copy, with distances starting at 0
    """
    df = df.copy()
    if 'distance(mm)' in df.columns and len(df) > 0:
        first_distance = df['distance(mm)'].iloc[0]
        df['distance(mm)'] = df['distance(mm)'] - first_distance
    return df


class XRFData(QDialog):
    """
    Main dialog for µEDXRF quantified data import and processing.

    Workflow:
      1. Show a configuration dialog (format, unit, step, separators…).
      2. Open a file selection dialog for one or more files.
      3. For each file: read, transform, insert distance column.
      4. For .txt cartography files: compute 'Mean' column.
      5. Save the dictionary of DataFrames to a temporary .npy file.
      6. Show the UserChoicesXRF action menu.

    Attributes
    ----------
    config : ConfigWindow
        The configuration dialog with all import parameters.
    data_XRF_quanti : dict[str, pd.DataFrame]
        Dictionary mapping filenames (without extension) to their
        transformed DataFrames.
    UserChoices : UserChoicesXRF
        The action menu dialog shown after data import.
    """

    def __init__(self):
        super().__init__()

        # Step 1: configuration dialog
        self.config = self.ConfigWindow()
        if self.config.exec_() == QDialog.Rejected:
            return

        # Step 2: select and transform data files
        self.data_XRF_quanti = self.data_selection_2()
        if not self.data_XRF_quanti:
            return

        # Step 3: 'Mean' column for .txt cartography files only
        # (Excel files are always single-line profiles → no Mean)
        for key, df in self.data_XRF_quanti.items():
            is_txt_carto = (
                df.attrs.get('file_format') == 'txt'
                and key.count('_') >= 1
            )
            if is_txt_carto:
                data_cols = [
                    c for c in df.columns
                    if c not in ('distance(mm)', 'Mean')
                ]
                n = len(data_cols)
                mid = n // 2
                # Up to 20 central lines (all lines if fewer than 20);
                # max(0, ...) avoids a negative start index, which would
                # silently select lines from the end of the list.
                mean_column = df[
                    data_cols[max(0, mid - 10):mid + 10]
                ].mean(axis=1)
                df.insert(1, 'Mean', mean_column)

        # Step 4: persist to a temporary .npy file
        np.save(
            'quanti_sample_temporaire_XRF.npy',
            self.data_XRF_quanti,
            allow_pickle=True
        )

        # Step 5: show the user action menu
        self.UserChoices = self.UserChoicesXRF()
        self.UserChoices.show()

    # Nested dialog: configuration 
    class ConfigWindow(QDialog):
        """
        Configuration dialog collecting all import parameters.

        Two groups of format-specific parameters are shown:
          - TXT:   decimal separator, column separator, distance step,
                   scale factor to ppm (automatic, from the unit).
          - Excel: name of the distance column, its unit in the file,
                   option to convert to mm.

        Common to both:
          - Measurement unit label (e.g. 'cps', 'mg/kg').

        Attributes
        ----------
        file_format : str       – 'txt' or 'excel'
             : str              – measurement unit string
        step : float            – distance step in mm (txt only)
        decimal_sep : str       – decimal separator (txt only)
        column_sep : str        – column separator (txt only)
             : float    – multiplication factor (txt cartography only)
        distance_col : str      – name of the distance column in Excel
        distance_unit : str     – unit of the Excel distance column
        convert_to_mm : bool    – whether to convert distance to mm (Excel)
        """

        def __init__(self):
            super().__init__()
            self.setWindowTitle("XRF Data – Import Configuration")
            self.setStyleSheet("background-color: #f5f7fa;")
            self.setGeometry(200, 200, 520, 560)

            # Defaults
            self.file_format   = "txt"
            self.unit          = "cps"
            self.unit_type     = "cps"   # 'cps' or 'ppm' (after conversion)
            self.step          = 0.040
            self.decimal_sep   = ","
            self.column_sep    = ";"
            self.scale_factor  = 1.0     # factor to ppm (1 for cps)
            self.distance_col  = "distance (mm)"
            self.distance_unit = "mm"
            self.convert_to_mm = True

            self._build_ui()

        def _build_ui(self):
            layout = QVBoxLayout(self)

            # Header label
            header = QLabel(
                "<b>XRF Data Processing</b><br>"
                "<span style='font-size: 13px; font-weight: normal;'>"
                "(Configure the XRF data import parameters below.)"
                "</span>"
            )
            header.setTextFormat(Qt.RichText)
            header.setStyleSheet("font-size: 18px; color: black;")
            header.setAlignment(Qt.AlignCenter)
            layout.addWidget(header)

            # File format 
            fmt_group = QGroupBox("File format")
            fmt_layout = QHBoxLayout()
            self.rb_txt   = QRadioButton(".txt")
            self.rb_excel = QRadioButton(".xlsx / .xls")
            self.rb_txt.setChecked(True)
            btn_group = QButtonGroup(self)
            btn_group.addButton(self.rb_txt)
            btn_group.addButton(self.rb_excel)
            self.rb_txt.toggled.connect(self._on_format_changed)
            fmt_layout.addWidget(self.rb_txt)
            fmt_layout.addWidget(self.rb_excel)
            fmt_group.setLayout(fmt_layout)
            layout.addWidget(fmt_group)

            #  Common: measurement unit 
            common_group = QGroupBox("Common parameters")
            common_form  = QFormLayout()
            self.unit_input = QComboBox()
            self.unit_input.setEditable(True)
            self.unit_input.addItems(_UNIT_CHOICES)
            self.unit_input.setCurrentText("cps")
            self.unit_input.currentTextChanged.connect(self._on_unit_changed)
            common_form.addRow("Measurement unit of the files:",
                               self.unit_input)

            self.unit_info_label = QLabel("")
            self.unit_info_label.setWordWrap(True)
            self.unit_info_label.setStyleSheet("color: #555; font-size: 11px;")
            common_form.addRow("", self.unit_info_label)
            common_group.setLayout(common_form)
            layout.addWidget(common_group)

            # TXT-specific 
            self.txt_group = QGroupBox("TXT parameters")
            txt_form = QFormLayout()

            self.step_input = QDoubleSpinBox()
            self.step_input.setRange(0.0, 10000.0)
            self.step_input.setDecimals(4)
            self.step_input.setSingleStep(0.001)
            self.step_input.setValue(0.040)
            self.step_input.setSuffix(" mm")
            txt_form.addRow("Distance step:", self.step_input)

            # Scale factor: now derived automatically from the unit
            # (conversion to ppm), shown here for information only.
            self.scale_input = QDoubleSpinBox()
            self.scale_input.setRange(0.0, 1e12)
            self.scale_input.setDecimals(6)
            self.scale_input.setValue(1)
            self.scale_input.setReadOnly(True)
            self.scale_input.setButtonSymbols(QDoubleSpinBox.NoButtons)
            txt_form.addRow("Scale factor to ppm (automatic):",
                            self.scale_input)

            self.decimal_input = QComboBox()
            self.decimal_input.addItems([",", "."])
            txt_form.addRow("Decimal separator:", self.decimal_input)

            self.column_input = QComboBox()
            self.column_input.addItems([";", "\t", ","])
            txt_form.addRow("Column separator:", self.column_input)

            self.txt_group.setLayout(txt_form)
            layout.addWidget(self.txt_group)

            # Excel-specific 
            self.excel_group = QGroupBox("Excel parameters")
            excel_form = QFormLayout()

            self.distance_col_input = QLineEdit("distance (mm)")

            self.distance_unit_input = QComboBox()
            self.distance_unit_input.addItems(["mm", "microns", "cm", "m"])

            self.convert_mm_checkbox = QCheckBox("Convert distance to mm")
            self.convert_mm_checkbox.setChecked(True)
            excel_form.addRow("", self.convert_mm_checkbox)

            self.excel_group.setLayout(excel_form)
            self.excel_group.setEnabled(False)
            layout.addWidget(self.excel_group)

            #  Buttons 
            btn_layout = QHBoxLayout()
            ok_btn = QPushButton("OK")
            ok_btn.setStyleSheet(_BUTTON_STYLE)
            ok_btn.setFixedHeight(60)
            ok_btn.clicked.connect(self._on_ok)
            cancel_btn = QPushButton("Cancel")
            cancel_btn.setStyleSheet(STYLE_CLOSE)
            cancel_btn.setFixedHeight(60)
            cancel_btn.clicked.connect(self.reject)
            btn_layout.addWidget(ok_btn)
            btn_layout.addWidget(cancel_btn)
            layout.addLayout(btn_layout)

            # Initialise the unit info text / displayed factor
            self._on_unit_changed(self.unit_input.currentText())

        def _on_format_changed(self):
            is_txt = self.rb_txt.isChecked()
            self.txt_group.setEnabled(is_txt)
            self.excel_group.setEnabled(not is_txt)

        def _on_unit_changed(self, text):
            """Update the info label and the displayed factor to ppm."""
            factor = unit_to_ppm_factor(text)
            if factor is None:
                self.unit_info_label.setText(
                    "Unknown unit: choose cps, ppm, %, mg/kg, µg/g, g/kg, "
                    "ppb…"
                )
                self.scale_input.setValue(1)
            elif _normalize_unit(text) == "cps":
                self.unit_info_label.setText(
                    "Counts: values are kept as is (intensity, cps)."
                )
                self.scale_input.setValue(1)
            else:
                self.unit_info_label.setText(
                    f"Values will be converted to ppm (× {factor:g})."
                )
                self.scale_input.setValue(factor)

        def _on_ok(self):
            self.file_format   = "txt" if self.rb_txt.isChecked() else "excel"
            self.unit          = self.unit_input.currentText().strip() or "cps"

            # Unit -> factor to ppm (1 for cps). Refuse unknown units.
            factor = unit_to_ppm_factor(self.unit)
            if factor is None:
                QMessageBox.warning(
                    self, "Unknown unit",
                    f"The unit '{self.unit}' is not recognised.\n"
                    "Use cps, ppm, %, mg/kg, µg/g, g/kg, ‰, ppb, µg/kg "
                    "or ng/g."
                )
                return
            self.unit_type     = ("cps" if _normalize_unit(self.unit) == "cps"
                                  else "ppm")
            self.scale_factor  = factor
            self.step          = self.step_input.value()
            self.decimal_sep   = self.decimal_input.currentText()
            self.column_sep    = self.column_input.currentText()
            self.distance_col  = self.distance_col_input.text().strip()
            self.distance_unit = self.distance_unit_input.currentText()
            self.convert_to_mm = self.convert_mm_checkbox.isChecked()
            self.accept()

    #  Data selection and transformation 
    def data_selection_2(self):
        """
        Open a file dialog and build a dictionary of transformed DataFrames.

        Dispatches to _read_txt() or _read_excel() based on config.

        Returns
        -------
        dict[str, pd.DataFrame]
            Mapping of filename (without extension) to transformed DataFrame.
        """
        cfg  = self.config
        root = QWidget()
        root.hide()

        file_filter = (
            "Text file (*.txt)"
            if cfg.file_format == "txt"
            else "Excel file (*.xlsx *.xls)"
        )

        file_paths, _ = QFileDialog.getOpenFileNames(
            root,
            "Select the quantified EDXRF sample data files",
            "",
            file_filter
        )

        result = {}
        for file_path in file_paths:
            name_file = os.path.basename(file_path)
            name_key  = os.path.splitext(name_file)[0]

            if cfg.file_format == "txt":
                df = self._read_txt(file_path, cfg)
            else:
                df = self._read_excel(file_path, cfg)

            # Store import metadata in DataFrame attributes
            # 'unit_type' drives the plot axis labels:
            #   'ppm' -> "Concentration (ppm)", 'cps' -> "Intensity (cps)"
            # 'unit' is the unit of the stored values (ppm after conversion).
            df.attrs['unit']        = 'cps' if cfg.unit_type == 'cps' else 'ppm'
            df.attrs['unit_type']   = cfg.unit_type
            df.attrs['unit_input']  = cfg.unit
            df.attrs['file_format'] = cfg.file_format
            df.attrs['source_file'] = name_file

            result[name_key] = df

        return result

    #  .txt reader 
    def _read_txt(self, file_path, cfg):
        """
        Read and transform a .txt file.

        Steps:
          1. Read CSV with user-specified separators (no header).
          2. Transpose and reverse column order.
          3. If cartography ('_' in name): multiply all values by scale_factor,
             rename columns to 'line_1', 'line_2', …
          4. Single-line files: rename 'line_1' to 'Mean'.
          5. Insert 'distance(mm)' at position 0 using user-specified step.
        """
        name_file      = os.path.basename(file_path)
        is_cartography = name_file.count('_') >= 1

        df = pd.read_csv(
            file_path,
            sep=cfg.column_sep,
            decimal=cfg.decimal_sep,
            index_col=False,
            header=None
        )

        # Transpose and reverse column order
        df = df.transpose()
        df = df.reindex(columns=list(df.columns[::-1]))

        # Convert to ppm according to the unit entered by the user
        # (factor is 1 for ppm and for cps, which is never converted)
        if cfg.scale_factor != 1.0:
            df = df * cfg.scale_factor

        # Rename columns
        df = df.rename(columns={
            old: f'line_{i + 1}'
            for i, old in enumerate(df.columns)
        })

        # Single-line: use 'Mean' instead of 'line_1'
        if not is_cartography:
            df = df.rename(columns={'line_1': 'Mean'})

        # Insert distance column
        n_rows   = len(df)
        distance = [i * cfg.step for i in range(n_rows)]
        df.insert(0, 'distance(mm)', distance)

        df.attrs['step']           = cfg.step
        df.attrs['is_cartography'] = is_cartography
        return df

    #  .xlsx reader 
    def _read_excel(self, file_path, cfg):
        """
        Read a .xlsx file and normalize it to match the .txt single-line
        DataFrame structure:
          - distance(mm) as first column
          - line_1, line_2, … for each element column
          # - Mean column (mean of all element columns)
          # - element names preserved in df.attrs['elements']
          - distances normalized to start at 0
        """
        df = pd.read_excel(file_path, header=0, engine="openpyxl")
    
        # Find and normalize the distance column 
        def normalize(s):
            return str(s).strip().lower().replace(" ", "")
    
        target     = normalize(cfg.distance_col)
        matched_col = next(
            (c for c in df.columns if normalize(c) == target),
            None
        )
    
        if matched_col is not None:
            df = df.rename(columns={matched_col: 'distance(mm)'})
            if cfg.convert_to_mm:
                factor = _TO_MM.get(cfg.distance_unit, 1.0)
                if factor != 1.0:
                    df['distance(mm)'] = df['distance(mm)'] * factor
        else:
            # Fallback: build distance column from step
            df.insert(0, 'distance(mm)', [i * cfg.step for i in range(len(df))])
    
        # Convert measured values to ppm according to the unit entered
        # (factor is 1 for ppm and for cps, which is never converted)
        if cfg.scale_factor != 1.0:
            value_cols = [
                c for c in df.select_dtypes(include='number').columns
                if c != 'distance(mm)'
            ]
            df[value_cols] = df[value_cols] * cfg.scale_factor

        # Normalize distances to start at 0
        df = _normalize_distances_to_zero(df)
        
        #  7. Ensure distance is first 
        cols = list(df.columns)
        if cols[0] != 'distance(mm)':
            cols.remove('distance(mm)')
            df = df[['distance(mm)'] + cols]
    
        # Store metadata 
        df.attrs['step']           = cfg.step
        df.attrs['is_cartography'] = False
        # Element list used by XRF_graph (column name -> element name)
        df.attrs['elements'] = {
            c: str(c) for c in df.columns if c != 'distance(mm)'
        }

        return df

    #  Nested dialog: user action menu 
    class UserChoicesXRF(QDialog):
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

        def __init__(self):
            super().__init__()
            self.XrfMap = None
            self.initUI()

        def initUI(self):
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

            # Group: Visualization
            lbl_viz = QLabel("VISUALISATION")
            lbl_viz.setStyleSheet(self.GROUP_LABEL)
            layout.addWidget(lbl_viz)

            row_viz = QHBoxLayout()
            row_viz.setSpacing(8)
            btn1 = QPushButton("Elemental map")
            btn1.setToolTip("Display quantified data for chosen element (cartography)")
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
            btn3 = QPushButton("Save data")
            btn3.setToolTip("Save data (Python dictionary)")
            btn3.setStyleSheet(self.ButtonStyle)
            btn3.clicked.connect(self.on_button3_clicked)
            row_save.addWidget(btn3)
            layout.addLayout(row_save)

            # Spacer
            layout.addStretch()

            # Close button
            btn4 = QPushButton("Close")
            btn4.setStyleSheet(self.STYLE_CLOSE)
            btn4.clicked.connect(self.on_button4_clicked)
            layout.addWidget(btn4)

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
            # Cartography needs several scan lines (line_1, line_2, …):
            # Excel files only hold a single-line profile per sample.
            data = np.load('quanti_sample_temporaire_XRF.npy',
                           allow_pickle=True).item()
            if data and all(df.attrs.get('file_format') == 'excel'
                            for df in data.values()):
                QMessageBox.information(
                    self, "Cartography unavailable",
                    "Cartography is not available for Excel data: these "
                    "files contain a single-line profile per sample.\n"
                    "Use 'Line Plot' instead."
                )
                return
            w = Map_plotting()
            w.show()
            w.exec_()

        def on_button2_clicked(self):
            w = Graph_plotting()
            w.show()
            w.exec_()

        def on_button3_clicked(self):
            # Multi-part cores are merged here (shared XRF_merge module,
            # same stitching as LA-ICP-MS), then handed to the save dialog
            data = np.load('quanti_sample_temporaire_XRF.npy',
                           allow_pickle=True).item()
            self.save_window = Save_data_XRF(add_merged_parts(data))
            self.save_window.show()

        def on_button4_clicked(self):   
            self.result = 7
            self.close()