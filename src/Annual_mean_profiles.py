# -*- coding: utf-8 -*-
"""
annual mean profiles — Visualisation & Export Module
Created on Tue Apr  7 16:41:13 2026
Author: louet

Description:
    This module computes mean chemical-element concentrations or intensities per year
    for dendrochronology samples analysed by µXRF or LA-ICP-MS.

    The workflow is as follows:
      1. Load pre-averaged data dictionaries from temporary .npy files
         (one for XRF, one for LA-ICP-MS).
      2. Detect merged/fused sample variants and keep only those when
         they exist (suffixes "_merged" or "_fusion").
      3. For each sample, load the corresponding dating Excel file
         (matching sample name + orientation: north/south/east/west).
      4. Assign a calendar year to each distance row using the dating
         DataFrame, then compute the annual mean profiles.
      5. Present a dialog where the user selects a chemical element and
         one or more samples, then either plots the result or exports
         it to Excel.

    Interactive matplotlib plot features:
      - Normalisation toggle (min-max scaling)
      - Log scale toggle (log10)
      - Zone colour mode (colour by sample zone number)
      - Sapwood/heartwood limit markers (star)

    A custom MultiSelectComboBox widget is also defined for multi-sample
    selection in the PyQt5 dialog.
"""


import numpy as np
import pandas as pd
import glob
import os
import re
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.lines import Line2D

from pathlib import Path
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QListView, QWidget, QFileDialog, QMessageBox
)
from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtCore import Qt

from units import get_unit, unit_suffix, technique_of
from LAICPMS_merge import boundary_year

#Style sheets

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

_BUTTON_STYLE_CLOSE = '''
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
    }
'''

_COMBO_BOX_STYLE = '''
    QComboBox, QListView {
        background-color: white;
        color: black;
        border: 1px solid black;
        border-radius: 10px;
    }
    QComboBox:hover {
        background-color: orange;
    }
'''


# Markers used to distinguish sample parts in the plot
_MARKERS = ['o', 's', '^', 'D', 'v', 'P']

# Regex to detect orientation keywords (French or English) in sample names
_ORIENTATION_RE = re.compile(
    r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
    re.IGNORECASE
)


class MultiSelectComboBox(QWidget):
    """
    A custom combo box widget allowing multiple item selection via checkboxes.

    Each item is rendered as a checkable QStandardItem inside a QListView.
    The user can tick/untick any number of items.

    Attributes
    ----------
    model : QStandardItemModel
        The underlying item model holding checkable items.
    list_view : QListView
        The view displaying the model items.

    Methods
    -------
    get_selected_items():
        Return a list of text labels for all checked items.
    """

    def __init__(self, items):
        """
        Initialise the multi-select combo box with a list of item labels.

        Parameters
        ----------
        items : list[str]
            The labels to display as checkable items.
        """
        super().__init__()

        self.model = QStandardItemModel()
        for item_text in items:
            item = QStandardItem(item_text)
            item.setCheckable(True)
            self.model.appendRow(item)

        self.list_view = QListView()
        self.list_view.setModel(self.model)

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_view)

    def get_selected_items(self):
        """
        Return the text labels of all checked items.

        Returns
        -------
        list[str]
            List of text labels for items whose checkbox is checked.
        """
        return [
            self.model.item(row).text()
            for row in range(self.model.rowCount())
            if self.model.item(row).checkState() == Qt.Checked
        ]

class AnnualMeanProfiles(QDialog):
    """
    Dialog for computing and visualising annual mean profiless per year.

    Loads XRF and/or LA-ICP-MS averaged data, matches each sample with
    its dating file, assigns years to distance rows, computes mean
    concentrations or intensities per year, and provides interactive plotting and
    Excel export.

    Attributes
    ----------
    list_parametre : str
        The data type to process ("XRF", "LA-ICP-MS", or both).
    sample_moy_XRF : dict[str, pd.DataFrame]
        Mean-per-year DataFrames for XRF samples.
    sample_moy_LAICPMS : dict[str, pd.DataFrame]
        Mean-per-year DataFrames for LA-ICP-MS samples.
    limits : dict[str, float]
        Sapwood/heartwood boundary (year) per sample.
    element_names : list[str]
        Chemical element names with a technique suffix (e.g. "Fe_XRF").
    samples_list : list[str]
        Sorted list of all available sample names.
    combo_line : QComboBox
        Dropdown for selecting the chemical element.
    multi_select : MultiSelectComboBox
        Multi-select widget for choosing samples.
    plot_button : QPushButton
        Button to launch the matplotlib graph.
    export_button : QPushButton
        Button to export data to Excel.
    select_all_button : QPushButton
        Button to toggle all sample checkboxes.
    is_normalized : bool
        Whether the plotted data is min-max normalised.
    is_log : bool
        Whether the plotted data uses log10 scale.
    show_limits : bool
        Whether sapwood/heartwood limit markers are shown.
    use_zone_style : bool
        Whether curves are coloured by sample zone number.

    Methods
    -------
    load_dating(sample):
        Load the dating Excel file for a given sample name.
    get_merged_samples(file):
        Return a dictionary keeping only merged/fused samples when they exist.
    select_all_samples():
        Toggle all sample checkboxes on or off.
    sort_key(k):
        Return a numeric sort key extracted from a sample name string.
    get_zone(name):
        Extract the zone number (first integer) from a sample name.
    get_part(name):
        Extract the part number (second integer) from a sample name.
    export_excel():
        Export the selected sample data to an Excel file.
    plot_graph():
        Plot annual mean profiless per year with interactive toggle buttons.
    """

    # Class-level regex: captures the merge/fusion marker and any trailing
    # suffix (e.g. orientation) so it can be reattached to the base name.
    # Group 1 = suffix after the marker (e.g. "Est", "Ouest", or "")
    _MERGE_RE = re.compile(
        r'_(?:merge[d]?|fusion)_?(.*)$', re.IGNORECASE
    )

    # Initialization

    def __init__(self, parameter_list):
        """
        Initialise the dialog, load data, compute yearly means, and build UI.

        Parameters
        ----------
        parameter_list : str or list[str]
            The data type(s) to process: "XRF", "LA-ICP-MS", or both.
        """
        super().__init__()
        self.list_parametre = parameter_list

        #Result dictionaries
        self.sample_moy_XRF = {}
        self.sample_moy_LAICPMS = {}

        #Load sapwood/heartwood limits if available
        limits_path = Path("dict_sapwood_heartwood_boundary.npy")
        if limits_path.exists():
            self.limits = np.load(
                str(limits_path), allow_pickle=True
            ).tolist()
        else:
            self.limits = {}
        # Normalise all keys to lowercase for case-insensitive matching
        self.limits = {str(k).lower(): v for k, v in self.limits.items()}

        #Load and process XRF data
        if "XRF" in self.list_parametre:
            raw = np.load('XRF_dict_temp.npy', allow_pickle=True).tolist()
            self.sample_moy_XRF = self._process_dataset(raw)

        #Load and process LA-ICP-MS data
        if "LA-ICP-MS" in self.list_parametre:
            raw = np.load('LAICPMS_dict_temp.npy', allow_pickle=True).tolist()
            self.sample_moy_LAICPMS = self._process_dataset(raw)

        #Sort dictionaries by sample name
        self.sample_moy_XRF = self._sort_dict(self.sample_moy_XRF)
        self.sample_moy_LAICPMS = self._sort_dict(self.sample_moy_LAICPMS)

        #Collect element names and sample lists
        self.element_names = []
        self.samples_list = []

        if self.sample_moy_XRF:
            # Use the first sample's columns as the element list
            self.element_names_XRF = list(
                next(iter(self.sample_moy_XRF.values())).columns
            )
            self.samples_list.extend(
                f"{spl}_XRF" for spl in self.sample_moy_XRF
            )
            self.element_names.extend(
                f"{elt}_XRF" for elt in self.element_names_XRF
            )

        if self.sample_moy_LAICPMS:
            # Use the first sample's columns as the element list
            self.element_names_laser = list(
                next(iter(self.sample_moy_LAICPMS.values())).columns
            )
            self.samples_list.extend(
                f"{spl}_LA-ICP-MS" for spl in self.sample_moy_LAICPMS
            )
            self.element_names.extend(
                f"{elt}_LA-ICP-MS" for elt in self.element_names_laser
            )

        #Build UI
        self._build_ui()


    def _process_dataset(self, raw_dict):
        """
        Filter merged samples, assign years, and compute mean per year.

        This is the central processing pipeline shared by both XRF and
        LA-ICP-MS data.

        Steps:
          1. Filter merged/fused samples (keep merged over non-merged).
          2. For each sample, load its dating Excel file.
          3. Assign a calendar year to each distance row using
             vectorised np.searchsorted.
          4. Drop rows without a valid year.
          5. Group by year and compute the annual mean profiles.

        Parameters
        ----------
        raw_dict : dict[str, dict]
            Raw averaged data keyed by sample name. Each value is a
            dict containing a "Mean" key with a DataFrame that has a
            "distance(mm)" column and element concentration columns.

        Returns
        -------
        dict[str, pd.DataFrame]
            Mean-per-year DataFrames keyed by sample name. The index
            is the year, columns are chemical elements.
        """
        # Step 1: keep only merged/fused variants when they exist
        merged = self.get_merged_samples(raw_dict)
        result = {}
        

        for spl in merged:
            # Step 2: load dating for this sample
            dating_df = self.load_dating(spl)
            if dating_df.empty:
                continue

            # Sort dating by ascending distance for searchsorted
            dating_df = dating_df.sort_values("Distance").reset_index(drop=True)
            
            key_options = ["Mean", "mean", "Moyenne", "moyenne"]
            old_key = next((k for k in key_options if k in merged[spl].keys()), None)
            
            # Rename dict key
            merged[spl]["Mean"] = merged[spl].pop(old_key)
            
            #Retrieve the mean-concentration DataFrame
            df = merged[spl]["Mean"].copy()

            # Step 3: vectorised year assignment via np.searchsorted
            # searchsorted returns the index of the first element in
            # distances that is >= each sample distance. This replaces
            # the original O(n*m) Python loop with O(m log n) in C.
            distances = dating_df["Distance"].values
            years = dating_df["Year"].values
            sample_distances = df["distance(mm)"].values

            idx = np.searchsorted(distances, sample_distances, side="left")
            # Clamp: distances beyond the dating range → NaN (no year)
            valid = idx < len(distances)
            df["Year"] = np.nan
            df.loc[valid, "Year"] = years[idx[valid]]

            # Step 4: drop rows without a valid year
            df = df.dropna(subset=["Year"])

            # Step 5: compute the mean per year
            df_year = df.drop(columns=["distance(mm)"], errors="ignore")
            result[spl] = df_year.groupby("Year").mean()

        return result

    def _sort_dict(self, d):
        """
        Sort a dictionary by the numeric sort key of its keys.

        Parameters
        ----------
        d : dict[str, pd.DataFrame]
            The dictionary to sort.

        Returns
        -------
        dict[str, pd.DataFrame]
            A new dict with keys sorted by sort_key().
        """
        return {k: d[k] for k in sorted(d, key=self.sort_key)}


    def get_base_and_suffix(self, name):
        """
        If name contains a fusion/merge marker, return (base_name, result_key).
        Otherwise return (None, None).

        - base_name: everything preceding the marker (for comparison with
          non-merged variants)  
        - result_key: the key under which to store the entry in the final dictionary.
          If there is a suffix after the marker, it is reattached to the base name.

        Examples
        --------
        "sample_merged"       → ("sample",   "sample")
        "sample_fusion"       → ("sample",   "sample")
        "1-6_fusion_Est"      → ("1-6",      "1-6_Est")
        "1-6_merge_Ouest"     → ("1-6",      "1-6_Ouest")
        "sample_merge_extra"  → ("sample",   "sample_extra")
        "sample"              → (None,       None)
        """
        match = self._MERGE_RE.search(name)
        if not match:
            return None, None
        base = name[:match.start()]
        suffix = match.group(1).strip()
        result_key = f"{base}_{suffix}" if suffix else base
        return base, result_key

    def get_merged_samples(self, file):
        """
        Return a dictionary keeping only merged/fused samples when they exist.

        A sample is considered "merged" if its name contains '_merge',
        '_merged', or '_fusion' anywhere. The merged version is kept and the
        non-merged variant is discarded.

        When multiple merged entries share the same base name but differ by
        orientation (e.g. "1-6_fusion_Est" and "1-6_fusion_Ouest"), both are
        kept under their respective keys ("1-6_Est", "1-6_Ouest").

        Parameters
        ----------
        file : dict[str, dict]
            The input dictionary mapping sample names to their line data.

        Returns
        -------
        dict[str, dict]
            Filtered dictionary with merged samples taking priority.
        """
        # 1. Collect all base names that have a merged/fusion variant
        names_with_merge = set()
        for name in file:
            base, _ = self.get_base_and_suffix(name)
            if base is not None:
                names_with_merge.add(base)

        # 2. Build the result dict
        merged_dict = {}
        for name, lines_dict in file.items():
            base, result_key = self.get_base_and_suffix(name)

            if base is not None:
                # Merged/fusion entry → store under result_key
                merged_dict[result_key] = lines_dict
            else:
                # Not a merged entry → keep only if no merge variant exists
                if name not in names_with_merge:
                    # Also check if the part-base has a merge variant
                    part_base = re.split(r'_part(?:ie)?_', name)[0]
                    if part_base not in names_with_merge:
                        merged_dict[name] = lines_dict

        return merged_dict

    def load_dating(self, sample):
        """
        Load the dating Excel file matching the given sample name.

        The method first attempts to detect an orientation keyword
        (north, south, east, west — in French or English) inside the
        sample name. It then searches the dating folder (whose path
        is stored in "path_folder_dating.npy") for an Excel file
        matching both the sample name and the orientation. If no
        orientation-specific file is found, it falls back to a
        sample-only search.

        Parameters
        ----------
        sample : str
            The sample/line name (e.g. "9-1_North").

        Returns
        -------
        pd.DataFrame
            A two-column DataFrame with columns ["Year", "Distance"].
            Returns an empty DataFrame if no dating file is found.
        """
        #Detect orientation from the sample name
        match_orientation = _ORIENTATION_RE.search(sample)
        orientation = (
            match_orientation.group(1).capitalize()
            if match_orientation else None
        )

        #Load dating file if it exists
        try:
            folder = np.load(
                "path_folder_dating.npy", allow_pickle=True
            ).tolist()

            # Build search patterns: try orientation-specific first,
            # then fall back to sample-only
            patterns = []
            if orientation:
                patterns.append(f"*{sample}*{orientation}*.xls*")
            patterns.append(f"*{sample}*.xls*")

            files = []
            for pattern in patterns:
                files = glob.glob(os.path.join(folder, pattern))
                if files:
                    break

            if not files:
                return pd.DataFrame()

            df = pd.read_excel(files[0])
            df = df.iloc[:, :2]
            df.columns = ["Year", "Distance"]

        except (FileNotFoundError, OSError, IndexError):
            # No dating path file found, or no matching Excel file
            # — proceed without dating
            return pd.DataFrame()

        return df


    def _build_ui(self):
        """Create widgets, apply styles, and assemble the dialog layout."""
        #Widgets
        self.combo_line = QComboBox()
        self.combo_line.addItems(self.element_names)
        self.combo_line.setStyleSheet(_COMBO_BOX_STYLE)

        self.multi_select = MultiSelectComboBox(self.samples_list)
        self.multi_select.setStyleSheet(_LIST_VIEW_STYLE)

        self.plot_button = QPushButton("Plot graph")
        self.export_button = QPushButton("Export Excel")
        self.select_all_button = QPushButton("Select all")

        #Labels
        label1 = QLabel("Select chemical element")
        label1.setStyleSheet("font-size: 10pt")

        label2 = QLabel("Select sample(s)")
        label2.setStyleSheet("font-size: 10pt")

        #Apply styles and fix sizes for all buttons
        for btn in (self.plot_button, self.export_button, self.select_all_button):
            btn.setStyleSheet(_BUTTON_STYLE)
            btn.setFixedSize(200, 80)

        #Layout
        layout = QVBoxLayout()
        layout.addWidget(label1)
        layout.addWidget(self.combo_line)
        layout.addWidget(label2)
        layout.addWidget(self.multi_select)

        btn_width, btn_spacing = 200, 20
        button_layout = QHBoxLayout()
        button_layout.setSpacing(btn_spacing)
        button_layout.addStretch()
        button_layout.addWidget(self.plot_button)
        button_layout.addWidget(self.export_button)
        button_layout.addWidget(self.select_all_button)
        button_layout.addStretch()

        layout.addLayout(button_layout)

        #Close button (same total width as the three buttons, centred)
        self.close_button = QPushButton("Close")
        self.close_button.setStyleSheet(_BUTTON_STYLE_CLOSE)
        self.close_button.setFixedSize(3 * btn_width + 2 * btn_spacing, 50)
        layout.addWidget(self.close_button, alignment=Qt.AlignHCenter)

        self.setLayout(layout)
        
        self.setWindowTitle("Annual mean profiles profile(s)")
        self.resize(700, 700)


        #Signal connections
        self.plot_button.clicked.connect(self.plot_graph)
        self.export_button.clicked.connect(self.export_excel)
        self.select_all_button.clicked.connect(self.select_all_samples)
        self.close_button.clicked.connect(self.close)



    def select_all_samples(self):
        """Toggle all sample checkboxes: check all if unchecked, uncheck all if checked."""
        model = self.multi_select.model
        all_checked = all(
            model.item(row).checkState() == Qt.Checked
            for row in range(model.rowCount())
        )
        new_state = Qt.Unchecked if all_checked else Qt.Checked

        for row in range(model.rowCount()):
            model.item(row).setCheckState(new_state)



    def sort_key(self ,k):
        """
        Return a numeric sort key extracted from a sample name string.

        """
        return tuple(int(x) for x in re.findall(r'\d+', k))

    def get_zone(self, name):
        """
        Extract the zone number (first integer) from a sample name.

        """
        nums = re.findall(r'\d+', name)
        return int(nums[0]) if nums else 0


    def get_part(self, name):
        """
        Extract the part number (second integer) from a sample name.

        """
        nums = re.findall(r'\d+', name)
        return int(nums[1]) if len(nums) > 1 else 0


    def _parse_element(self, element):
        """
        Split "Fe_XRF" or "Fe_LA-ICP-MS" into (elt, indice).

        Uses rsplit to handle element names containing underscores
        (e.g. "Ca_K_LA-ICP-MS" → ("Ca_K", "LA-ICP-MS")).
        
        """
        elt, indice = element.rsplit("_", 1)
        return elt, indice

    def _get_data_source(self, spl):
        """ 
        Return the data dictionary for the given technique. 
        
        """
        ID = spl[0].rsplit("_", 1)[1]
        if ID == "XRF":
            return self.sample_moy_XRF
        else:
            return self.sample_moy_LAICPMS

    

    def export_excel(self):
        """
        Export the selected samples' annual mean profiless to an Excel file.

        Prompts the user for a save location, then writes a DataFrame
        whose columns are the selected sample names and whose rows are
        the unique years across all selected samples. Missing values
        (years not present in a sample) are written as NaN.
        """
        selected_items = self.multi_select.get_selected_items()
        if not selected_items:
            return  # Nothing selected

        element = self.combo_line.currentText()
        elt, indice = self._parse_element(element)
        data_source = self._get_data_source(selected_items)
        unit = get_unit(technique_of(selected_items[0]))

        selected_items = [s.replace("_LA-ICP-MS", "").replace("_XRF", "") for s in selected_items]

        #Collect all unique years across selected samples
        all_years = sorted(set(
            year for spl in selected_items
            if data_source.get(spl) is not None
            for year in data_source[spl].index
        ))

        #Build the export DataFrame
        df_export = pd.DataFrame({'Year': all_years})

        for spl in selected_items:
            df = data_source.get(spl)
            if df is None or elt not in df.columns:
                continue
            # Reindex for all years (NaN if a year is missing)
            df_col = df[elt].reindex(all_years)
            # Unit in the column header, e.g. "1-6_Est (cps)"
            df_export[f"{spl}{unit_suffix(unit)}"] = df_col.values

        #File save dialog
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Excel",
            "",
            "Excel files (*.xlsx)"
        )

        if file_path:
            df_export.to_excel(file_path, index=False)
            QMessageBox.information(
                self,
                "Export complete",
                f"Data has been saved to:\n{file_path}"
            )



    def plot_graph(self):
        """
        Plot annual mean profiless per year for the selected samples.

        Opens an interactive matplotlib figure with four toggle buttons:
          - Normalise (min-max scaling)
          - LOG (log10)
          - Zone mode (colour by zone number)
          - Sapwood/Heartwood limit markers

        Curves are coloured by zone and use different markers per part.
        If sapwood/heartwood limits are available, star markers are
        placed at the boundary year for each sample.

        The element name is parsed with rsplit to handle element names
        containing underscores (e.g. "Ca_K_LA-ICP-MS").
        """
        selected_items = self.multi_select.get_selected_items()
        if not selected_items:
            return
                
        #Parse element name (rsplit handles underscores in element names)
        element = self.combo_line.currentText()
        elt, indice = self._parse_element(element)
        data_source = self._get_data_source(selected_items)
        unit = get_unit(technique_of(selected_items[0]))

        selected_items = [s.replace("_LA-ICP-MS", "").replace("_XRF", "") for s in selected_items]

        #Create figure
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        plt.subplots_adjust(bottom=0.25)

        #Toggle states
        self.is_normalized = False
        self.is_log = False
        self.show_limits = True
        self.use_zone_style = True

        #Zone-to-colour mapping
        # Each unique zone number gets a distinct colour from the tab10 colormap
        zones = sorted(set(self.get_zone(spl) for spl in selected_items))
        cmap = plt.get_cmap('tab10')
        zone_to_color = {
            zone: cmap(i % 10) for i, zone in enumerate(zones)
        }

        def plot():
            """Redraw the axes with current toggle settings."""
            
            nbr_sample = len(selected_items)
            skip = 0
            self.ax.clear()
            all_years = set()
            handles = []
            labels = []

            #Plot curves
            for spl in selected_items:
                df = data_source.get(spl)
                if df is None or elt not in df.columns:
                    skip += 1
                    continue

                x = df.index
                y = df[elt].copy()

                # Apply min-max normalisation if enabled
                if self.is_normalized and y.max() != y.min():
                    y = (y - y.min()) / (y.max() - y.min())

                # Apply log10 scale if enabled
                if self.is_log and y.max() > 0:
                    y = np.log10(y)

                # Colour by zone number, or use default colouring
                color = (
                    zone_to_color[self.get_zone(spl)]
                    if self.use_zone_style else None
                )

                # Marker depends on the part number
                part = self.get_part(spl)
                marker = _MARKERS[(part - 1) % len(_MARKERS)]

                line, = self.ax.plot(x, y, marker=marker, label=spl, color=color)
                handles.append(line)
                labels.append(spl)

                all_years.update(x)

            #Plot sapwood/heartwood limit stars
            if self.show_limits:
                for spl in selected_items:
                    # French or English orientation, any case
                    year_limit = boundary_year(self.limits, spl)
                    if year_limit is None:
                        continue

                    df = data_source.get(spl)
                    if df is None or elt not in df.columns:
                        continue

                    # Interpolate if the exact year is absent from the index
                    if year_limit not in df.index:
                        y_val = np.interp(year_limit, df.index, df[elt])
                    else:
                        y_val = df.loc[year_limit, elt]

                    # Apply the same transformations to the limit marker
                    if self.is_normalized and df[elt].max() != df[elt].min():
                        y_val = (y_val - df[elt].min()) / (
                            df[elt].max() - df[elt].min()
                        )
                    if self.is_log and y_val > 0:
                        y_val = np.log10(y_val)

                    # Use the same zone colour for the star marker
                    color = (
                        zone_to_color[self.get_zone(spl)]
                        if self.use_zone_style else None
                    )

                    self.ax.scatter(
                        year_limit, y_val,
                        marker='*', s=200,
                        color=color, edgecolors='black',
                        zorder=5
                    )

            #Abort if nothing was plotted
            if skip == nbr_sample:
                return

            #Legend handle for the sapwood/heartwood limit
            limit_handle = Line2D(
                [], [], color='black', marker='*',
                linestyle='None', markersize=12,
                label='Sapwood/Heartwood limit'
            )
            handles.append(limit_handle)
            labels.append('Sapwood/Heartwood limit')

            #Axes configuration
            years = sorted(all_years)
            self.ax.set_xticks(years)
            self.ax.tick_params(axis='x', rotation=45)
            self.ax.set_xlabel("Year")
            # Unit shown only for raw values: normalised data have none
            if self.is_normalized:
                ylabel = f"{element} (normalised)"
            else:
                ylabel = f"{element}{unit_suffix(unit)}"
            if self.is_log:
                ylabel = f"log10 {ylabel}"
            self.ax.set_ylabel(ylabel)
            self.ax.grid(True)

            #Legend
            self.ax.legend(handles=handles, labels=labels, fontsize=9)
            self.fig.canvas.draw_idle()

        #Initial plot
        plot()

        #Matplotlib toggle buttons
        # Four buttons placed at the bottom of the figure
        ax_norm = self.fig.add_axes([0.15, 0.05, 0.15, 0.1])
        ax_log = self.fig.add_axes([0.35, 0.05, 0.15, 0.1])
        ax_zone = self.fig.add_axes([0.55, 0.05, 0.15, 0.1])
        ax_limit = self.fig.add_axes([0.75, 0.05, 0.15, 0.1])

        self.btn_limit = Button(ax_limit, 'Sapwood/Heartwood')
        self.btn_zone = Button(ax_zone, 'Zone mode')
        self.btn_norm = Button(ax_norm, 'Normalise')
        self.btn_log = Button(ax_log, 'LOG')

        #Connect toggle callbacks
        # Each toggle flips a boolean attribute and redraws the plot
        self.btn_norm.on_clicked(lambda e: self._toggle("is_normalized", plot))
        self.btn_log.on_clicked(lambda e: self._toggle("is_log", plot))
        self.btn_zone.on_clicked(lambda e: self._toggle("use_zone_style", plot))
        self.btn_limit.on_clicked(lambda e: self._toggle("show_limits", plot))

        plt.show()

    def _toggle(self, attr, redraw):
        """ Flip a boolean attribute and trigger a redraw """
        setattr(self, attr, not getattr(self, attr))
        redraw()