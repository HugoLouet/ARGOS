# -*- coding: utf-8 -*-
"""
Year-window statistics Dialog
Created on Thu Mar 12 14:11:26 2026
Author: louet

Description:
    This module provides the ``YearWindowStats`` dialog, which lets
    the user compute element concentration statistics over a year range
    defined by dendrochronological dating files.

    The dialog supports both XRF and LA-ICP-MS data, loaded from
    temporary .npy dictionaries produced by upstream modules.

    When run as a standalone script, a QApplication is created and the
    dialog is shown modally.  When imported from another program, only
    the class definitions are loaded — no QApplication is created, so
    the dialog can be instantiated and embedded by the host application.
"""

import numpy as np
import pandas as pd
import glob
import os
import re

from pathlib import Path
from scipy import stats
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QListView, QWidget, QLineEdit, QTableWidget,
    QTableWidgetItem, QFileDialog, QApplication, QShortcut, QTextBrowser
)
from PyQt5.QtGui import QStandardItemModel, QStandardItem, QKeySequence
from PyQt5.QtCore import Qt

from units import get_unit, technique_of


# Style sheets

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
        border-radius:10px;
        padding: 10px;
        font-size: 20px;
    }
    QPushButton:hover {
        background-color: orange;
    }
'''

_COMBO_BOX_STYLE = '''
    QComboBox {
        background-color: white;
        color: black;
        border: 1px solid black;
        border-radius: 2px;
    }
    QComboBox:hover {
        background-color: orange;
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

_CLOSE_BUTTON_STYLE = '''
    QPushButton {
        background-color: #e74c3c;
        color: white;
        border: 1px solid black;
        border-radius: 10px;
        padding: 8px;
        font-size: 14px;
    }
    QPushButton:hover {
        background-color: #c0392b;
    }
'''

# Technique suffixes appended to line and element names in the UI
_SUFFIXES = ("_XRF", "_LA-ICP-MS")

_HELP_HTML = """
<h2>Reading the results</h2>

<p>All statistics are computed, for each element, on the measurement
points of the selected line that belong to the rings of the selected
years. 0 is the bark side (youngest ring) and each dating
<i>Distance</i> marks the end of its ring when reading from 0: the youngest
ring spans from 0 to its distance, and every other ring Y spans from the
distance of the younger ring (Y+1) to the distance of Y.
Missing values (NaN) are ignored. Values are in the units of the input
data, given in the <b>Unit</b> column: ppm for quantified LA-ICP-MS data,
cps for raw intensities (non-quantified LA-ICP-MS, µXRF, ITRAX).
Statistics in cps cannot be compared directly with statistics in ppm.</p>

<h3>Columns</h3>
<table cellpadding="3">
<tr><td><b>Unit</b></td><td>Unit of the values (ppm or cps); every statistic except N, CV_%, Outliers_% and N_rings is in this unit.</td></tr>
<tr><td><b>N</b></td><td>Number of valid (non-missing) points for this element.</td></tr>
<tr><td><b>Mean</b></td><td>Arithmetic mean.</td></tr>
<tr><td><b>SD</b></td><td>Sample standard deviation (divisor N&minus;1).
  It describes how much the concentration or intensity varies <i>along the profile</i>
  within the window. It is not the measurement uncertainty.</td></tr>
<tr><td><b>CV_%</b></td><td>Coefficient of variation = SD / Mean &times; 100.
  Not computed when Mean &le; 0.</td></tr>
<tr><td><b>Median</b></td><td>Central value; insensitive to isolated peaks.</td></tr>
<tr><td><b>Q1 / Q3</b></td><td>25th and 75th percentiles.</td></tr>
<tr><td><b>IQR</b></td><td>Interquartile range (Q3 &minus; Q1): spread of the central 50&nbsp;% of the points.</td></tr>
<tr><td><b>Outliers_%</b></td><td>Share of points outside the Tukey fences
  [Q1 &minus; 1.5&times;IQR, Q3 + 1.5&times;IQR]. These points are
  <b>flagged, not removed</b>: they are included in every statistic above.</td></tr>
<tr><td colspan="2"><br><b>Uncertainty of the window mean</b> (from annual means)</td></tr>
<tr><td><b>N_rings</b></td><td>Number of rings with at least one valid point.
  It should equal Year_max &minus; Year_min + 1; a lower value means
  rings without data.</td></tr>
<tr><td><b>Mean_rings</b></td><td>Mean of the annual (ring) means: every year
  weighs the same, whatever the ring width. It can differ slightly from
  <b>Mean</b>, where wide rings (more points) weigh more.</td></tr>
<tr><td><b>SE_rings</b></td><td>Standard error of Mean_rings =
  SD of the annual means / &radic;N_rings.</td></tr>
<tr><td><b>CI95_low / CI95_high</b></td><td>95&nbsp;% confidence interval of
  Mean_rings (Student t, N_rings&minus;1 degrees of freedom).
  Not computed with fewer than 2 rings.</td></tr>
</table>

<h3>Interpretation</h3>
<p><b>Mean &asymp; Median:</b> roughly symmetric distribution &rarr; report
<b>Mean &plusmn; SD</b>.<br>
<b>Mean clearly above Median:</b> right-skewed distribution (a few high
peaks) &rarr; report <b>Median [Q1&ndash;Q3]</b>.</p>

<p><b>CV above 100&nbsp;%</b> (SD larger than the mean) is not a calculation
error. It occurs when values are very dispersed or skewed: many low values
with some high peaks, values near the detection limit, or a mix of two
zones (e.g. sapwood and heartwood) in the same window.</p>

<p><b>Outliers_%:</b> for normally distributed data, about 0.7&nbsp;% of the
points fall outside the Tukey fences. A much higher share indicates
peaks, heavy tails or a skewed distribution. Look at the profile before
treating them as artefacts: they may be real signal (rays, ring
boundaries, sapwood) or analytical noise (interferences, detection limit).</p>

<h3>Cautions</h3>
<p><b>Use SE_rings / CI95, not SD/&radic;N, as the uncertainty of the
mean.</b> Neighbouring points along a profile are strongly correlated, so
SD/&radic;N would greatly underestimate the uncertainty. Successive rings
are themselves somewhat correlated, so SE_rings is still slightly
optimistic. To compare two windows, check whether their CI95 overlap.</p>

<p>SE_rings is a <b>statistical</b> uncertainty (variability between years).
It does not include the analytical or calibration uncertainty.</p>

<p>Points beyond the last dating distance are not assigned to any
year. Check the dating file shown in the status line under the
buttons.</p>
"""


class MultiSelectComboBox(QWidget):
    """
    A custom combo box widget allowing multiple item selection via
    checkboxes.

    Each item is rendered as a checkable ``QStandardItem`` inside a
    ``QListView``.  The user can tick/untick any number of items.
    """

    def __init__(self, items):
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
        """Return the text labels of all checked items."""
        selected = []
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() == Qt.Checked:
                selected.append(item.text())
        return selected


def split_technique(name):
    """
    Split ``"3-4_Nord_LA-ICP-MS"`` into ``("3-4_Nord", "_LA-ICP-MS")``.

    Returns ``(name, None)`` if no known technique suffix is present.
    """
    for suffix in _SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)], suffix
    return name, None


def _sorted_boundaries(dating):
    """dating sorted by distance from 0, one row per distance."""
    dat = dating.sort_values("Distance").drop_duplicates("Distance")
    return dat["Distance"].to_numpy(), dat["Year"].to_numpy()


def assign_ring_years(distances, dating):
    """
    Give each measurement point the year of the ring it belongs to.

    Convention: 0 is the bark side (youngest ring), and each dating
    distance marks the end of its ring when reading the profile from 0.
    Ring Y therefore spans [previous dating distance, D_Y), and the
    youngest ring starts at 0.  Example: ring 2024 spans 0 → D_2024,
    ring 2023 spans D_2024 → D_2023.

    Points beyond the last dating distance (or at negative distance)
    get NaN.

    Parameters
    ----------
    distances : pd.Series
        Distance of each measurement point (mm).
    dating : pd.DataFrame
        Columns ``["Year", "Distance"]``.

    Returns
    -------
    pd.Series
        Year of each point (float, NaN outside any complete ring).
    """
    ends, years = _sorted_boundaries(dating)
    ends, years = ends[ends > 0], years[ends > 0]
    d = distances.to_numpy(dtype=float)
    out = np.full(len(d), np.nan)
    if len(ends):
        # Index of the first ring end strictly beyond the point
        idx = np.searchsorted(ends, d, side="right")
        idx[d == ends[-1]] = len(ends) - 1     # include the very last end
        valid = (d >= 0) & (idx < len(ends))
        out[valid] = years[idx[valid]]
    return pd.Series(out, index=distances.index)


def dated_ring_years(dating):
    """Years of all rings delimited by the dating file."""
    ends, years = _sorted_boundaries(dating)
    return years[ends > 0]


def ring_mean_stats(values, rings):
    """
    Uncertainty of the window mean, estimated from annual (ring) means.

    Points along a profile are strongly autocorrelated, so SD/sqrt(N)
    over all points would greatly underestimate the uncertainty.  Each
    ring is averaged first; the rings are then treated as the
    independent units.

    Parameters
    ----------
    values : pd.Series
        Concentrations or intensities of one element.
    rings : pd.Series
        Ring year of each point (same index as *values*); NaN for
        points outside any ring.

    Returns
    -------
    dict
        N_rings, Mean_rings (mean of the annual means), SE_rings and
        the 95 % confidence interval (Student t, N_rings - 1 dof).
    """
    v = pd.to_numeric(values, errors="coerce")
    ring_means = v.groupby(rings).mean().dropna()
    k = len(ring_means)

    mean_rings = ring_means.mean()
    if k >= 2:
        se = ring_means.std() / np.sqrt(k)
        half = stats.t.ppf(0.975, k - 1) * se
    else:
        se = half = np.nan

    return {
        "N_rings": k,
        "Mean_rings": mean_rings,
        "SE_rings": se,
        "CI95_low": mean_rings - half,
        "CI95_high": mean_rings + half,
    }


def column_stats(values):
    """
    Descriptive statistics of one element over the selected window.

    NaN values are dropped first, so N and every statistic refer to the
    same set of points.  Outliers (Tukey fences) are only counted, never
    removed.

    Parameters
    ----------
    values : pd.Series

    Returns
    -------
    dict
    """
    v = pd.to_numeric(values, errors="coerce").dropna()
    n = len(v)

    mean = v.mean()
    sd = v.std()                      # sample SD, ddof=1
    q1, median, q3 = v.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1

    if n:
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers_pct = ((v < lower) | (v > upper)).mean() * 100
    else:
        outliers_pct = np.nan

    cv_pct = sd / mean * 100 if mean > 0 else np.nan

    return {
        "N": n,
        "Mean": mean,
        "SD": sd,
        "CV_%": cv_pct,
        "Median": median,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Outliers_%": outliers_pct,
    }


class YearWindowStats(QDialog):
    """
    Dialog for computing element concentration or intensity statistics over a
    dendrochronological year range.

    The user selects a sample line, one or more elements, and a year
    range.  The dialog loads the corresponding dating file, maps
    years to distances, filters the concentration or intensity data accordingly,
    and displays descriptive statistics for each selected element.

    Parameters
    ----------
    parameter_list : list[str]
        List of analysis techniques to load, e.g. ``["XRF"]``,
        ``["LA-ICP-MS"]``, or ``["XRF", "LA-ICP-MS"]``.
    """

    # Regex: capture the _merge/_merged/_fusion marker and whatever
    # follows it.  Group 1 = optional suffix after the marker
    # (e.g. "Est", "Ouest", "").
    _MERGE_RE = re.compile(
        r'_(?:merge[d]?|fusion)_?(.*)$', re.IGNORECASE
    )

    def __init__(self, parameter_list):
        super().__init__()

        # Accept a single string as well as a list
        if isinstance(parameter_list, str):
            parameter_list = [parameter_list]
        self.list_parametre = list(parameter_list)

        # Result dictionaries
        self.sample_moy_XRF = {}
        self.sample_moy_LAICPMS = {}

        self.average_XRF = {}
        self.average_LAICPMS = {}

        # dating folder path (loaded once)
        self._dating_folder = None
        try:
            self._dating_folder = np.load(
                "path_folder_dating.npy", allow_pickle=True
            ).item()
        except (FileNotFoundError, OSError):
            pass

        # Last dating file used (shown in the status line)
        self._dating_file = None
        self._dating_note = ""

        # Load averaged data from temporary .npy files
        if "XRF" in self.list_parametre:
            self.average_XRF = np.load(
                'XRF_dict_temp.npy', allow_pickle=True
            ).tolist()

        if "LA-ICP-MS" in self.list_parametre:
            self.average_LAICPMS = np.load(
                'LAICPMS_dict_temp.npy', allow_pickle=True
            ).tolist()

        # Load sapwood/heartwood limits if available
        file_path = Path("dict_sapwood_heartwood_boundary.npy")
        if file_path.exists():
            self.limits = np.load(
                "dict_sapwood_heartwood_boundary.npy",
                allow_pickle=True
            ).tolist()
        else:
            self.limits = {}

        # Keep only merged samples (discard non-merged variants)
        self.average_XRF = self.get_merged_samples(self.average_XRF)
        self.average_LAICPMS = self.get_merged_samples(self.average_LAICPMS)

        # Extract the "Mean" DataFrame for each sample
        for spl in self.average_XRF:
            self.sample_moy_XRF[spl] = self.average_XRF[spl]["Mean"].copy()

        for spl in self.average_LAICPMS:
            self.sample_moy_LAICPMS[spl] = (
                self.average_LAICPMS[spl]["Mean"].copy()
            )

        # Collect element names and sample lists
        self.element_names = []
        self.samples_list = []

        if self.sample_moy_XRF:
            first = next(iter(self.sample_moy_XRF.values()))
            self.samples_list += [k + "_XRF" for k in self.sample_moy_XRF]
            self.element_names += [c + "_XRF" for c in first.columns]

        if self.sample_moy_LAICPMS:
            first = next(iter(self.sample_moy_LAICPMS.values()))
            self.samples_list += [
                k + "_LA-ICP-MS" for k in self.sample_moy_LAICPMS
            ]
            self.element_names += [c + "_LA-ICP-MS" for c in first.columns]

        # Build the UI
        self._build_ui()
        # Fill the year fields for the initially selected line
        self.update_year_range(self.combo_line.currentText())


    def load_dating(self, sample):
        """
        Load the dating Excel file matching the given sample name.

        Every Excel file whose name contains *sample* is a candidate.
        Candidates where *sample* is only part of a longer identifier
        are rejected (``"3-4_Nord"`` must not match ``"13-4_Nord"`` or
        ``"3-45_Nord"``).  The check is applied even when a single
        file is found: no result is better than the dating of
        another sample.

        Parameters
        ----------
        sample : str
            The sample/line name (e.g. ``"9-1_North"``).

        Returns
        -------
        pd.DataFrame
            Two columns ``["Year", "Distance"]``, or an empty DataFrame
            if no dating file is found.
        """
        self._dating_file = None
        self._dating_note = ""

        folder = self._dating_folder
        if folder is None:
            self._dating_note = "dating folder not defined"
            return pd.DataFrame()

        files = glob.glob(
            os.path.join(folder, f"*{glob.escape(sample)}*.xls*")
        )

        base = re.escape(sample)
        files = sorted(
            f for f in files
            if re.search(rf'(?<![0-9A-Za-z]){base}(?![0-9])',
                         os.path.basename(f))
        )

        if not files:
            self._dating_note = f"no dating file found for '{sample}'"
            return pd.DataFrame()

        if len(files) > 1:
            self._dating_note = (
                f"{len(files)} matching files, first one used"
            )

        try:
            df = pd.read_excel(files[0]).iloc[:, :2]
        except (OSError, ValueError) as err:
            self._dating_note = f"cannot read dating file: {err}"
            return pd.DataFrame()

        if df.shape[1] < 2:
            self._dating_note = "dating file has fewer than 2 columns"
            return pd.DataFrame()

        df.columns = ["Year", "Distance"]
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        self._dating_file = os.path.basename(files[0])
        return df


    def get_base_and_suffix(self, name):
        """
        If *name* contains a fusion/merge marker, return
        ``(base_name, result_key)``.  Otherwise return ``(None, None)``.

        Examples
        --------
        >>> self.get_base_and_suffix("sample_merged")
        ('sample', 'sample')
        >>> self.get_base_and_suffix("1-6_fusion_Est")
        ('1-6', '1-6_Est')
        >>> self.get_base_and_suffix("sample")
        (None, None)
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
        Return a dictionary keeping only merged/fused samples when they
        exist.

        A sample is considered "merged" if its name contains
        ``_merge``, ``_merged``, or ``_fusion``.  The merged version is
        kept and the non-merged variants are discarded.  Merged entries
        that differ by orientation (``"1-6_fusion_Est"``,
        ``"1-6_fusion_Ouest"``) are kept under ``"1-6_Est"`` and
        ``"1-6_Ouest"``.
        """
        names_with_merge = set()
        cached_results = {}
        for name in file:
            base, result_key = self.get_base_and_suffix(name)
            cached_results[name] = (base, result_key)
            if base is not None:
                names_with_merge.add(base)

        merged_dict = {}
        for name, lines_dict in file.items():
            base, result_key = cached_results[name]

            if base is not None:
                merged_dict[result_key] = lines_dict
            elif name not in names_with_merge:
                part_base = re.split(r'_part(?:ie)?_', name)[0]
                if part_base not in names_with_merge:
                    merged_dict[name] = lines_dict

        return merged_dict


    def _build_ui(self):
        """Create widgets, apply styles, and assemble the dialog layout."""
        # Widgets
        self.combo_line = QComboBox()
        self.combo_line.addItems(self.samples_list)
        self.combo_line.setStyleSheet(_COMBO_BOX_STYLE)

        to_exclude = {"distance(mm)_XRF", "distance(mm)_LA-ICP-MS"}
        self.multi_select = MultiSelectComboBox(
            [c for c in self.element_names if c not in to_exclude]
        )
        self.multi_select.setStyleSheet(_LIST_VIEW_STYLE)

        self.year_min = QLineEdit()
        self.year_min.setPlaceholderText("Min year")

        self.year_max = QLineEdit()
        self.year_max.setPlaceholderText("Max year")

        self.compute_button = QPushButton("Compute")
        self.export_button = QPushButton("Export Excel")
        self.help_button = QPushButton("Help")
        self.close_button = QPushButton("Close")
        self._help_window = None

        self.status = QLabel("")
        self.status.setStyleSheet("font-size: 9pt; color: #555;")
        self.status.setWordWrap(True)

        self.result_table = QTableWidget()
        self.result_table.setSelectionMode(
            self.result_table.ExtendedSelection
        )
        self.result_table.setSelectionBehavior(
            self.result_table.SelectItems
        )

        # Labels
        label1 = QLabel("Select sample")
        label1.setStyleSheet("font-size: 10pt")

        label2 = QLabel("Select chemical element(s)")
        label2.setStyleSheet("font-size: 10pt")

        self.label3 = QLabel("Minimum year (oldest)")
        self.label3.setStyleSheet("font-size: 10pt")

        self.label4 = QLabel("Maximum year (most recent)")
        self.label4.setStyleSheet("font-size: 10pt")

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(label1)
        layout.addWidget(self.combo_line)
        layout.addWidget(label2)
        layout.addWidget(self.multi_select)
        layout.addWidget(self.label3)
        layout.addWidget(self.year_min)
        layout.addWidget(self.label4)
        layout.addWidget(self.year_max)

        self.compute_button.setStyleSheet(_BUTTON_STYLE)
        self.export_button.setStyleSheet(_BUTTON_STYLE)
        self.help_button.setStyleSheet(_HELP_BUTTON_STYLE)

        self.compute_button.setFixedSize(200, 80)
        self.export_button.setFixedSize(200, 80)
        self.help_button.setFixedSize(100, 80)
        self.close_button.setStyleSheet(_CLOSE_BUTTON_STYLE)
        self.close_button.setFixedSize(100, 80)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.compute_button)
        button_layout.addWidget(self.export_button)
        button_layout.addWidget(self.help_button)
        button_layout.addWidget(self.close_button)
        layout.addLayout(button_layout)

        layout.addWidget(self.status)
        layout.addWidget(self.result_table)
        self.setLayout(layout)
        self.setWindowTitle("Year-window statistics")
        self.resize(900, 750)

        # Signal connections
        self.compute_button.clicked.connect(self.compute_means)
        self.export_button.clicked.connect(self.export_excel)
        self.help_button.clicked.connect(self.show_help)
        self.close_button.clicked.connect(self.close)
        self.combo_line.currentTextChanged.connect(self.update_year_range)

        # Ctrl+C to copy the table selection
        shortcut = QShortcut(QKeySequence("Ctrl+C"), self.result_table)
        shortcut.activated.connect(self.copy_selection_to_clipboard)

        # DataFrame holding the results
        self.results_df = pd.DataFrame()


    def _set_status(self, text, error=False):
        """Show a one-line message under the buttons."""
        colour = "#c0392b" if error else "#555"
        self.status.setStyleSheet(f"font-size: 9pt; color: {colour};")
        self.status.setText(text)


    def _dating_status(self):
        """Text describing the dating file currently used."""
        text = f"Dating file: {self._dating_file}"
        if self._dating_note:
            text += f"  ({self._dating_note})"
        return text


    def update_year_range(self, line_name):
        """
        When the user selects a line, load its dating file and fill
        the year fields with the oldest and most recent years available.
        """
        if not line_name:
            return

        sample, _ = split_technique(line_name)
        dating = self.load_dating(sample)

        if dating.empty:
            self.year_min.clear()
            self.year_max.clear()
            self.label3.setText("Minimum year (oldest)")
            self.label4.setText("Maximum year (most recent)")
            self._set_status(self._dating_note, error=True)
            return

        years = dated_ring_years(dating)
        if len(years) == 0:
            self.year_min.clear()
            self.year_max.clear()
            self._set_status("Dating file contains no ring.",
                             error=True)
            return
        year_min = int(years.min())
        year_max = int(years.max())
        self.year_min.setText(str(year_min))
        self.year_max.setText(str(year_max))

        self.label3.setText(f"Minimum year (oldest):  {year_min}")
        self.label4.setText(f"Maximum year (most recent):  {year_max}")
        self._set_status(self._dating_status())


    def compute_means(self):
        """
        Compute descriptive statistics for each selected element over
        the year range defined by the user.

        Steps:
        1. Read the selected line, elements, and year range.
        2. Keep only the elements measured with the same technique as
           the line (XRF or LA-ICP-MS).
        3. Load the dating file and map the year range to a distance
           range.
        4. Filter the concentration or intensity data to that distance range.
        5. Compute the statistics (see ``column_stats``).
        """
        # Clear previous results so a failed computation never leaves
        # stale numbers on screen
        self.results_df = pd.DataFrame()
        self.display_results()

        line_name, suffix = split_technique(self.combo_line.currentText())
        if suffix == "_XRF":
            data_source = self.sample_moy_XRF
        elif suffix == "_LA-ICP-MS":
            data_source = self.sample_moy_LAICPMS
        else:
            return

        selected = self.multi_select.get_selected_items()
        if not selected:
            self._set_status("Select at least one element.", error=True)
            return

        # Elements of the other technique would otherwise be computed on
        # the same-named column of this line, silently.
        elements = [e for e in selected if e.endswith(suffix)]
        ignored = [e for e in selected if not e.endswith(suffix)]
        if not elements:
            self._set_status(
                f"None of the selected elements is {suffix[1:]} data, "
                f"like the selected line.", error=True
            )
            return

        # Parse year range
        try:
            ymin = int(self.year_min.text())
            ymax = int(self.year_max.text())
        except ValueError:
            self._set_status("Year fields must be integers.", error=True)
            return
        if ymin > ymax:
            ymin, ymax = ymax, ymin

        # Get the DataFrame for the selected line
        df = data_source.get(line_name)
        if df is None or df.empty:
            self._set_status(f"No data for line '{line_name}'.", error=True)
            return

        # Map the year range to a distance range
        dating = self.load_dating(line_name)
        if dating.empty:
            self._set_status(self._dating_note, error=True)
            return

        # Give each point the year of its ring, keep the window
        point_years = assign_ring_years(df["distance(mm)"], dating)
        in_window = point_years.between(ymin, ymax)
        df_filtered = df[in_window]
        rings = point_years[in_window]

        if df_filtered.empty:
            self._set_status(
                f"No measurement point in the rings {ymin}–{ymax}.",
                error=True
            )
            return

        dmin = df_filtered["distance(mm)"].min()
        dmax = df_filtered["distance(mm)"].max()

        # Unit of the technique (ppm / cps)
        unit = get_unit(technique_of(suffix))

        # Statistics for each element
        results = []
        for element in elements:
            col_name = element[:-len(suffix)]
            if col_name not in df_filtered.columns:
                continue
            row = {"Element": col_name, "Unit": unit or ""}
            row.update(column_stats(df_filtered[col_name]))
            row.update(ring_mean_stats(df_filtered[col_name], rings))
            row.update({
                "Year_min": ymin,
                "Year_max": ymax,
                "Line": line_name,
            })
            results.append(row)

        self.results_df = pd.DataFrame(results)
        self.display_results()

        status = (
            f"{self._dating_status()}  |  "
            f"distance {dmin:g}–{dmax:g} mm"
        )
        if unit:
            status += f"  |  unit: {unit}"
        if ignored:
            status += (
                f"  |  ignored (other technique): {', '.join(ignored)}"
            )
        self._set_status(status)


    def display_results(self):
        """Populate the result table with the computed DataFrame."""
        df = self.results_df
        self.result_table.clear()
        self.result_table.setRowCount(len(df))
        self.result_table.setColumnCount(len(df.columns))
        self.result_table.setHorizontalHeaderLabels(
            [str(c) for c in df.columns]
        )

        for i in range(len(df)):
            for j in range(len(df.columns)):
                value = df.iloc[i, j]
                if isinstance(value, float):
                    text = "" if np.isnan(value) else f"{value:.4g}"
                else:
                    text = str(value)
                self.result_table.setItem(i, j, QTableWidgetItem(text))

        self.result_table.resizeColumnsToContents()


    def export_excel(self):
        """Export the results DataFrame to an Excel file via a save dialog."""
        if self.results_df.empty:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Excel", "", "Excel (*.xlsx)"
        )
        if file_path:
            self.results_df.to_excel(file_path, index=False)


    def copy_selection_to_clipboard(self):
        """Copy the currently selected table cells to the clipboard."""
        selection = self.result_table.selectedRanges()
        if not selection:
            return
        copied_text = ""
        for r in selection:
            for row in range(r.topRow(), r.bottomRow() + 1):
                row_data = []
                for col in range(r.leftColumn(), r.rightColumn() + 1):
                    item = self.result_table.item(row, col)
                    row_data.append(item.text() if item else "")
                copied_text += "\t".join(row_data) + "\n"
        QApplication.clipboard().setText(copied_text)


    def show_help(self):
        """
        Show a scrollable, non-blocking help window.

        The window is a separate top-level QWidget: the main dialog and
        the other windows stay usable while it is open.  It is created
        once and brought back to the front on later clicks; it closes
        together with the main dialog.
        """
        if self._help_window is None:
            window = QWidget(self, Qt.Window)
            window.setWindowTitle("Help — Reading the results")
            window.resize(650, 600)

            browser = QTextBrowser()
            browser.setHtml(_HELP_HTML)

            close_button = QPushButton("Close")
            close_button.setStyleSheet(_CLOSE_BUTTON_STYLE)
            close_button.clicked.connect(window.close)

            layout = QVBoxLayout(window)
            layout.addWidget(browser)
            layout.addWidget(close_button)
            self._help_window = window

        self._help_window.show()
        self._help_window.raise_()
        self._help_window.activateWindow()


    def hideEvent(self, event):
        """Close the help window when the main dialog is closed/hidden
        (Close button, window cross or Escape key)."""
        if self._help_window is not None:
            self._help_window.close()
        super().hideEvent(event)