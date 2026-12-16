# -*- coding: utf-8 -*-
"""
Quantified Data Visualization Module (Cartography)
Created on Fri Oct 27 13:34:36 2023
Author: louet

Description:
    This module provides a PyQt5-based graphical interface for displaying
    quantified ICP-MS data as 2D cartography maps (filled contour plots).

    Features:
      - Multi-element selection (up to 5 elements simultaneously)
      - Multi-part merge (handles overlapping rows between acquisition parts)
      - Cardinal orientation detection (nord/sud/est/ouest)
      - 2D filled contour plots (concentration vs distance × line number)
      - Interactive zoom (mouse wheel) and pan (left-click drag)
      - dating overlay (vertical lines from external Excel files)
      - Sapwood/heartwood boundary (darkred line, from
        dict_sapwood_heartwood_boundary.npy) shown with the dating lines;
        its year label stays visible when the lines are hidden
      - Toggle dating lines visibility
      - Adaptive figure sizing based on screen dimensions
"""

import numpy as np
import pandas as pd
import re
import os
import glob
import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button

from PyQt5.QtGui import QStandardItemModel, QStandardItem
from PyQt5.QtWidgets import (
    QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QGroupBox,
    QDialog, QListView, QWidget, QDesktopWidget, QComboBox
)
from PyQt5.QtCore import Qt
from collections import defaultdict

from plot_layout import (DATE_LABEL_GID, date_label_transform,
                                layout_stacked_maps)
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
        Maximum number of selectable items (default: 5).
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
        self.max_selections = 5
        self.selected_items = []

        # Populate the model with checkable items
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
        for row in range(self.model.rowCount()):
            item = self.model.item(row)
            if item.checkState() != Qt.Checked:
                if len(self.selected_items) >= self.max_selections:
                    item.setEnabled(False)
                else:
                    item.setEnabled(True)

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


class Map_plotting(QDialog):
    """
    Dialog for displaying quantified ICP-MS data as 2D cartography maps.

    Loads quantified sample data from a temporary .npy file, fuses multi-part
    acquisitions by (sample, line, orientation), and produces interactive
    filled contour plots of concentration vs. distance × line number.

    Unlike the line plot module, lines are NOT averaged — each line is kept
    as a separate row in the contour matrix to produce a spatial map.

    Attributes
    ----------
    quanti_sample : list
        List containing the first sample DataFrame (used for column names).
    quanti_sample_dict : dict
        Dictionary of all quantified sample DataFrames (original + fused).
    name_ech : list
        List of sample names extracted from file names.
    dating : pd.DataFrame
        dating data loaded from an external Excel file (may be empty).
    speed : float
        Speed data loaded from a temporary .npy file.
    boundary_dict : dict
        Sapwood/heartwood boundary year per "<sample>_<orientation>" key,
        loaded from dict_sapwood_heartwood_boundary.npy (may be empty).
    line_handles : list
        List of matplotlib Line2D handles for dating vertical lines.
    lines_visible : bool
        Whether dating lines are currently visible.
    selected_items : list
        Currently selected element names.
    combo_box : QComboBox
        Dropdown for selecting the sample/orientation to display.
    multi_select_combo : MultiSelectComboBox
        Multi-select widget for choosing elements to plot.

    Methods
    -------
    on_validate_clicked():
        Store the selected elements from the multi-select combo box.
    toggle_lines(event=None):
        Toggle visibility of dating vertical lines.
    _add_dating_lines(ax, DISTANCE, ...):
        Add dating vertical lines to the given axes.
    plot_graph():
        Plot the selected elements as 2D filled contour cartography maps.
    _add_plot_buttons(fig):
        Add the dating toggle button to the figure.
    """

    def __init__(self):
        super().__init__()

        # Load quantified sample data from temporary file
        quanti_sample_dict = np.load(
            'quanti_sample_dict_temporaire_ICP.npy',
            allow_pickle=True
        ).tolist()
        quanti_sample = list(quanti_sample_dict.values())
        speed_data = np.load('speed_data_temporaire.npy')

        self.quanti_sample = quanti_sample
        self.quanti_sample_dict = quanti_sample_dict

        # Data type (ppm / cps) read from the metadata of the loaded data
        # (must be done BEFORE merging: fused frames may lose attrs)
        self.unit = detect_unit(self.quanti_sample_dict)
        self.name_ech = []
        self.dating = pd.DataFrame()
        self.speed = speed_data

        # Join multi-part lines (shared with LAICPMS_graph, the export
        #     and data_vizualisation)
        self.name_ech = [parse_line_name(n)[0] for n in self.quanti_sample_dict]
        merged = merge_lines(self.quanti_sample_dict)

        # One entry per map: {map name: {line name: DataFrame}}
        # Lines are NOT averaged: each line is one row of the map.
        self.quanti_sample_dict_merged = {}
        self.dictionaries_sample = defaultdict(dict)
        for (sample, orientation, line), df in merged['lines'].items():
            sid = sample_id(sample, orientation)
            merged_key = f"{sid}_line_{line}_merged"
            self.quanti_sample_dict_merged[merged_key] = df
            self.dictionaries_sample[f"{sid}_merged"][merged_key] = df

        # Individual parts, one map each
        for name, df in self.quanti_sample_dict.items():
            sample, orientation, part, _ = parse_line_name(name)
            if part:
                sid = sample_id(sample, orientation)
                self.dictionaries_sample[f"{sid}_partie_{part}"][name] = df

        # Replace the main dict with the organized one
        self.quanti_sample_dict = self.dictionaries_sample

        self.df = self.quanti_sample[0]
        self.column_names = list(self.df.columns)
        self.lines_names = list(self.quanti_sample_dict.keys())


        #  UI Setup
        self.combo_box = QComboBox(self)
        self.combo_box.addItems(self.lines_names)

        self.multi_select_combo = MultiSelectComboBox(self.column_names)
        self.multi_select_combo.button_validate.clicked.connect(
            self.on_validate_clicked
        )

        self.plot_button = QPushButton('Plot', self)
        self.plot_button.clicked.connect(self.plot_graph)

        self.stop_button = QPushButton('Stop', self)
        self.stop_button.clicked.connect(self.close)

        self.message_group_box = QGroupBox(self)

        _what = "concentration (ppm)" if self.unit == 'ppm' else "intensity (cps)"
        message_label = QLabel(
            f"Select the element(s) (5 max) whose {_what} "
            "will be plotted as a function of distance (mm)\n"
            "WARNING: you must click 'Confirm' afterwards!"
        )
        info_label = QLabel(
            "Note: to close the program/window, click Stop", self
        )
        info_label.setStyleSheet("font-size: 10px; color: gray;")
        message_label.setStyleSheet("font-size: 15px")
        message_label.setAlignment(Qt.AlignCenter)

        self.layout_graph_carto_image = QVBoxLayout(self)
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
        self.setWindowTitle('Elemental map')
        self.resize(700, 600)


        #  Stylesheets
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
        self.stop_button.setStyleSheet(button_style)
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


    #  Slots
    def on_validate_clicked(self):
        """Store the selected elements from the multi-select combo box."""
        self.selected_items = self.multi_select_combo.get_selected_items()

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
        """
        Add dating vertical lines to the given axes.

        Draws red dashed vertical lines at each dating point whose
        distance falls within the data range. The sapwood/heartwood
        boundary year is drawn as a thicker darkred dashed line; its year
        label stays visible when the lines are hidden. Labels are placed
        above the axes using a blended transform (data X, axes Y).

        No-op if self.dating is empty or not a DataFrame.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to add the lines to.
        DISTANCE : np.ndarray
            Array of distance values (used to filter dating points).
        line_handles : list, optional
            List to store the created Line2D handles. Defaults to
            self.line_handles.
        lines_visible : bool, optional
            Initial visibility of the lines. Defaults to self.lines_visible.
        """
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

            for value, label in zip(
                filtered_dating.iloc[:, 1],
                filtered_dating.iloc[:, 0]
            ):
                is_boundary = (boundary_year is not None
                               and int(label) == boundary_year)
                if is_boundary:
                    # Sapwood/heartwood boundary: thicker darkred line,
                    # year label always visible
                    line_handle = ax.axvline(
                        x=value, color='darkred', linestyle='--',
                        linewidth=2, zorder=5, visible=lines_visible
                    )
                    ax.text(
                        value, 1.0, int(label),
                        color='darkred', fontsize=7, fontweight='bold',
                        ha='center', va='bottom',
                        rotation=90, transform=trans, gid=DATE_LABEL_GID
                    )
                else:
                    # Vertical dashed red line
                    line_handle = ax.axvline(
                        x=value, color='red', linestyle='--',
                        visible=lines_visible
                    )
                    # Label placed just above the axes, rotated 90°
                    ax.text(
                        value, 1.0, int(label),
                        color='red', fontsize=7,
                        ha='center', va='bottom',
                        rotation=90, transform=trans, gid=DATE_LABEL_GID
                    )
                line_handles.append(line_handle)

    #  Plotting
    def plot_graph(self):
        """
        Plot the selected elements as 2D filled contour cartography maps.

        - Retrieves the selected sample/orientation from the combo box.
        - Loads the corresponding dating file (if available).
        - Trims all line DataFrames to the shortest length.
        - Creates one contourf subplot per selected element.
        - Adds interactive zoom (mouse wheel) and pan (click-drag).
        - Overlays dating vertical lines on each subplot.

        The X axis is distance (mm), the Y axis is the line number,
        and the color represents the element concentration (ppm).
        """

        # Get the selected sample from the combo box
        self.line_name = self.combo_box.currentText()
        self.quanti_sample = list(
            self.quanti_sample_dict[self.line_name].values()
        )
        sample = re.split(r'[_\s]+', self.line_name)[0]

        # Detect orientation from the line name
        match_orientation = re.search(
            r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
            self.line_name, re.IGNORECASE
        )
        orientation = match_orientation.group(1).capitalize() if match_orientation else None

        # Load dating file if it exists; skip gracefully if not found
        try:
            dossier = np.load(
                "path_folder_dating.npy", allow_pickle=True
            ).item()
            if orientation:
                # Try to find a file matching BOTH sample and orientation
                fichiers = glob.glob(
                    os.path.join(dossier, f"*{sample}*{orientation}*.xls*")
                )
                # Fall back to sample-only if no orientation-specific file found
                if not fichiers:
                    fichiers = glob.glob(
                        os.path.join(dossier, f"*{sample}*.xls*")
                    )
            else:
                # No orientation in the line name → sample-only search
                fichiers = glob.glob(
                    os.path.join(dossier, f"*{sample}*.xls*")
                )
            self.dating = pd.read_excel(fichiers[0]) if fichiers else pd.DataFrame()
        except (FileNotFoundError, OSError):
            # No dating path file found — proceed without dating
            self.dating = pd.DataFrame()

        # Check if selected_items exists and is non-empty
        if not hasattr(self, 'selected_items') or not self.selected_items:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Warning",
                "Please select at least one element and click 'Confirm' first."
            )
            return

        # Get selected elements
        self.element_name = self.selected_items
        nbr_element = len(self.element_name)

        # Trim all line DataFrames to the shortest length
        min_size = min([len(df) for df in self.quanti_sample])
        for i in range(len(self.quanti_sample)):
            self.quanti_sample[i] = self.quanti_sample[i][:min_size]

        # Figure size: adapt to screen and number of elements
        screen_size = QDesktopWidget().screenGeometry(-1)
        max_width = screen_size.width()
        max_height = screen_size.height()

        # ~2.5 in per map + room for titles, year labels and tick labels
        # (final margins are set by layout_stacked_maps once the year
        # labels exist)
        self._max_fig_height = max_height / 100 - 1.5
        fig_height = min(nbr_element * 2.5 + 1.0 * (nbr_element - 1) + 2.0,
                         self._max_fig_height)
        fig, axes = plt.subplots(
            nrows=nbr_element,
            figsize=(max_width / 100, fig_height)
        )
        fig.subplots_adjust(left=0.08, right=0.92)

        # Compute DISTANCE once (same for all elements)
        DISTANCE = []
        for j in range(len(self.quanti_sample)):
            B = self.quanti_sample[j].transpose().values
            DISTANCE.append(B[0])
        DISTANCE = np.array(DISTANCE)


        #  Plot each element as a filled contour map
        for i in range(nbr_element):
            A = self.quanti_sample[0]
            element_index = A.columns.get_loc(self.element_name[i])

            # Extract concentration values for each line
            CONCENTRATION = []
            for j in range(len(self.quanti_sample)):
                B = self.quanti_sample[j].transpose().values
                CONCENTRATION.append(B[element_index])

            # Build the Y matrix (line numbers, one per row)
            n = len(self.quanti_sample[0])
            a = np.ones((len(self.quanti_sample), n))
            a *= np.arange(1, len(self.quanti_sample) + 1).reshape(-1, 1)
            a = a.astype(int)

            CONCENTRATION = np.array(CONCENTRATION)

            x = DISTANCE
            y = a
            z = CONCENTRATION

            # Clip to 99.7th percentile to avoid extreme outliers
            limite = np.percentile(z, 99.7)

            vmin_init = z.min()
            vmax_init = z.max()

            levels = MaxNLocator(nbins=1000).tick_values(vmin_init, vmax_init)
            cmap = plt.get_cmap('viridis')

            # Get the correct axis depending on element count
            if nbr_element == 1:
                ax = axes
            else:
                ax = axes[i]

            # Draw the filled contour
            cf = ax.contourf(x, y, z, levels=levels, cmap=cmap)

            # Element name label on the left side
            ax.text(
                -0.08, 0.5, self.element_name[i],
                transform=ax.transAxes,
                fontsize=12, va='center', ha='center', rotation='vertical'
            )
            ax.set_yticks([])

            # Set color limits and add colorbar
            cf.set_clim([vmin_init, limite])
            cbar = fig.colorbar(cf, ax=ax, ticks=[vmin_init, limite, vmax_init])
            cbar.set_label(
                "Concentration (ppm)" if self.unit == 'ppm' else "Intensity (cps)"
            )

            # X-axis label only on the last subplot
            ax.set_xlim(0, np.max(DISTANCE))
            if i == nbr_element - 1:
                ax.set_xlabel('Distance (mm)')

        #  Normalize axes to a list for the interactive functions
        if nbr_element == 1:
            ax_list = [axes]
        else:
            ax_list = list(axes)


        #  Interactive: mouse wheel zoom
        def on_mousewheel(event):
            """Zoom in/out centered on the mouse cursor."""
            for ax in ax_list:
                if event.button == 'up':
                    scale_factor = 0.8
                elif event.button == 'down':
                    scale_factor = 1.2
                else:
                    scale_factor = 1.0

                xlim = ax.get_xlim()
                ylim = ax.get_ylim()

                xdata = event.xdata
                ydata = event.ydata
                if xdata is None or ydata is None:
                    return

                new_xlim = [
                    xdata - (xdata - xlim[0]) * scale_factor,
                    xdata + (xlim[1] - xdata) * scale_factor
                ]
                new_ylim = [
                    ydata - (ydata - ylim[0]) * scale_factor,
                    ydata + (ylim[1] - ydata) * scale_factor
                ]

                ax.set_xlim(new_xlim)
                ax.set_ylim(new_ylim)

            fig.canvas.draw()


        #  Interactive: panning (left-click drag)
        panning = False
        prev_x = None
        prev_y = None

        def on_press(event):
            """Start panning when left button is pressed."""
            nonlocal panning, prev_x, prev_y
            if event.button == 1:
                panning = True
                prev_x = event.x
                prev_y = event.y

        def on_release(event):
            """Stop panning when left button is released."""
            nonlocal panning
            if event.button == 1:
                panning = False

        def on_motion(event):
            """Pan all axes by the mouse displacement."""
            nonlocal panning, prev_x, prev_y
            if panning:
                dx = 0.02 * (event.x - prev_x)
                dy = 0.02 * (event.y - prev_y)

                for ax in ax_list:
                    xlim = ax.get_xlim()
                    ylim = ax.get_ylim()
                    ax.set_xlim(xlim[0] - dx, xlim[1] - dx)
                    ax.set_ylim(ylim[0] - dy, ylim[1] - dy)

                prev_x = event.x
                prev_y = event.y

                fig.canvas.draw()

        # Connect interactive callbacks
        fig.canvas.mpl_connect('button_press_event', on_press)
        fig.canvas.mpl_connect('button_release_event', on_release)
        fig.canvas.mpl_connect('motion_notify_event', on_motion)
        fig.canvas.mpl_connect('scroll_event', on_mousewheel)


        #  Add dating lines to EACH axis
        for ax in ax_list:
            self._add_dating_lines(ax, DISTANCE)

 
        #  Margins in inches (year labels, title, tick labels) + global title
        layout_stacked_maps(
            fig, ax_list, '{} - {}'.format(self.line_name, self.element_name),
            max_height_in=self._max_fig_height
        )

        self._add_plot_buttons(fig)

        plt.show()

    def _add_plot_buttons(self, fig):
        """
        Add the 'dating' toggle button to the figure.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            The figure to add the button to.
        """
        # Fixed size in inches, in the bottom margin, whatever the figure height
        height = fig.get_size_inches()[1]
        self.toggle_button = Button(
            fig.add_axes([0.88, 0.08 / height, 0.1, 0.3 / height]),
            'dating',
            color='lightgray',
            hovercolor='lightblue'
        )
        self.toggle_button.on_clicked(self.toggle_lines)