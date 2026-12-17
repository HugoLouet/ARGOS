# -*- coding: utf-8 -*-
"""
ICP-MS Raw Data Processing Application (ARGOS Software - Raw Mode)
Created on Tue Mar 26 09:47:21 2024
Author: louet

Description:
    This application processes ICP-MS raw data from laser ablation cartography 
    measurements WITHOUT quantification. It performs:
      - Data loading from CSV (ICP data)
      - Automatic detection of laser ablation start/end times
      - Interactive adjustment of ablation time boundaries
      - Background subtraction and signal extraction
      - Data visualization and export
    NO external or internal standard calibration is performed.
"""
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from PyQt5.QtWidgets import (
    QPushButton, QLabel, QWidget, QFileDialog, QVBoxLayout, 
    QHBoxLayout, QMessageBox, QDesktopWidget, QListWidget)
from PyQt5.QtCore import Qt
from datetime import datetime, timedelta

# External modules for cartography visualization
from LAICPMS_map import Map_plotting
from LAICPMS_graph import Graph_plotting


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


class MainClassRawMap(QWidget):
    """
    Main application class for ICP-MS raw cartography data processing.
    No quantification - raw signal processing only.
    """

    def __init__(self):
        super().__init__()
        self.csv_path = None
        self.lase_path = None
        self._init_ui()


    def _init_ui(self):
        """Build the full interface."""
        self.setWindowTitle("Raw LA-ICP-MS Data Processing")
        self.resize(700, 600)
        self.setStyleSheet(_WINDOW_STYLE)

        layout = QVBoxLayout(self)

        # Title
        title = QLabel("LA-ICP-MS Raw Data Processing")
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

        # Adjust ablation times button
        self.btn_adjust = QPushButton("2. Adjust Ablation Times")
        self.btn_adjust.setEnabled(False)
        self.btn_adjust.clicked.connect(self._adjust_times)
        layout.addWidget(self.btn_adjust)

        # Names section
        names_section_label = QLabel("3. Sample Names")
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
        
        layout.addLayout(splstd)

        # Process button
        self.btn_run = QPushButton("4. Process Raw Data")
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


    def _check_files_loaded(self):
        """Enable the 'Adjust Times' button if CSV and LASE are loaded."""
        if self.csv_path and self.lase_path:
            self.btn_adjust.setEnabled(True)
            self.lbl_status.setText("Required files loaded. You can now adjust ablation times.")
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

        # Detect initial time
        self.initial_time = self.initialisation_time(self.full_data)
        self.full_data = self.full_data.drop(self.full_data.columns[-1], axis=1)

        # Extract characteristic times from .LASE
        self.characteristic_times = MainClassRawMap.data_information(self.lase_path)
        self.times_list = self.characteristic_times.extract_laser_times(self.initial_time)
        self.times_list.sort()

        # Open interactive plot (use first available element column for display)
        signal_col = 'C13'
        tmin, tmax = self.full_data['Time [Sec]'].min(), self.full_data['Time [Sec]'].max()
        xlim = (tmin, tmax / 20)
        plot = MainClassRawMap.data_plot(
            self.full_data, self.times_list, 'Time [Sec]', signal_col, xlim
        )
        self.times_list = plot.keep_plotting()

        # Populate sample dropdowns with names from .LASE
        available_names = self.characteristic_times.get_dataframe().dropna()
        unique_names = list(set([re.split(r'[\s_-]+(?:partie|part|ligne|line)', name)[0] for name in available_names]))
        unique_names.sort()
        
        self.list_sample.clear()
        self.list_sample.addItems(unique_names)

        self.nbr_lines = int(len(self.times_list) / 2)
        self.names_list = self.characteristic_times.get_dataframe().dropna().tolist()
        self.speed_data = self.characteristic_times.extract_speed_line()

        # Enable run button
        self.btn_run.setEnabled(True)
        self.lbl_status.setText("Times adjusted. Select samples and click 'Process Raw Data'.")


    def run(self):
        """Validate inputs and launch the raw data processing pipeline."""
        sample_items = self.list_sample.selectedItems()
        sample_name = ", ".join([item.text() for item in sample_items]) if sample_items else ""

        if not sample_name:
            QMessageBox.warning(self, "Missing Input", "Please select sample name(s).")
            return

        # Run pipeline directly (same class, no parent_app needed)
        self.run_pipeline(
            self.csv_path, self.lase_path,
            sample_name
        )


    def run_pipeline(self, csv_path, lase_path, sample_name):
        """
        Run the raw data processing pipeline after user has filled the setup window.
        NO quantification - only background subtraction and signal extraction.
        """
        # Step 1: Parse sample names
        self.sample_name = re.split(r"[;:, ]+", sample_name)

        # Step 2: Process raw ICP data (background subtraction per line)
        self.all_data_dict = {}
        self.all_data_dict_brut = {}  # Keep raw data too
        self.background_tot = {}
        nbr = 0
        for i in range(0, self.nbr_lines):
            self.rslt = self.ICP_data_processing(
                self.full_data,
                self.times_list, self.times_list[(i + nbr):(i + 2 + nbr)]
            )
            self.all_data_dict[self.names_list[i]] = self.rslt[0]  # Background-subtracted
            self.all_data_dict_brut[self.names_list[i]] = self.rslt[1]  # Raw
            self.background_tot[self.names_list[i]] = self.rslt[2]  # Background values
            nbr = nbr + 1

        # Step 3: Calculate distance (mm) from time and speed
        # CORRECTION: Calculate distance BEFORE saving, and apply to BOTH dicts
        for key in self.all_data_dict:
            if 'Time [Sec]' in self.all_data_dict[key].columns:
                # Calculate distance on processed data
                col_to_insert = self.all_data_dict[key]['Time [Sec]'].reset_index(drop=True)
                col_to_insert = col_to_insert * self.speed_data * 0.001
                col_to_insert = col_to_insert - col_to_insert.iloc[0]  # Start at 0
                
                # Insert distance at position 0 for processed data
                self.all_data_dict[key].insert(0, "distance(mm)", col_to_insert)
                
                # Apply SAME distance to raw data copy
                self.all_data_dict_brut[key].insert(0, "distance(mm)", col_to_insert.copy())
                
                # Remove Time [Sec] column to match quanti format
                if 'Time [Sec]' in self.all_data_dict[key].columns:
                    self.all_data_dict[key] = self.all_data_dict[key].drop('Time [Sec]', axis=1)
                if 'Time [Sec]' in self.all_data_dict_brut[key].columns:
                    self.all_data_dict_brut[key] = self.all_data_dict_brut[key].drop('Time [Sec]', axis=1)

        # Metadata: raw (non-quantified) data are in counts per second
        # (read by the graph / map modules to label the axes)
        for _d in (self.all_data_dict, self.all_data_dict_brut):
            for _df in _d.values():
                _df.attrs.update({
                    'unit': 'cps',
                    'quantified': False,
                    'data_type': 'intensity',
                })

        # Step 4: Filter to keep only selected samples (like QUANTI)
        self.raw_sample_dict = {}
        self.raw_sample_list = []

        for key in self.all_data_dict:
            for name in self.sample_name:
                if name in key:
                    self.raw_sample_list.append(self.all_data_dict[key])
                    self.raw_sample_dict[key] = self.all_data_dict[key]

        # Step 5: Save temporary files for visualization modules
        np.save('quanti_sample_temporaire_ICP.npy', np.array(self.raw_sample_list, dtype=object), allow_pickle=True)
        np.save('quanti_sample_dict_temporaire_ICP.npy', self.raw_sample_dict, allow_pickle=True)
        np.save('raw_sample_brut_temporaire_ICP.npy', self.all_data_dict_brut, allow_pickle=True)
        np.save('speed_data_temporaire.npy', self.speed_data)

        # Step 6: Display user choices window
        self.UserChoices = MainClassRawMap.UserChoices(
            self.all_data_dict, self.all_data_dict_brut, self.names_list, self.nbr_lines,
            self.sample_name, self.speed_data, self.background_tot, self.raw_sample_dict
        )
        self.UserChoices.show()


    def initialisation_time(self, data_file):
        """
        Detect the initial ablation start time.
        """
        data_file['total'] = data_file.iloc[:, 1:].sum(axis=1)
        threshold = data_file['total'].mean()
        mask = data_file['total'] > threshold
        index = mask.idxmax() if mask.any() else None
        self.init_time = data_file['Time [Sec]'][index]
        return self.init_time


    def ICP_data_processing(self, file_csv, time_list, time_acquisition):
        """
        Process raw ICP-MS data by subtracting background from signal.
        NO quantification - returns raw and background-subtracted signals.

        Returns
        -------
        tuple
            (background_subtracted_data, raw_data, background_values)
        """
        self.quanti = file_csv.copy()

        # Extract background regions (between ablation lines)
        background_frames = [self.quanti[(self.quanti['Time [Sec]'] < (time_list[0] - 20))].copy()]

        for i in range(1, (self.nbr_lines * 2) - 1, 2):
            back = self.quanti[
                (self.quanti['Time [Sec]'] > (time_list[i] + 20)) &
                (self.quanti['Time [Sec]'] < (time_list[i + 1] - 20))
            ].copy()
            background_frames.append(back)

        background_frames.append(
            self.quanti[(self.quanti['Time [Sec]'] > (time_list[-1] + 20))].copy()
        )

        background = pd.concat(background_frames)
        mean_background = background.iloc[:, 1:].mean()

        # Extract acquisition window
        self.quanti = self.quanti[
            (self.quanti['Time [Sec]'] > time_acquisition[0]) &
            (self.quanti['Time [Sec]'] < time_acquisition[1])
        ].copy()
        
        # CORRECTION: Reset index to ensure clean sequential indexing
        self.quanti = self.quanti.reset_index(drop=True)

        # Store raw data BEFORE background subtraction
        raw_data = self.quanti.copy()

        # Subtract background
        cols = self.quanti.columns[1:]
        self.quanti.loc[:, cols] = self.quanti.loc[:, cols].subtract(mean_background.values, axis=1)
        self.quanti.loc[:, cols] = self.quanti.loc[:, cols].clip(lower=0)

        return (self.quanti, raw_data, mean_background)


    # ========== INNER CLASSES ==========
    
    class data_information:
        """Class to extract ablation times, line names, and scan speed from .LASE file."""

        def __init__(self, filename):
            self.filename = filename
            self.Name = []
            self.df = MainClassRawMap.data_information.read_file(self)
            self.extract_names()

        def read_file(self):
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
            time_obj = datetime.strptime(time_str, '%H:%M:%S.%f').time()
            time_in_sec = timedelta(
                hours=time_obj.hour, minutes=time_obj.minute,
                seconds=time_obj.second, microseconds=time_obj.microsecond
            ).total_seconds()
            return time_in_sec

        def extract_laser_times(self, initial_time):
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
            match = re.search(r'Line,"(.+?)",', row)
            if match:
                return match.group(1)
            return None

        def extract_speed_line(self):
            speed = self.df.filter(like='ScanSpeed')
            speed = speed.dropna()
            speed['speed'] = speed.iloc[:, 1].apply(
                lambda x: float(x.split('=')[1]) if '=' in x else None
            )
            return speed['speed'].iloc[0]

        def extract_names(self):
            self.Name = self.df.iloc[:, 0].apply(self.extract_line_name)

        def get_dataframe(self):
            return self.Name


    class data_plot:
        """Interactive plot for adjusting ablation time boundaries."""

        def __init__(self, data_file, Times_lines, x_col, y_col, xlim):
            self.data_file = data_file
            self.Times_lines = Times_lines
            self.x_col = x_col
            self.y_col = y_col
            self.fig, self.ax = plt.subplots()
            self.ax.set_xlim(xlim)
            self.ax.plot(data_file[x_col], data_file[y_col])

            self.lines = [plt.axvline(x=line, color='r') for line in Times_lines]

            self.shift_timer = None
            self.shift_delay = 400      # ms before a held button starts repeating
            self.shift_interval = 120   # ms between repeats
            # Connected BEFORE the buttons: clears a mouse grab left over by
            # a lost release ('Another Axes already grabs mouse input')
            self.fig.canvas.mpl_connect('button_press_event', self._clear_stale_grab)
            self.fig.canvas.mpl_connect('figure_leave_event', self.on_button_release)
            self.fig.canvas.mpl_connect('close_event', self.on_button_release)
            self.shift_direction = 0
            self.shift_type = 0
            self.is_shifting = False

            ax_button_l = plt.axes([0.25, 0.96, 0.1, 0.03])
            ax_button_r = plt.axes([0.65, 0.96, 0.1, 0.03])
            ax_button_left = plt.axes([0.4, 0.96, 0.2, 0.03])
            self.button_l = Button(ax_button_l, '<', color='green', hovercolor='orange')
            self.button_r = Button(ax_button_r, '>', color='green', hovercolor='orange')
            self.button_left = Button(ax_button_left, 'Start Lines', color='yellow')

            self.button_l.on_clicked(self.shift_start_lines_left)
            self.button_r.on_clicked(self.shift_start_lines_right)
            self.button_l.button_press_event_id = self.button_l.ax.figure.canvas.mpl_connect(
                'button_press_event', lambda e: self.on_button_press(e, 'start_left')
            )
            self.button_r.button_press_event_id = self.button_r.ax.figure.canvas.mpl_connect(
                'button_press_event', lambda e: self.on_button_press(e, 'start_right')
            )
            self.button_l.button_release_event_id = self.button_l.ax.figure.canvas.mpl_connect(
                'button_release_event', lambda e: self.on_button_release(e)
            )
            self.button_r.button_release_event_id = self.button_r.ax.figure.canvas.mpl_connect(
                'button_release_event', lambda e: self.on_button_release(e)
            )

            ax_button_lines_l = plt.axes([0.25, 0.93, 0.1, 0.03])
            ax_button_lines_r = plt.axes([0.65, 0.93, 0.1, 0.03])
            ax_button_right = plt.axes([0.4, 0.93, 0.2, 0.03])
            self.button_lines_l = Button(ax_button_lines_l, '<', color='green', hovercolor='orange')
            self.button_lines_r = Button(ax_button_lines_r, '>', color='green', hovercolor='orange')
            self.button_right = Button(ax_button_right, 'End Lines', color='yellow')

            self.button_lines_l.on_clicked(self.shift_end_lines_left)
            self.button_lines_r.on_clicked(self.shift_end_lines_right)
            self.button_lines_l.button_press_event_id = self.button_lines_l.ax.figure.canvas.mpl_connect(
                'button_press_event', lambda e: self.on_button_press(e, 'end_left')
            )
            self.button_lines_r.button_press_event_id = self.button_lines_r.ax.figure.canvas.mpl_connect(
                'button_press_event', lambda e: self.on_button_press(e, 'end_right')
            )
            self.button_lines_l.button_release_event_id = self.button_lines_l.ax.figure.canvas.mpl_connect(
                'button_release_event', lambda e: self.on_button_release(e)
            )
            self.button_lines_r.button_release_event_id = self.button_lines_r.ax.figure.canvas.mpl_connect(
                'button_release_event', lambda e: self.on_button_release(e)
            )

            ax_button_close = plt.axes([0.25, 0.9, 0.50, 0.03])
            self.button_close = Button(
                ax_button_close,
                'Click here when times are correctly adjusted',
                color='yellow', hovercolor='orange'
            )
            self.button_close.on_clicked(self.close)

            self.fig.canvas.mpl_connect('scroll_event', self.scroll)

            self.tmin, self.tmax = self.data_file[x_col].min(), self.data_file[x_col].max()
            self.step = (self.tmax - self.tmin) / 1000
            self.step_2 = 0.1

            ax_slider = plt.axes([0.1, 0.001, 0.8, 0.05])
            self.slider = Slider(ax_slider, 'X', self.tmin, self.tmax)
            self.slider.on_changed(self.update)

            try:
                figManager = plt.get_current_fig_manager()
                figManager.full_screen_toggle()
            except AttributeError:
                pass

        def on_button_press(self, event, button_type):
            if event.inaxes is None:
                return
            if button_type == 'start_left':
                if self.button_l.ax == event.inaxes:
                    self.shift_direction = -1
                    self.shift_type = 0
                    self.is_shifting = True
                    self.start_shift_timer()
            elif button_type == 'start_right':
                if self.button_r.ax == event.inaxes:
                    self.shift_direction = 1
                    self.shift_type = 0
                    self.is_shifting = True
                    self.start_shift_timer()
            elif button_type == 'end_left':
                if self.button_lines_l.ax == event.inaxes:
                    self.shift_direction = -1
                    self.shift_type = 1
                    self.is_shifting = True
                    self.start_shift_timer()
            elif button_type == 'end_right':
                if self.button_lines_r.ax == event.inaxes:
                    self.shift_direction = 1
                    self.shift_type = 1
                    self.is_shifting = True
                    self.start_shift_timer()

        def on_button_release(self, event=None):
            self.is_shifting = False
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
            # First repeat after a delay (a simple click is handled by
            # on_clicked), then regular repeats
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
                from PyQt5.QtCore import Qt
                return QApplication.mouseButtons() != Qt.NoButton
            except Exception:
                return True

        def shift_loop(self):
            # Safety net: stop if the release event was lost
            if not self.is_shifting or not self._mouse_is_down():
                self.on_button_release()
                return
            if self.shift_timer is not None and self.shift_timer.interval != self.shift_interval:
                self.shift_timer.interval = self.shift_interval
            if self.shift_type == 0:
                if self.shift_direction == -1:
                    self.shift_start_lines_left(None)
                else:
                    self.shift_start_lines_right(None)
            else:
                if self.shift_direction == -1:
                    self.shift_end_lines_left(None)
                else:
                    self.shift_end_lines_right(None)

        def keep_plotting(self):
            self.stop_shift_timer()
            plt.show(block=True)
            return self.Times_lines

        def shift_start_lines_left(self, event):
            new_lines = self.Times_lines.copy()
            for i in range(0, len(self.lines), 2):
                new_lines[i] -= self.step_2
                self.lines[i].set_xdata([new_lines[i]])
            self.Times_lines = new_lines
            self.fig.canvas.draw_idle()

        def shift_start_lines_right(self, event):
            new_lines = self.Times_lines.copy()
            for i in range(0, len(self.lines), 2):
                new_lines[i] += self.step_2
                self.lines[i].set_xdata([new_lines[i]])
            self.Times_lines = new_lines
            self.fig.canvas.draw_idle()

        def shift_end_lines_left(self, event):
            new_lines = self.Times_lines.copy()
            for i in range(1, len(self.lines), 2):
                new_lines[i] -= self.step_2
                self.lines[i].set_xdata([new_lines[i]])
            self.Times_lines = new_lines
            self.fig.canvas.draw_idle()

        def shift_end_lines_right(self, event):
            new_lines = self.Times_lines.copy()
            for i in range(1, len(self.lines), 2):
                new_lines[i] += self.step_2
                self.lines[i].set_xdata([new_lines[i]])
            self.Times_lines = new_lines
            self.fig.canvas.draw_idle()

        def scroll(self, event):
            if event.button == 'up':
                self.ax.set_xlim(
                    self.ax.get_xlim()[0] + self.step,
                    self.ax.get_xlim()[1] + self.step
                )
            elif event.button == 'down':
                self.ax.set_xlim(
                    self.ax.get_xlim()[0] - self.step,
                    self.ax.get_xlim()[1] - self.step
                )
            self.fig.canvas.draw()
            self.slider.set_val(self.ax.get_xlim()[0])

        def update(self, val):
            self.ax.set_xlim(val, val + self.data_file[self.x_col].max() / 20)
            self.fig.canvas.draw()

        def close(self, event):
            self.stop_shift_timer()
            plt.close(self.fig)


    class Save_data(QWidget):
        """Dialog for user to save processed data."""

        def __init__(self, dictionnary):
            super().__init__()
            self.dictionnary = dictionnary
            self.initUI()

        def initUI(self):
            self.setWindowTitle('Save')
            self.setGeometry(300, 300, 300, 200)
            self.setStyleSheet("font: 10pt Palatino;")
            buttonReply = QMessageBox.question(
                self, 'Save',
                "Do you want to save the processed sample data?",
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


    class UserChoices(QWidget):
        """Main user interface window for post-processing options."""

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

        def __init__(self, all_data_dict, all_data_dict_brut, names_list, nbr_lines, sample_name,
                     speed_data, background_tot, raw_sample_dict, parent=None):
            super().__init__(parent)
            self.graph_carto = None
            self.all_data_dict = all_data_dict
            self.all_data_dict_brut = all_data_dict_brut
            self.names_list = names_list
            self.nbr_lines = nbr_lines
            self.sample_name = sample_name
            self.speed_data = speed_data
            self.background_tot = background_tot
            self.raw_sample_dict = raw_sample_dict
            self._init_ui()

        def _init_ui(self):
            self.setWindowTitle("Post-Processing (Raw Data)")
            self.setStyleSheet("background-color: #f5f7fa;")
            self.resize(520, 580)
            screen = QDesktopWidget().screenGeometry()
            x = (screen.width() - self.width()) // 2
            y = (screen.height() - self.height()) // 2
            self.move(x, y)
            layout = QVBoxLayout(self)
            layout.setSpacing(6)
            layout.setContentsMargins(16, 16, 16, 16)

            # Title
            title = QLabel("Post-Processing Options (Raw Data)")
            title.setStyleSheet("font-size: 16px; font-weight: bold; color: #333; padding-bottom: 4px;")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)

            # Group: Visualization
            lbl_viz = QLabel("VISUALIZATION")
            lbl_viz.setStyleSheet(self.GROUP_LABEL)
            layout.addWidget(lbl_viz)
            row_viz = QHBoxLayout()
            row_viz.setSpacing(8)
            btn1 = QPushButton("Elemental map")
            btn1.setToolTip("Display raw data for chosen element (Elemental map)")
            btn1.setStyleSheet(self.ButtonStyle)
            btn1.clicked.connect(self.on_button1_clicked)
            row_viz.addWidget(btn1)
            btn2 = QPushButton("Line Plot")
            btn2.setToolTip("Display raw data for chosen element (line)")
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
            layout.addLayout(row_save)

            
            # Spacer
            layout.addStretch()

            # Close button
            btn8 = QPushButton("Close")
            btn8.setStyleSheet(self.STYLE_CLOSE)
            btn8.clicked.connect(self.on_button8_clicked)
            layout.addWidget(btn8)

            # Status bar
            self.lbl_status = QLabel("Ready.")
            self.lbl_status.setStyleSheet("color: #888; font-size: 11px; font-style: italic; padding-top: 4px; border-top: 1px solid #E0E0E0;")
            layout.addWidget(self.lbl_status)


        def _set_status(self, msg):
            self.lbl_status.setText(msg)

        def on_button1_clicked(self):
            self._set_status("Opening cartography viewer…")
            graph_carto = Map_plotting()
            graph_carto.show()
            graph_carto.exec_()
            self._set_status("Ready.")

        def on_button2_clicked(self):
            self._set_status("Opening line plot viewer…")
            graph_carto_image = Graph_plotting()
            graph_carto_image.show()
            graph_carto_image.exec_()
            self._set_status("Ready.")


        def on_button5_clicked(self):
            self._set_status("Opening save dialog (samples)…")
            dialog = MainClassRawMap.Save_data(self.raw_sample_dict)
            dialog.show()
            self._set_status("Ready.")

        def on_button6_clicked(self):
            self._set_status("Opening save dialog (all data)…")
            dialog = MainClassRawMap.Save_data(self.all_data_dict)
            dialog.show()
            self._set_status("Ready.")

        def on_button8_clicked(self):
            self.close()
