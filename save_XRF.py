# -*- coding: utf-8 -*-
"""
XRF Data Saving Module
Created on Tue June 23 09:27:36 2026
Author: Miléna

Description:
    This module handles the saving of quantified µEDXRF data after the
    user has selected the chemical elements of interest.

    The workflow is as follows:
      1. Receive the XRF data from XRF_quantification, with the merged
         multi-part cores already added (XRF_merge.add_merged_parts).
      2. Detect file format mode (TXT or Excel) based on DataFrame attrs.
      3. Build a clean dictionary mapping each sample to a sub-dictionary:
         {sample: {"Mean": df, "line_1": df, "line_2": df, ...}}
         where each DataFrame has columns: [distance, elt1, elt2, ...].
      4. Prompt the user to save the result as a .npy file.

    The parts are merged by XRF_quantification, not here: see XRF_merge.
    Names with French and English orientation keywords
    (Nord/Sud/Est/Ouest, North/South/East/West) and part numbering
    ("part_1", "part_2", etc.) are handled for both TXT and Excel modes.
"""

import re
import pandas as pd
import numpy as np

from PyQt5.QtWidgets import (
    QWidget, QFileDialog, QMessageBox)
from collections import defaultdict


# Name-parsing helpers

def _get_partie(name):
    """Return the part number of a sample name, or None."""
    match = re.search(r'(?:partie|part)[_-]?(\d+)', name, re.IGNORECASE)
    return match.group(1) if match else None


def _strip_merged(name):
    """Remove the trailing "_merged" suffix if present."""
    if name.lower().endswith('_merged'):
        return name[:-len('_merged')]
    return name


def _get_orientation(name):
    """
    Return the orientation keyword (Nord, Sud, Est, Ouest, …) found in
    the name, capitalized, or None.
    """
    match = re.search(
        r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
        name, re.IGNORECASE
    )
    return match.group(1).capitalize() if match else None


# Metadata copied to every saved DataFrame so that the visualisation
# modules can show the unit (ppm or cps) of the data
_UNIT_ATTRS = ('unit', 'unit_type', 'unit_input', 'file_format')


def _unit_metadata(df):
    """
    Unit metadata of a DataFrame, in the same form as the LA-ICP-MS
    files: unit, quantified, data_type (+ the XRF import details).
    """
    meta = {k: df.attrs[k] for k in _UNIT_ATTRS if k in df.attrs}
    unit = meta.get('unit')
    if unit:
        quantified = unit != 'cps'
        meta['quantified'] = quantified
        meta['data_type'] = 'concentration' if quantified else 'intensity'
    return meta


class Save_data_XRF(QWidget):
    """
    Widget for saving quantified XRF data into a structured dictionary.

    The final dictionary has the structure:
        {sample_name: {"Mean": df[distance, elt1, elt2, ...],
                        "line_1":  df[distance, elt1, elt2, ...],
                        "line_2":  df[distance, elt1, elt2, ...],
                        ...}}

    Merged multi-part samples (added by XRF_quantification) are included
    alongside the individual parts, using the key suffix "_merged".

    Attributes
    ----------
    data_XRF_quanti : dict[str, pd.DataFrame]
        Data received from XRF_quantification (parts + merged cores).
    mode : str
        Detection mode: 'txt' or 'excel' based on file_format attrs.
    dict_sample_element : defaultdict[str, list[str]]
        Mapping of sample name → list of selected chemical elements.
    final_dict : dict[str, dict[str, pd.DataFrame]]
        Final structured dictionary ready for saving.

    Methods
    -------
    create_dictionarie():
        Build the final structured dictionary for export.
    initUI():
        Display the save confirmation dialog and file picker.
    """

    def __init__(self, data_XRF_quanti=None):
        """
        Initialise the widget: receive the data, detect mode, and build UI.

        Parameters
        ----------
        data_XRF_quanti : dict, optional
            {name: DataFrame}, with the merged cores already added by
            XRF_quantification (XRF_merge.add_merged_parts). If omitted,
            the temporary file ``quanti_sample_temporaire_XRF.npy`` is read
            as it is (parts only, no merged cores).
        """
        super().__init__()
        if data_XRF_quanti is None:
            data_XRF_quanti = np.load(
                'quanti_sample_temporaire_XRF.npy', allow_pickle=True
            ).item()
        self.data_XRF_quanti = data_XRF_quanti

        # Detect mode based on loaded files
        formats = [df.attrs.get('file_format', 'txt')
                   for df in self.data_XRF_quanti.values()]
        self.mode = 'excel' if all(f == 'excel' for f in formats) else 'txt'

        self.dict_sample_element = defaultdict(list)
        self.sample_dfs = {}
    
        for name, df in self.data_XRF_quanti.items():
            if self.mode == 'excel':
                self.sample_dfs[name] = df
                for col in df.columns:
                    if col != 'distance(mm)' \
                            and col not in self.dict_sample_element[name]:
                        self.dict_sample_element[name].append(col)
            else:
                if name.endswith('_merged'):
                    # "2-1_Ouest_Al_merged"
                    #   -> stem "2-1_Ouest_Al"
                    #   -> group "2-1_Ouest_merged", element "Al"
                    stem = name[:-len('_merged')]
                    group, element = stem.rsplit('_', 1)
                    group += '_merged'
                else:
                    # "2-1_partie_1_Ouest_Al"
                    #   -> group "2-1_partie_1_Ouest", element "Al"
                    group, element = name.rsplit('_', 1)
                self.sample_dfs.setdefault(group, {})[element] = df
                if element not in self.dict_sample_element[group]:
                    self.dict_sample_element[group].append(element)

        self.initUI()

    # Dictionary Creation Method

    def create_dictionarie(self):
        """
        Build the final structured dictionary for saving.

        For each sample: one entry per part, plus one entry for the
        fused series ("..._merged"). No NaN padding: elements whose row
        count differs from the reference are skipped with a warning.
        """
        self.final_dict = {}
        skipped_elements = []

        for sample, list_element in self.dict_sample_element.items():
            # Extract base name, part number, orientation
            name = re.split(r'[_\s]+', sample)[0]  # e.g. "9-1"
            part = _get_partie(sample)
            orientation = _get_orientation(sample)
            is_merged = sample.lower().endswith('_merged')

            # Build sample tag for final dictionary
            if is_merged:
                spl_tag = f"{name}_{orientation}_merged" if orientation \
                    else f"{name}_merged"
            elif part:
                spl_tag = f"{name}_{orientation}_part_{part}" if orientation \
                    else f"{name}_part_{part}"
            else:
                spl_tag = f"{name}_{orientation}" if orientation \
                    else f"{name}"

            clean_dict = {}  # One sub-dictionary per sample
            source_df = None  # DataFrame whose unit metadata is kept

            if self.mode == 'excel':
                # Excel mode: one file contains all elements
                df_sample = self.sample_dfs.get(sample)
                if df_sample is None:
                    continue
                source_df = df_sample

                col_dist = df_sample["distance(mm)"]
                clean_dict['Mean'] = pd.DataFrame(col_dist)

                line_cols = [c for c in df_sample.columns if re.search(
                    r'(?:line|ligne)[_-]?(\d+)', c, re.IGNORECASE)]
                # if line_cols:
                #     self.nbr_line = max(int(m.group(1)) for m in (
                #         re.search(r'(?:line|ligne)[_-]?(\d+)', c,
                #                   re.IGNORECASE) for c in line_cols
                #     ) if m)
                # else:
                #     self.nbr_line = 1

                # for i in range(1, self.nbr_line + 1):
                #     clean_dict[f"line_{i}"] = pd.DataFrame(col_dist)

                element_cols = [
                    c for c in df_sample.columns
                    if c != 'distance(mm)' and c not in line_cols
                ]
                for elt in element_cols:
                    for col_name in clean_dict.keys():
                        clean_dict[col_name][elt] = df_sample[elt].values

            else:
                # TXT mode: one file per element — DataFrames were stored
                # by reference in sample_dfs, no key reconstruction here.
                dfs_elements = self.sample_dfs.get(sample, {})
                if not dfs_elements:
                    continue

                # Reference = the first element; every element kept in
                # this entry must have exactly the same length
                ref_elt = next(iter(dfs_elements))
                df_first = dfs_elements[ref_elt]
                ref_len = len(df_first)
                source_df = df_first

                # Number of scan lines from the reference
                last_col = str(df_first.columns[-1])
                nbr_line = re.search(
                    r'(?:line|ligne)[_-]?(\d+)', last_col, re.IGNORECASE)
                self.nbr_line = int(nbr_line.group(1)) if nbr_line else 1

                col_dist = df_first["distance(mm)"]
                clean_dict['Mean'] = pd.DataFrame(col_dist)
                for i in range(1, self.nbr_line + 1):
                    clean_dict[f"line_{i}"] = pd.DataFrame(col_dist)

                # Fill each entry with element data
                for elt, df_donnees in dfs_elements.items():
                    n = len(df_donnees)
                    if n != ref_len:
                        skipped_elements.append(
                            f"'{spl_tag}' – element '{elt}' skipped "
                            f"({n} rows vs {ref_len})"
                        )
                        continue
                    for column in df_donnees.columns:
                        if column == "distance(mm)":
                            continue
                        if column not in clean_dict:
                            continue
                        clean_dict[column][elt] = df_donnees[column].values

            # The DataFrames above are rebuilt from scratch, which drops
            # their metadata: copy the unit (ppm / cps) back onto each one
            if source_df is not None:
                meta = _unit_metadata(source_df)
                for df_out in clean_dict.values():
                    df_out.attrs.update(meta)

            self.final_dict[spl_tag] = clean_dict

        if skipped_elements:
            QMessageBox.warning(
                self,
                "Save",
                "Some elements were skipped because their number of rows "
                "did not match the reference:\n\n"
                + "\n".join(skipped_elements)
            )

    # UI Method

    def initUI(self):
        """
        Display the save confirmation dialog and file picker.

        Asks the user whether they want to save the selected data.
        If yes, opens a file picker for the destination .npy file,
        builds the final dictionary, and saves it.
        """
        self.setWindowTitle("Save")
        self.setGeometry(300, 300, 300, 200)
        self.setStyleSheet("font: 10pt Palatino")

        # Ask the user if they want to save
        button_reply = QMessageBox.question(
            self,
            "Save",
            "Do you want to save the selected data?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if button_reply == QMessageBox.Yes:
            # Open a file picker for the destination
            options = QFileDialog.Options()
            options |= QFileDialog.DontUseNativeDialog
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save as",
                "./",
                "NPY files (*.npy)",
                options=options
            )

            if file_path:
                # Build the final dictionary and save
                self.create_dictionarie()
                np.save(file_path, self.final_dict)
                self.close()