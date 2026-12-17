# -*- coding: utf-8 -*-
"""
Created on Thu Dec ‎10 ‏‎16:19:44 2026
Author : louet
Measurement units of the dendrochemical data — ARGOS Software

The unit of each dataset (ppm for quantified LA-ICP-MS data, cps for
raw intensities) is read once, when the data are loaded, from the
metadata stored by the application in ``DataFrame.attrs['unit']``.
It is then saved in ``units_temp.npy`` so that every module (plots,
tables, exports) can show it, even after operations (merging, means)
that may drop the DataFrame metadata.

Fallbacks when no metadata is found:
  - LA-ICP-MS: a line name containing "_quanti" means quantified data
    (ppm); otherwise the unit is unknown and no unit is shown.
  - XRF (µXRF, ITRAX): XRF data can be quantified or not, so the
    unit is unknown and no unit is shown.
"""

import os
import numpy as np
import pandas as pd

UNITS_FILE = "units_temp.npy"
MIXED = "mixed units"

# Default unit per technique when the data carry no metadata
_DEFAULTS = {"XRF": None, "LA-ICP-MS": None}


def detect_unit(data, technique):
    """
    Return the unit of a loaded dataset (nested dicts of DataFrames).

    Returns the unit string ("ppm", "cps", ...), ``MIXED`` if the
    DataFrames carry different units, or the technique default.
    """
    units = set()
    quanti_names = False

    def walk(obj, name=""):
        nonlocal quanti_names
        if "_quanti" in str(name):
            quanti_names = True
        if isinstance(obj, dict):
            for key, value in obj.items():
                walk(value, key)
        elif isinstance(obj, pd.DataFrame):
            unit = obj.attrs.get("unit")
            if unit:
                units.add(str(unit))

    walk(data)

    if len(units) == 1:
        return units.pop()
    if len(units) > 1:
        return MIXED
    if technique == "LA-ICP-MS" and quanti_names:
        return "ppm"
    return _DEFAULTS.get(technique)


def reset_units():
    """Forget the units of a previous session."""
    if os.path.exists(UNITS_FILE):
        os.remove(UNITS_FILE)


def save_unit(technique, unit):
    """Store the unit of one technique ("XRF" or "LA-ICP-MS")."""
    units = _load_all()
    units[technique] = unit
    np.save(UNITS_FILE, units, allow_pickle=True)


def _load_all():
    try:
        return dict(np.load(UNITS_FILE, allow_pickle=True).item())
    except (FileNotFoundError, OSError, ValueError):
        return {}


def get_unit(technique):
    """Unit of a technique, or its default if it was never saved."""
    return _load_all().get(technique, _DEFAULTS.get(technique))


def technique_of(label):
    """'XRF' or 'LA-ICP-MS' from a suffix/label such as 'Fe_XRF'."""
    if label is None:
        return None
    label = str(label)
    if "LA-ICP-MS" in label or "LAICPMS" in label:
        return "LA-ICP-MS"
    if "XRF" in label:
        return "XRF"
    return None


def quantity(unit):
    """'Concentration' for ppm-like units, 'Intensity' for counts."""
    if unit in ("cps", "counts"):
        return "Intensity"
    if unit in (None, MIXED):
        return "Value"
    return "Concentration"


def unit_suffix(unit):
    """' (ppm)', ' (cps)', ' (mixed units)' or '' if unknown."""
    return f" ({unit})" if unit else ""


def axis_label(unit):
    """e.g. 'Concentration (ppm)' or 'Intensity (cps)'."""
    return quantity(unit) + unit_suffix(unit)