# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 14:46:32 2026
Author: louet

Shared parsing / merging of LA-ICP-MS line names (ARGOS Software).

One single implementation used by:
  - LAICPMS_quantification (Excel / CSV export)
  - LAICPMS_graph          (line plots)
  - data_vizualisation     (loading of the .npy files)

The .npy files keep the RAW lines (one DataFrame per ablation line). The
merged lines and the means are derived from them here, on demand, so that
parts measured in different sessions (different .npy files) can still be
merged once the files are loaded together.

Name convention expected, e.g.:  "2-1_Ouest_part1_line_3_quanti"
    sample = "2-1", orientation = "Ouest", part = "1", line = "3"
"""

import re
from collections import defaultdict

import pandas as pd

_ORIENT_RE = re.compile(
    r'(?<![a-zA-Z])(nord|sud|est|ouest|north|south|east|west)(?![a-zA-Z])',
    re.IGNORECASE
)
_PART_RE = re.compile(r'(?:partie|part)[_-]?(\d+)', re.IGNORECASE)
_LINE_RE = re.compile(r'(?:ligne|line)[_-]?(\d+)', re.IGNORECASE)
# "ECH-line_1" -> sample "ECH"
_SAMPLE_SUFFIX_RE = re.compile(r'-(?:ligne|line|partie|part)$', re.IGNORECASE)


def parse_line_name(name):
    """
    Split a line name into (sample, orientation, part, line).

    orientation is capitalised ('Nord', 'West'...), part and line are strings
    of digits. Any of orientation / part / line can be None.
    """
    name = str(name)
    sample = re.split(r'[_\s]+', name.strip())[0]
    sample = _SAMPLE_SUFFIX_RE.sub('', sample)

    m = _ORIENT_RE.search(name)
    orientation = m.group(1).capitalize() if m else None
    m = _PART_RE.search(name)
    part = m.group(1) if m else None
    m = _LINE_RE.search(name)
    line = m.group(1) if m else None
    return sample, orientation, part, line


def sample_id(sample, orientation):
    """'2-1' + 'Ouest' -> '2-1_Ouest' ; '2-1' + None -> '2-1'."""
    return f"{sample}_{orientation}" if orientation else sample


def _keep_attrs(new_df, model_df):
    """Copy the metadata (unit...) lost by concat / groupby."""
    new_df.attrs.update(dict(getattr(model_df, 'attrs', {})))
    return new_df


def stitch_parts(dfs):
    """
    Join the parts of ONE line, already sorted by part number (part 1 = bark).

    Eq. 3: each part is reset to zero, then offset by the cumulative length
    of all preceding parts; the first point of parts 2, 3... is removed to
    avoid a duplicate at the junction. A single part is returned unchanged.
    """
    dfs = list(dfs)
    if len(dfs) > 1:
        offset = 0
        for i in range(len(dfs)):
            part_df = dfs[i].copy()
            d_min = part_df["distance(mm)"].min()
            length = part_df["distance(mm)"].max() - d_min
            part_df["distance(mm)"] += offset - d_min
            if i > 0:
                part_df = part_df.iloc[1:]
            dfs[i] = part_df
            offset += length
    fused = pd.concat(dfs, axis=0, ignore_index=True)
    return _keep_attrs(fused, dfs[0])


def mean_of_lines(dfs):
    """Point-by-point mean of several lines (rows matched by position)."""
    mean_df = pd.concat(dfs).groupby(level=0).mean()
    return _keep_attrs(mean_df, dfs[0])


def merge_lines(data_dict, strict=True):
    """
    Merge the parts of each line and compute the means.

    Parameters
    ----------
    data_dict : dict
        {line name: DataFrame with 'distance(mm)' + one column per element}
    strict : bool
        True  -> ValueError if a name has no 'line'/'ligne' number
        False -> such names are ignored (listed in result['skipped'])

    Returns
    -------
    dict with
        'lines'        : {(sample, orientation, line): parts joined end to end}
        'part_means'   : {(sample, orientation, part): mean of the lines of
                          that part}  (only for names that have a part)
        'sample_means' : {(sample, orientation): mean of the joined lines}
        'skipped'      : [names without line number]
    Insertion order follows the order of data_dict.
    """
    by_line = defaultdict(list)
    by_part = defaultdict(list)
    skipped = []

    for name, df in data_dict.items():
        sample, orientation, part, line = parse_line_name(name)
        if line is None:
            if strict:
                raise ValueError(
                    f"Cannot detect 'line' or 'ligne' in name: {name}")
            skipped.append(name)
            continue
        by_line[(sample, orientation, line)].append(
            (int(part) if part else 0, df))
        by_part[(sample, orientation, part)].append(df)

    lines = {}
    per_sample = defaultdict(list)
    for key, items in by_line.items():
        dfs = [df for _, df in sorted(items, key=lambda x: x[0])]
        fused = stitch_parts(dfs)
        lines[key] = fused
        per_sample[key[:2]].append(fused)

    part_means = {
        key: mean_of_lines(dfs)
        for key, dfs in by_part.items() if key[2] is not None
    }
    sample_means = {key: mean_of_lines(dfs) for key, dfs in per_sample.items()}

    return {
        'lines': lines,
        'part_means': part_means,
        'sample_means': sample_means,
        'skipped': skipped,
    }


# Orientation keywords: French <-> English
_ORIENT_FR = {'north': 'nord', 'south': 'sud', 'east': 'est', 'west': 'ouest'}
_ORIENT_EN = {fr: en for en, fr in _ORIENT_FR.items()}


def boundary_year(boundary_dict, name):
    """
    Sapwood/heartwood boundary year of a sample, or None.

    ``name`` is any sample / line name ('2-1_Ouest_merged',
    '1-2_north_part_1 - line_3', '1-2_North'...). The boundary file may use
    French or English orientations, in any case: '2-1_ouest', '2-1_West'
    and '2-1_WEST' all match. Without orientation, the sample alone is used.
    """
    if not name or not boundary_dict:
        return None
    name = str(name).strip()
    sample = re.split(r'[_\s]+', name)[0]
    table = {str(k).strip().lower(): v for k, v in boundary_dict.items()}

    candidates = []
    m = _ORIENT_RE.search(name)
    if m:
        orient = m.group(1).lower()
        for o in (orient, _ORIENT_FR.get(orient), _ORIENT_EN.get(orient)):
            if o:
                candidates.append(f"{sample}_{o}".lower())
    candidates.append(sample.lower())

    for key in candidates:
        year = table.get(key)
        if year is not None and not pd.isna(year):
            return int(year)
    return None
