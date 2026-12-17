# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 11:27:38 2026
author: louet

Shared parsing / merging of µEDXRF file names (ARGOS Software).

One single implementation used by:
  - XRF_graph   (line plots)
  - XRF_map     (cartography)
  - save_XRF    (saved .npy files for the Data Analysis module)

It is the XRF counterpart of LAICPMS_merge: names are parsed with the same
rules (sample, orientation, part) and the parts of a core are joined with
the same function (LAICPMS_merge.stitch_parts, Eq. 3), so that a multi-part
core gives exactly the same profile in every module and in both techniques.

Name conventions expected
  - TXT mode   (one file per element):  "2-1_partie_1_Ouest_Al"
        sample "2-1", orientation "Ouest", part "1", element "Al"
        (the element is the last token of the name)
  - Excel mode (one file per sample part, all elements): "1-1_partie_1"
        sample "1-1", orientation None, part "1", element None
"""

import re
from collections import defaultdict

from LAICPMS_merge import _ORIENT_RE, _PART_RE, stitch_parts, sample_id


def parse_xrf_name(name, file_format='txt'):
    """
    Split an XRF file name into (sample, orientation, part, element).

    sample      : text before the first "_" or space
    orientation : 'Nord', 'West'... (capitalised) or None
    part        : string of digits or None
    element     : last token of the name in TXT mode, None in Excel mode
    """
    name = str(name).strip()
    tokens = re.split(r'[_\s]+', name)
    sample = tokens[0]

    m = _ORIENT_RE.search(name)
    orientation = m.group(1).capitalize() if m else None
    m = _PART_RE.search(name)
    part = m.group(1) if m else None
    element = tokens[-1] if file_format != 'excel' and len(tokens) > 1 else None
    return sample, orientation, part, element


def merged_name(sample, orientation, element=None):
    """
    Display name of a merged core, shared by the plots:
      Excel: '2-1_Ouest_merged'      TXT: '2-1_Ouest_merged_Al'
    The element stays the last token and the sample the first one, so the
    usual name parsing (dating, boundary, legends) keeps working.
    """
    sid = sample_id(sample, orientation)
    return f"{sid}_merged_{element}" if element else f"{sid}_merged"


def merge_parts(data_dict):
    """
    Group the parts of each core and join them end to end.

    Parameters
    ----------
    data_dict : dict
        {file name: DataFrame with 'distance(mm)' + data columns}, as
        produced by XRF_quantification (attrs['file_format'] = 'txt' or
        'excel').

    Returns
    -------
    dict
        {(sample, orientation, element): {
            'parts'  : [(part number, file name, DataFrame), ...]
                       sorted by part number (part 1 = bark side),
            'n_parts': number of parts,
            'merged' : the parts joined end to end (Eq. 3); the single
                       DataFrame itself when there is only one part; None
                       when the files have missing or repeated part
                       numbers (they are then not joined)}}
        element is None in Excel mode. Insertion order follows data_dict.
    """
    groups = defaultdict(list)
    for name, df in data_dict.items():
        fmt = getattr(df, 'attrs', {}).get('file_format', 'txt')
        sample, orientation, part, element = parse_xrf_name(name, fmt)
        groups[(sample, orientation, element)].append(
            (int(part) if part else 0, name, df))

    result = {}
    for key, items in groups.items():
        items = sorted(items, key=lambda x: x[0])
        numbers = [p for p, _, _ in items]
        if len(items) == 1:
            merged = items[0][2]
        elif 0 in numbers or len(set(numbers)) < len(numbers):
            # Several files for the same core without distinct part numbers
            # (e.g. names differing by another token): they are not parts
            # of one core, so they are not joined.
            print("XRF merge: not merged (missing or repeated part "
                  f"numbers): {', '.join(n for _, n, _ in items)}")
            merged = None
        else:
            merged = stitch_parts([df for _, _, df in items])
            merged.attrs['source_file'] = 'FUSION'
            merged.attrs['fused_from'] = [
                df.attrs.get('source_file', name) for _, name, df in items
            ]
        result[key] = {'parts': items, 'n_parts': len(items),
                       'merged': merged}
    return result


def strip_part_token(name):
    """
    Remove the "partie_X" / "part_X" token from a file name.

    "2-1_partie_1_Ouest_Al" -> "2-1_Ouest_Al"
    """
    base = re.sub(r'_?(?:partie|part)[_-]?\d+', '', str(name),
                  flags=re.IGNORECASE)
    return re.sub(r'_{2,}', '_', base).strip('_')


def add_merged_parts(data_dict):
    """
    Return a copy of data_dict with the merged cores added.

    Called by XRF_quantification before saving (save_XRF no longer merges).
    The original parts are kept; for each core:
      one part  -> also stored without its part token  ("2-1_Ouest_Al")
      several   -> parts joined end to end, stored as
                   "<name without part token>_merged"  ("2-1_Ouest_Al_merged")
    These keys are the ones save_XRF.create_dictionarie() reads.
    """
    result = dict(data_dict)
    for group in merge_parts(data_dict).values():
        base = strip_part_token(group['parts'][0][1])
        if group['n_parts'] == 1:
            result[base] = group['merged']
        elif group['merged'] is not None:
            result[f"{base}_merged"] = group['merged']
    return result

