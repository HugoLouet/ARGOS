# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 15:59:22 2026
Author: louet

Figure layout helpers shared by the line-plot and cartography modules
(LAICPMS_graph, LAICPMS_map, XRF_graph, XRF_map) - ARGOS Software.

The dating year labels are drawn just above each axes. Their height
depends on the font, so it is measured, and the title and the margins
are placed from it (in inches/points, not in fractions of the figure,
so a short figure is laid out as well as a tall one).
"""

import matplotlib.transforms as transforms

DATE_LABEL_GID = 'dating_label'
_LABEL_OFFSET_PT = 3   # gap between the top of the axes and the year labels


def date_label_transform(ax):
    """
    x in data coordinates, y in axes coordinates, shifted up by a few
    points: a label drawn at y=1 with va='bottom' sits just above the axes,
    whatever the size of the axes.
    """
    base = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    return transforms.offset_copy(base, fig=ax.figure, y=_LABEL_OFFSET_PT,
                                  units='points')


def date_labels_height_pt(fig, axes):
    """Height (points) taken above the axes by the year labels (0 if none)."""
    renderer = fig.canvas.get_renderer()
    height_px = 0
    for ax in axes:
        for text in ax.texts:
            if text.get_gid() == DATE_LABEL_GID:
                height_px = max(height_px,
                                text.get_window_extent(renderer).height)
    if not height_px:
        return 0
    return height_px * 72 / fig.dpi + _LABEL_OFFSET_PT


def fit_title_above_dates(ax, title, gap_pt=6):
    """
    Set the axes title just above the year labels, and lower the top of the
    plot if the figure has no room left for them.
    """
    fig = ax.figure
    pad = date_labels_height_pt(fig, [ax]) + gap_pt
    ax.set_title(title, pad=pad)
    title_pt = ax.title.get_fontsize() * 1.8
    fig_height_pt = fig.get_size_inches()[1] * 72
    top = 1 - (pad + title_pt) / fig_height_pt
    if fig.subplotpars.top > top:
        fig.subplots_adjust(top=top)


def layout_stacked_maps(fig, axes, title, title_fontsize=14,
                        bottom_in=0.85, tick_in=0.45, title_in=0.45,
                        min_axes_in=0.6, max_height_in=None):
    """
    Lay out maps stacked vertically (one per element).

    Fixed space, in inches: tick labels + x label + button at the bottom,
    the year labels above each map, and the figure title above the first
    map's year labels. The figure is enlarged if the maps would otherwise
    be thinner than ``min_axes_in`` (within ``max_height_in``).
    """
    n = len(axes)
    width, height = fig.get_size_inches()
    labels_in = date_labels_height_pt(fig, axes) / 72
    top_in = labels_in + title_in
    gap_in = tick_in + labels_in + 0.1
    fixed = top_in + bottom_in + gap_in * (n - 1)

    if height - fixed < min_axes_in * n:
        height = fixed + min_axes_in * n
        if max_height_in:
            height = min(height, max_height_in)
        fig.set_size_inches(width, height, forward=True)

    axes_in = max((height - fixed) / n, 0.1)
    fig.subplots_adjust(top=1 - top_in / height, bottom=bottom_in / height,
                        hspace=gap_in / axes_in)
    fig.suptitle(title, fontsize=title_fontsize,
                 y=1 - 0.08 / height, va='top')

