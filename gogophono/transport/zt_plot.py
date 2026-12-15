"""Contour figures of zT, laid out for papers.

One panel per material and carrier type: temperature against carrier
concentration, filled by zT, with every panel on the same colour scale and one
colour bar across the top. Materials go down the rows (n- and p-type side by
side) or across the columns (n-type above p-type).

Everything about the figure is set in a YAML file the user edits
(``zt_plot.yaml``), so a figure can be redrawn for another journal or column
width without touching code::

    gogophono-zt --init <parent dir>      # writes zt_plot.yaml listing the structures
    gogophono-zt zt_plot.yaml             # draws it
    gogophono-zt zt_plot.yaml --width double --layout columns

The width is a column count (single, onehalf, double) looked up for the
chosen journal, or a width in mm. The height follows from the panel aspect
ratio unless it is set. Fonts are embedded as TrueType (pdf.fonttype 42),
which most publishers ask for.

zT is recomputed from each structure's AMSET and kappa_L results on every
draw (and analysis/zt/zt.csv rewritten), so the figure always matches the CSV.
A material can instead point at a zT CSV of its own (``path: my_zt.csv``).
"""

import argparse
import copy
import math
import re
import string
import sys
from pathlib import Path

import numpy as np
import yaml

from gogophono.transport import zt

SETTINGS_FILE = "zt_plot.yaml"

# (single, 1.5, double) column widths in mm, from each publisher's artwork
# guidelines. None where the publisher defines no 1.5-column width: the
# midpoint of single and double is used. Check your journal's own guide - a
# few journals in a family differ.
JOURNAL_WIDTHS_MM = {
    "elsevier": (90, 140, 190),
    "nature": (89, 120, 183),     # 1.5 column: 120-136 mm
    "acs": (82.5, None, 177.8),   # 3.25 in, 7 in
    "rsc": (83, None, 171),
    "aip": (85.6, None, 170),     # 3.37 in, 6.69 in
    "aps": (86, None, 178),       # 3.4 in, 7 in
    "ieee": (88.9, None, 181.9),  # 3.5 in, 7.16 in
}
WIDTH_NAMES = {
    "single": 0, "1": 0, "one": 0,
    "onehalf": 1, "1.5": 1, "one-half": 1, "one_and_half": 1,
    "double": 2, "2": 2, "full": 2,
}
COLUMN_NAMES = ("single", "onehalf", "double")
MM_PER_INCH = 25.4
PT_TO_MM = 25.4 / 72

# the default sequential scale: one hue, light to dark (white is zT = 0)
BLUE_RAMP = (
    "#f7fbff", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1",
    "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac",
    "#0f4a96", "#0e3d7e", "#0a2c5c",
)
DEFAULT_CMAP = "gogophono_blues"

FORMATS = ("pdf", "png", "svg", "eps", "tiff", "jpg")

# the figures one settings file draws, in order
FIGURES = ("zt", "electrical_vs_n", "electrical_vs_t", "lattice_thermal")
FIGURE_NAMES = {
    "zt": "zT contours (temperature x concentration)",
    "electrical_vs_n": "sigma, S, PF, kappa_e against concentration at one temperature",
    "electrical_vs_t": "sigma, S, PF, kappa_e against temperature at one concentration",
    "lattice_thermal": "kappa_L, kappa_L/tau^CRTA and tau^CRTA against temperature",
}
ELECTRICAL_QUANTITIES = ("conductivity", "seebeck", "power_factor", "kappa_e", "zt")
LATTICE_QUANTITIES = ("kappa", "kappa_over_tau", "tau")
COMPONENTS = ("xx", "yy", "zz", "iso")
CORNERS = ("upper left", "upper right", "lower left", "lower right")
LINE_STYLES = ("solid", "dashed", "dotted", "dashdot")

# colour-blind-safe (Okabe & Ito) line colours
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

DEFAULTS = {
    "style": "gogophono",
    "materials": [],
    "figures": list(FIGURES),
    "carriers": ["n", "p"],
    "carrier_labels": {"n": "n-type", "p": "p-type"},
    "direction": "iso",
    "kappa_lattice": "rta",
    "layout": "rows",
    "x_axis": "temperature",
    "figure": {
        "journal": "elsevier",
        "width": "single",
        "height_mm": None,
        "panel_aspect": 0.8,
        "font_family": "sans-serif",
        "fonts": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font_size": 7,
        "line_width": 0.6,
        "tick_direction": "out",
        "mirror_ticks": False,
        "dpi": 600,
        "formats": ["pdf", "png"],
        "output": "zT_contour",
        "transparent": False,
    },
    "colour": {
        "fill": "bands",
        "cmap": DEFAULT_CMAP,
        "zt_min": 0.0,
        "zt_max": None,
        "levels": 20,
        "colorbar_label": "$zT$",
        "colorbar_ticks": None,
        "colorbar_ticks_position": "top",
        "colorbar_label_position": "top",
        "colorbar_thickness_mm": 2.5,
    },
    "axes": {
        "temperature_range": None,
        "concentration_range": None,
        "temperature_label": "Temperature (K)",
        "concentration_label": "Carrier concentration (cm$^{-3}$)",
        "temperature_ticks": None,
        "concentration_ticks": None,
    },
    "annotations": {
        "material_labels": "side",
        "label_format": "{material}, {carrier}",
        "label_position": "upper left",
        "label_frame": False,
        "panel_labels": True,
        "panel_label_format": "({})",
        "panel_label_order": "row",
        "bold_letters": True,
        "contour_lines": True,
        "contour_levels": "ticks",
        "contour_colour": "black",
        "contour_width": 0.3,
        "contour_opacity": 0.45,
        "line_labels": False,
        "mark_max": True,
        "max_value": True,
        "max_format": "{:.2f}",
        "missing_text": "no {carrier} data",
    },
    "lines": {
        "width": 0.8,
        "material_colours": list(OKABE_ITO),
        "axis_colours": {"xx": "#0072B2", "yy": "#D55E00", "zz": "#009E73", "iso": "#000000"},
        "carrier_lines": {"n": "solid", "p": "dashed"},
        "component_labels": {"xx": "$xx$", "yy": "$yy$", "zz": "$zz$", "iso": "average"},
        "grid": True,
        "legend": "top",
        "legend_frame": False,
    },
    "quantity_labels": {
        "conductivity": r"$\sigma$ (S cm$^{-1}$)",
        "seebeck": r"$|S|$ ($\mathrm{\mu}$V K$^{-1}$)",
        "power_factor": r"$S^2\sigma$ (mW m$^{-1}$ K$^{-2}$)",
        "kappa_e": r"$\kappa_\mathrm{e}$ (W m$^{-1}$ K$^{-1}$)",
        "zt": "$zT$",
        "kappa": r"$\kappa_\mathrm{L}$ (W m$^{-1}$ K$^{-1}$)",
        "kappa_over_tau": r"$\kappa_\mathrm{L}/\tau^\mathrm{CRTA}$ (W m$^{-1}$ K$^{-1}$ ps$^{-1}$)",
        "tau": r"$\tau^\mathrm{CRTA}$ (ps)",
    },
    "electrical_vs_n": {
        "temperature": 300.0,
        "quantities": ["conductivity", "seebeck", "power_factor", "kappa_e"],
        "direction": "iso",
        "columns": 2,
        "concentration_range": None,
        "log_y": ["conductivity"],
        "limits": {},
        "width": None,
        "panel_aspect": 0.75,
        "output": "electrical_vs_concentration",
    },
    "electrical_vs_t": {
        "concentration": 1.0e20,
        "quantities": ["conductivity", "seebeck", "power_factor", "kappa_e"],
        "direction": "iso",
        "columns": 2,
        "temperature_range": None,
        "log_y": [],
        "limits": {},
        "width": None,
        "panel_aspect": 0.75,
        "output": "electrical_vs_temperature",
    },
    "lattice_thermal": {
        "quantities": ["kappa", "kappa_over_tau", "tau"],
        "components": ["xx", "yy", "zz", "iso"],
        "temperature_range": None,
        "limits": {},
        "width": None,
        "panel_aspect": 0.75,
        "output": "kappa_lattice",
    },
}

# A style is a set of defaults: every value in the settings file still wins.
# 'group' follows the group's ZT-Calc-Workflow figures (smooth viridis with red
# labelled contours, doping on x, p-type first, Calibri 8 pt, ticks in on all
# sides, (a) p-type X boxes), with what went wrong there put right: the colour
# bar keeps its thickness in mm whatever the rows and columns, its label sits
# beside it unrotated, contour levels follow the data, and labels only appear
# on the outer panels.
STYLES = {
    "gogophono": {},
    "group": {
        "carriers": ["p", "n"],
        "x_axis": "concentration",
        "figure": {
            "width": "onehalf",
            "panel_aspect": 0.9,
            "fonts": ["Calibri", "Carlito", "Arial", "DejaVu Sans"],
            "font_size": 8,
            "line_width": 0.5,
            "tick_direction": "in",
            "mirror_ticks": True,
            "dpi": 300,
        },
        "colour": {
            "fill": "smooth",
            "cmap": "viridis",
            "colorbar_label": "$ZT$",
            "colorbar_ticks_position": "bottom",
            "colorbar_label_position": "left",
            "colorbar_thickness_mm": 4.0,
        },
        "axes": {
            "temperature_label": "$T$ [K]",
            "concentration_label": "Doping level $n$ [cm$^{-3}$]",
        },
        "annotations": {
            "material_labels": "inside",
            "label_format": "{carrier} {material}",
            "label_position": "lower left",
            "label_frame": True,
            "bold_letters": False,
            "contour_levels": "auto",
            "contour_colour": "red",
            "contour_width": 0.5,
            "contour_opacity": 1.0,
            "line_labels": True,
            "mark_max": False,
            "max_value": False,
        },
        "lines": {
            "width": 0.5,
            "material_colours": ["blue", "red", "green", "black", "magenta", "darkorange"],
            "axis_colours": {"xx": "blue", "yy": "red", "zz": "green", "iso": "black"},
            "carrier_lines": {"p": "solid", "n": "dashed"},
            "component_labels": {"xx": "$xx$", "yy": "$yy$", "zz": "$zz$", "iso": "ave"},
            "legend": "inside",
            "legend_frame": True,
        },
        "quantity_labels": {
            "conductivity": r"$\sigma$ [S cm$^{-1}$]",
            "seebeck": r"$|S|$ [$\mathrm{\mu}$V K$^{-1}$]",
            "power_factor": r"$S^2\sigma$ (PF) [mW m$^{-1}$ K$^{-2}$]",
            "kappa_e": r"$\kappa_\mathrm{el}$ [W m$^{-1}$ K$^{-1}$]",
            "zt": "$ZT$",
            "kappa": r"$\kappa$ [W m$^{-1}$ K$^{-1}$]",
            "kappa_over_tau": r"$\kappa/\tau^\mathrm{CRTA}$ [W m$^{-1}$ K$^{-1}$ ps$^{-1}$]",
            "tau": r"$\tau^\mathrm{CRTA}$ [ps]",
        },
    },
}
STYLE_NAMES = {
    "gogophono": "banded blues, temperature on x, values and max marked",
    "group": "the group's ZT-Calc-Workflow look: smooth viridis, red labelled contours",
}
# what switching style keeps: the data, not the look
STYLE_KEEPS = ("materials", "figures", "carriers", "carrier_labels", "direction", "kappa_lattice")


def style_defaults(style="gogophono"):
    """:data:`DEFAULTS` with a style's own values over them."""
    if style not in STYLES:
        raise ValueError(f"style: '{style}' - use one of {', '.join(STYLES)}")
    return _merge(DEFAULTS, STYLES[style])


# The settings file, written from a style's values: (key path, comment) rows,
# ('#', text) comment lines, ('', '') blank lines and ('[', section) headers.
TEMPLATE_HEADER = """\
# zT contour and transport figures - gogophono
#
# Edit this file, then redraw with:   gogophono-zt {name}
# Any setting can be left out: the style's default is used.
# Text can use matplotlib maths: SrTiO$_3$, Bi$_2$Te$_3$, $\\kappa$.

# One entry per material, in the order they are plotted. 'path' is the
# structure folder (relative to this file) - its AMSET and kappa_L results are
# combined into analysis/zt/zt.csv on every draw - or a zT CSV of your own
# (columns carrier, concentration_cm3, temperature_K, zT_iso / zT_mean / ...).
# 'kappa_lattice' can be set per material too.
materials:
{materials}
"""

TEMPLATE_ROWS = [
    ("style", "gogophono | group (the group's ZT-Calc-Workflow look). It sets the\n"
              "defaults; a value written below still wins. The menu's 'Style'\n"
              "option rewrites the look settings for you."),
    ("figures", "drawn by 'gogophono-zt': zt | electrical_vs_n |\n"
                "electrical_vs_t | lattice_thermal"),
    ("carriers", "the panels / lines per material, in order (one is fine)"),
    ("carrier_labels", None),
    ("direction", "iso (from axis-averaged sigma, S, kappa) | mean (of\n"
                  "the axes' zT) | xx | yy | zz | max (largest axis)"),
    ("kappa_lattice", "rta | lbte | wigner (as exported from phono3py)"),
    ("layout", "rows: a material per row, n | p side by side\n"
               "columns: a material per column, n above p"),
    ("x_axis", "temperature | concentration (the other goes on y)"),
    ("", ""),
    ("#", "Shared by every figure"),
    ("[", "figure"),
    ("figure.journal", "{journals}"),
    ("figure.width", "single | onehalf | double, or a width in mm"),
    ("figure.height_mm", "zT figure; null: from panel_aspect"),
    ("figure.panel_aspect", "zT panel height / width"),
    ("figure.font_family", "sans-serif | serif"),
    ("figure.fonts", "first installed is used"),
    ("figure.font_size", "pt; most journals ask for 6-8 pt at print size"),
    ("figure.line_width", "pt, axes and ticks"),
    ("figure.tick_direction", "out | in"),
    ("figure.mirror_ticks", "ticks on the top and right edges too"),
    ("figure.dpi", "raster formats (png, tiff, jpg); 300-600 for line art"),
    ("figure.formats", "{formats}"),
    ("figure.output", "zT figure file name without extension, relative to this file"),
    ("figure.transparent", None),
    ("", ""),
    ("#", "The zT contour figure"),
    ("[", "colour"),
    ("colour.fill", "bands (filled contours) | smooth (shaded between the points)"),
    ("colour.cmap", "{cmap_comment}"),
    ("colour.zt_min", None),
    ("colour.zt_max", "null: the largest zT plotted; set it to share a\n"
                      "scale with another figure (higher values: arrow)"),
    ("colour.levels", "bands: their number, or a list of zT values"),
    ("colour.colorbar_label", None),
    ("colour.colorbar_ticks", "null: automatic, or a list of values"),
    ("colour.colorbar_ticks_position", "top | bottom of the bar"),
    ("colour.colorbar_label_position", "top | left of the bar"),
    ("colour.colorbar_thickness_mm", "kept whatever the number of panels"),
    ("", ""),
    ("[", "axes"),
    ("axes.temperature_range", "[min, max] in K, null: all the data"),
    ("axes.concentration_range", "[min, max] in cm^-3, e.g. [1.0e+18, 1.0e+22]"),
    ("axes.temperature_label", None),
    ("axes.concentration_label", None),
    ("axes.temperature_ticks", "null: automatic, or a list of values"),
    ("axes.concentration_ticks", "null: automatic, or a list of powers of ten, e.g. [16, 18, 20, 22]"),
    ("", ""),
    ("[", "annotations"),
    ("annotations.material_labels", "side (beside each row / above each column) | inside | none"),
    ("annotations.label_format", "inside labels: {material} and {carrier} are filled in"),
    ("annotations.label_position", "upper left | upper right | lower left | lower right"),
    ("annotations.label_frame", "a black frame round the label (else no edge)"),
    ("annotations.panel_labels", "(a), (b), ... on every figure"),
    ("annotations.panel_label_format", "{} is the letter: '{}' gives a, b (Nature style)"),
    ("annotations.panel_label_order", "row: across then down | column: down then across"),
    ("annotations.bold_letters", None),
    ("annotations.contour_lines", "lines of equal zT"),
    ("annotations.contour_levels", "ticks (at the colour bar ticks) | auto (a few round\n"
                                   "values inside the data) | a list of zT values"),
    ("annotations.contour_colour", None),
    ("annotations.contour_width", "pt"),
    ("annotations.contour_opacity", "0-1"),
    ("annotations.line_labels", "write their values on them"),
    ("annotations.mark_max", "a star at each panel's largest zT"),
    ("annotations.max_value", "and its value"),
    ("annotations.max_format", None),
    ("annotations.missing_text", None),
    ("", ""),
    ("#", "The line figures (electrical properties, lattice thermal conductivity)"),
    ("[", "lines"),
    ("lines.width", "pt"),
    ("lines.material_colours", "one per material, in order (repeats if fewer)"),
    ("lines.axis_colours", "lattice_thermal: one per tensor component"),
    ("lines.carrier_lines", "solid | dashed | dotted | dashdot"),
    ("lines.component_labels", None),
    ("lines.grid", "light dashed grid lines"),
    ("lines.legend", "top (a strip above the panels) | inside (the emptiest corner)"),
    ("lines.legend_frame", None),
    ("", ""),
    ("[", "quantity_labels"),
    ("quantity_labels.conductivity", None),
    ("quantity_labels.seebeck", None),
    ("quantity_labels.power_factor", None),
    ("quantity_labels.kappa_e", None),
    ("quantity_labels.zt", None),
    ("quantity_labels.kappa", None),
    ("quantity_labels.kappa_over_tau", None),
    ("quantity_labels.tau", None),
    ("", ""),
    ("#", "quantities: conductivity | seebeck | power_factor | kappa_e | zt"),
    ("#", "limits: {quantity: [min, max]}, a quantity left out is automatic"),
    ("[", "electrical_vs_n"),
    ("electrical_vs_n.temperature", "K; the nearest calculated temperature is used"),
    ("electrical_vs_n.quantities", "one panel each"),
    ("electrical_vs_n.direction", "iso | xx | yy | zz"),
    ("electrical_vs_n.columns", "panels per row"),
    ("electrical_vs_n.concentration_range", "[min, max] in cm^-3, null: all the data"),
    ("electrical_vs_n.log_y", "quantities drawn on a log scale"),
    ("electrical_vs_n.limits", None),
    ("electrical_vs_n.width", "null: figure.width; or single | onehalf | double | mm"),
    ("electrical_vs_n.panel_aspect", None),
    ("electrical_vs_n.output", None),
    ("", ""),
    ("[", "electrical_vs_t"),
    ("electrical_vs_t.concentration", "cm^-3; the nearest calculated concentration is used"),
    ("electrical_vs_t.quantities", None),
    ("electrical_vs_t.direction", "iso | xx | yy | zz"),
    ("electrical_vs_t.columns", None),
    ("electrical_vs_t.temperature_range", "[min, max] in K, null: all the data"),
    ("electrical_vs_t.log_y", None),
    ("electrical_vs_t.limits", None),
    ("electrical_vs_t.width", None),
    ("electrical_vs_t.panel_aspect", None),
    ("electrical_vs_t.output", None),
    ("", ""),
    ("#", "A material per column. kappa_over_tau and tau are the constant relaxation-"),
    ("#", "time analysis of the RTA run (analysis/lattice_thermal/kappa_crta_vs_T.csv)."),
    ("[", "lattice_thermal"),
    ("lattice_thermal.quantities", "kappa | kappa_over_tau | tau, one row each"),
    ("lattice_thermal.components", "xx | yy | zz | iso"),
    ("lattice_thermal.temperature_range", "[min, max] in K, null: all the data"),
    ("lattice_thermal.limits", "null limits fit the curves above a fifth of the top\n"
                               "temperature (kappa and tau diverge as T -> 0)"),
    ("lattice_thermal.width", None),
    ("lattice_thermal.panel_aspect", None),
    ("lattice_thermal.output", None),
]


# ---------------------------------------------------------------------------
# settings


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _carrier_label(settings, carrier):
    return settings["carrier_labels"].get(carrier, f"{carrier}-type")


def validate(settings, need_materials=True):
    """Raise ValueError naming every setting that cannot be used.

    ``need_materials`` False allows an empty list, as while a figure is being
    set up in the menu.
    """
    problems = []
    if need_materials and not settings["materials"]:
        problems.append("materials: list at least one material")
    for i, material in enumerate(settings["materials"]):
        if not isinstance(material, dict) or not material.get("path"):
            problems.append(f"materials[{i}]: give a 'path'")
        elif material.get("kappa_lattice", settings["kappa_lattice"]) not in zt.KAPPA_MODES:
            problems.append(f"materials[{i}].kappa_lattice: one of {', '.join(zt.KAPPA_MODES)}")
    carriers = settings["carriers"]
    if not carriers or any(c not in ("n", "p") for c in carriers):
        problems.append("carriers: a list of n and/or p")
    if settings["direction"] not in zt.DIRECTIONS:
        problems.append(f"direction: one of {', '.join(zt.DIRECTIONS)}")
    if settings["kappa_lattice"] not in zt.KAPPA_MODES:
        problems.append(f"kappa_lattice: one of {', '.join(zt.KAPPA_MODES)}")
    if settings["layout"] not in ("rows", "columns"):
        problems.append("layout: rows or columns")
    if settings["x_axis"] not in ("temperature", "concentration"):
        problems.append("x_axis: temperature or concentration")
    fig = settings["figure"]
    try:
        figure_width_mm(fig)
    except ValueError as exc:
        problems.append(str(exc))
    for fmt in fig["formats"]:
        if str(fmt).lower().lstrip(".") not in FORMATS:
            problems.append(f"figure.formats: {fmt} is not one of {', '.join(FORMATS)}")
    if settings["annotations"]["material_labels"] not in ("side", "inside", "none", None, False):
        problems.append("annotations.material_labels: side, inside or none")
    colour = settings["colour"]
    if colour["zt_max"] is not None and colour["zt_max"] <= colour["zt_min"]:
        problems.append("colour.zt_max must be above colour.zt_min")
    if settings.get("style") not in STYLES:
        problems.append(f"style: one of {', '.join(STYLES)}")
    figures = settings["figures"]
    if not isinstance(figures, list) or any(f not in FIGURES for f in figures):
        problems.append(f"figures: a list of {', '.join(FIGURES)}")
    choices = [
        ("colour.fill", colour["fill"], ("bands", "smooth")),
        ("colour.colorbar_ticks_position", colour["colorbar_ticks_position"], ("top", "bottom")),
        ("colour.colorbar_label_position", colour["colorbar_label_position"], ("top", "left")),
        ("figure.tick_direction", fig["tick_direction"], ("in", "out")),
        ("annotations.label_position", settings["annotations"]["label_position"], CORNERS),
    ]
    for name, value, allowed in choices:
        if value not in allowed:
            problems.append(f"{name}: one of {', '.join(allowed)}")
    contour_levels = settings["annotations"]["contour_levels"]
    if not (contour_levels in ("ticks", "auto") or _is_numbers(contour_levels)):
        problems.append("annotations.contour_levels: ticks, auto or a list of zT values")
    problems.extend(_line_problems(settings))
    if problems:
        raise ValueError("zT figure settings:\n  " + "\n  ".join(problems))


def _is_numbers(value, length=None):
    return (
        isinstance(value, (list, tuple)) and len(value) > 0
        and (length is None or len(value) == length)
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    )


def _line_problems(settings):
    """What is wrong with the line figures' settings."""
    problems = []
    lines = settings["lines"]
    if not lines["material_colours"]:
        problems.append("lines.material_colours: give at least one colour")
    if lines["legend"] not in ("top", "inside"):
        problems.append("lines.legend: top or inside")
    for carrier, style in (lines["carrier_lines"] or {}).items():
        if style not in LINE_STYLES:
            problems.append(f"lines.carrier_lines.{carrier}: one of {', '.join(LINE_STYLES)}")
    sections = (
        ("electrical_vs_n", ELECTRICAL_QUANTITIES),
        ("electrical_vs_t", ELECTRICAL_QUANTITIES),
        ("lattice_thermal", LATTICE_QUANTITIES),
    )
    for name, allowed in sections:
        section = settings[name]
        quantities = section["quantities"]
        if not quantities or any(q not in allowed for q in quantities):
            problems.append(f"{name}.quantities: a list of {', '.join(allowed)}")
        for q in section.get("log_y") or []:
            if q not in allowed:
                problems.append(f"{name}.log_y: {q} is not one of {', '.join(allowed)}")
        for q, limit in (section.get("limits") or {}).items():
            if q not in allowed:
                problems.append(f"{name}.limits: {q} is not one of {', '.join(allowed)}")
            elif limit is not None and not (_is_numbers(limit, 2) and limit[0] < limit[1]):
                problems.append(f"{name}.limits.{q}: [min, max] or null")
        if "direction" in section and section["direction"] not in COMPONENTS:
            problems.append(f"{name}.direction: one of {', '.join(COMPONENTS)}")
        if "columns" in section and not (
            isinstance(section["columns"], int) and section["columns"] >= 1
        ):
            problems.append(f"{name}.columns: a whole number of at least 1")
        for key in ("temperature_range", "concentration_range"):
            value = section.get(key)
            if value is not None and not (_is_numbers(value, 2) and 0 <= value[0] < value[1]):
                problems.append(f"{name}.{key}: [min, max] or null")
        if section.get("width") is not None:
            try:
                figure_width_mm({**settings["figure"], "width": section["width"]})
            except ValueError as exc:
                problems.append(f"{name}.{exc}")
        if not (isinstance(section["panel_aspect"], (int, float)) and section["panel_aspect"] > 0):
            problems.append(f"{name}.panel_aspect: a number above 0")
    if not isinstance(settings["electrical_vs_n"]["temperature"], (int, float)):
        problems.append("electrical_vs_n.temperature: a temperature in K")
    concentration = settings["electrical_vs_t"]["concentration"]
    if not (isinstance(concentration, (int, float)) and concentration > 0):
        problems.append("electrical_vs_t.concentration: a concentration in cm^-3")
    components = settings["lattice_thermal"]["components"]
    if not components or any(c not in COMPONENTS for c in components):
        problems.append(f"lattice_thermal.components: a list of {', '.join(COMPONENTS)}")
    return problems


_EXPONENT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$")


def _numbers(value):
    """``value`` with strings such as '1e18' made floats: YAML 1.1 (PyYAML)
    reads a number in exponent form without a decimal point as text."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    if isinstance(value, str) and _EXPONENT.match(value.strip()):
        return float(value)
    return value


def load_settings(path, need_materials=True, quiet=False):
    """The settings in ``path`` over its style's defaults (:data:`DEFAULTS`
    with the :data:`STYLES` entry over them)."""
    path = Path(path)
    data = _numbers(yaml.safe_load(path.read_text()) or {})
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping of settings")
    unknown = sorted(set(data) - set(DEFAULTS))
    if unknown and not quiet:
        print(f"WARNING: {path.name}: unknown setting(s) ignored: {', '.join(unknown)}")
    style = data.get("style", "gogophono")
    # an unknown style is reported by validate(), with everything else
    settings = _merge(style_defaults(style) if style in STYLES else DEFAULTS, data)
    validate(settings, need_materials)
    return settings


def figure_width_mm(figure):
    """The figure width in mm from ``figure.width`` and ``figure.journal``."""
    width = figure["width"]
    # 1, 1.5 and 2 are column counts (YAML reads 'width: 1.5' as a number)
    if isinstance(width, (int, float)) and not isinstance(width, bool) and width in (1, 1.5, 2):
        width = {1: "single", 1.5: "onehalf", 2: "double"}[width]
    name = str(width).strip().lower()
    if name not in WIDTH_NAMES:
        try:
            mm = float(name.removesuffix("mm"))
        except ValueError:
            mm = None
        if mm is not None:
            if not 20 <= mm <= 500:
                raise ValueError(f"figure.width: {width} mm is not a plausible width")
            return mm
    if name not in WIDTH_NAMES:
        raise ValueError(
            f"figure.width: '{width}' - use single, onehalf, double or a width in mm"
        )
    journal = str(figure["journal"]).lower()
    if journal not in JOURNAL_WIDTHS_MM:
        raise ValueError(
            f"figure.journal: '{figure['journal']}' - use one of "
            f"{', '.join(JOURNAL_WIDTHS_MM)}, or give the width in mm"
        )
    single, onehalf, double = JOURNAL_WIDTHS_MM[journal]
    index = WIDTH_NAMES[name]
    if index == 1 and onehalf is None:
        return (single + double) / 2
    return float((single, onehalf, double)[index])


def describe_widths():
    lines = ["Column widths (mm): single / 1.5 / double"]
    for journal, (single, onehalf, double) in JOURNAL_WIDTHS_MM.items():
        mid = f"{onehalf:g}" if onehalf else f"({(single + double) / 2:g}, midpoint)"
        lines.append(f"  {journal:9s} {single:g} / {mid} / {double:g}")
    return "\n".join(lines)


def _yaml_value(value):
    """One value as YAML text, lists and mappings in flow style."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        # 1.0e+20, not 1e+20: YAML 1.1 readers (PyYAML) take the latter as text
        text = repr(value)
        if "e" in text and "." not in text.split("e")[0]:
            mantissa, exponent = text.split("e")
            text = f"{mantissa}.0e{exponent}"
        return text
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_yaml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_yaml_value(v)}" for k, v in value.items()) + "}"
    return _yaml_str(str(value))


def _nested(values, dotted):
    for key in dotted.split("."):
        values = values[key]
    return values


_COMMENT_COLUMN = 28
_LONG_VALUE = 48


def template_text(materials, name=SETTINGS_FILE, kappa_lattice="rta", style="gogophono",
                  values=None):
    """A commented settings file listing ``materials`` (path, label) pairs,
    with every setting at ``style``'s default (or taken from ``values``, a
    full settings dict)."""
    if values is None:
        values = style_defaults(style)
        values["style"] = style
        values["kappa_lattice"] = kappa_lattice
    if materials:
        entries = "\n".join(
            f"  - path: {path}\n    label: {_yaml_str(label)}" for path, label in materials
        )
    else:
        entries = "  - path: MyStructure       # a structure folder\n    label: My material"
    placeholders = {
        "{journals}": " | ".join(JOURNAL_WIDTHS_MM),
        "{formats}": " | ".join(FORMATS),
        "{cmap_comment}": "any matplotlib name: viridis, magma, cividis, Blues, ... or "
                          + DEFAULT_CMAP,
    }
    lines = [TEMPLATE_HEADER.format(name=name, materials=entries).rstrip("\n")]
    for key, comment in TEMPLATE_ROWS:
        if key == "":
            lines.append("")
        elif key == "#":
            lines.append(f"# {comment}")
        elif key == "[":
            lines.append(f"{comment}:")
        else:
            depth = key.count(".")
            text = f"{'  ' * depth}{key.rsplit('.', 1)[-1]}: {_yaml_value(_nested(values, key))}"
            if not comment:
                lines.append(text)
                continue
            for placeholder, filled in placeholders.items():
                comment = comment.replace(placeholder, filled)
            first, *rest = comment.split("\n")
            if len(text) + 2 > _LONG_VALUE:
                # a long value: its comment goes above it
                lines.extend(f"{'  ' * depth}# {part}" for part in (first, *rest))
                lines.append(text)
                continue
            column = max(_COMMENT_COLUMN, len(text) + 2)
            lines.append(f"{text.ljust(column)}# {first}")
            lines.extend(f"{' ' * column}# {more}" for more in rest)
    return "\n".join(lines) + "\n"


def _yaml_str(text):
    return yaml.safe_dump(text, default_style=None, width=1000).strip().removesuffix("...").strip()


def discover_materials(parent_dir):
    """(relative path, label) of each structure under ``parent_dir`` with any
    zT input, in folder order."""
    from gogophono.workflow import workflow

    parent_dir = Path(parent_dir)
    found = []
    for struct_dir in workflow._optimised_structure_dirs(parent_dir):
        opt_path = zt.find_opt_final(struct_dir)
        has_data = zt.validate_opt_dir(opt_path) and (
            zt.transport_csv_path(opt_path).is_file() or zt.zt_csv_path(opt_path).is_file()
        )
        if has_data:
            found.append((Path(struct_dir).relative_to(parent_dir).as_posix(), struct_dir.name))
    return found


def write_template(parent_dir, path=None, overwrite=False, kappa_lattice="rta",
                   style="gogophono"):
    """Write a settings file for the structures under ``parent_dir``; returns
    its path (an existing file is kept unless ``overwrite``)."""
    path = Path(path) if path else Path(parent_dir) / SETTINGS_FILE
    if path.exists() and not overwrite:
        return path
    materials = discover_materials(parent_dir)
    path.write_text(template_text(materials, path.name, kappa_lattice, style))
    return path


# ---------------------------------------------------------------------------
# data


def material_rows(material, settings, base_dir):
    """The zT rows of one material, or None (with the reason printed)."""
    path = Path(material["path"])
    if not path.is_absolute():
        path = Path(base_dir) / path
    label = material.get("label") or path.stem
    if path.is_file():
        return zt.read_zt_csv(path)
    if not path.is_dir():
        print(f"WARNING: {label}: {path} does not exist - drawn as empty panels.")
        return None
    opt_path = zt.find_opt_final(path)
    if not zt.validate_opt_dir(opt_path):
        print(f"WARNING: {label}: no optimised structure in {path} - drawn as empty panels.")
        return None
    mode = material.get("kappa_lattice", settings["kappa_lattice"])
    rows = zt.zt_collect(opt_path, mode, quiet=True)
    if rows:
        return rows
    existing = zt.zt_csv_path(opt_path)
    if existing.is_file():
        print(f"NOTE: {label}: using the existing {existing} (its inputs are missing).")
        return zt.read_zt_csv(existing)
    zt.zt_collect(opt_path, mode)  # prints what is missing
    print(f"WARNING: {label}: no zT yet - drawn as empty panels.")
    return None


def panel_grid(rows, carrier, direction, t_range=None, n_range=None):
    """(temperatures, log10 concentrations, zT[conc, T]) for one carrier, or None.

    Missing points are NaN (left blank in the figure).
    """
    points = {}
    for row in rows or ():
        if row.get("carrier") != carrier:
            continue
        T = row["temperature_K"]
        log_n = round(math.log10(row["concentration_cm3"]), 3)
        if t_range and not t_range[0] - 1e-6 <= T <= t_range[1] + 1e-6:
            continue
        if n_range and not (
            math.log10(n_range[0]) - 1e-3 <= log_n <= math.log10(n_range[1]) + 1e-3
        ):
            continue
        try:
            points[(log_n, T)] = zt.zt_value(row, direction)
        except KeyError as exc:
            raise ValueError(f"the zT data has no column {exc} for direction '{direction}'")
    if not points:
        return None
    temperatures = np.array(sorted({t for _, t in points}))
    logs = np.array(sorted({n for n, _ in points}))
    grid = np.full((len(logs), len(temperatures)), np.nan)
    t_index = {t: j for j, t in enumerate(temperatures)}
    n_index = {n: i for i, n in enumerate(logs)}
    for (log_n, T), value in points.items():
        grid[n_index[log_n], t_index[T]] = value
    return temperatures, logs, grid


# ---------------------------------------------------------------------------
# drawing


def _colormap(name):
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    if name == DEFAULT_CMAP:
        return LinearSegmentedColormap.from_list(DEFAULT_CMAP, BLUE_RAMP)
    try:
        return matplotlib.colormaps[name]
    except KeyError:
        raise ValueError(f"colour.cmap: '{name}' is not a matplotlib colour map")


def _installed_fonts(fonts):
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in fonts if f in names]


def _rc(settings):
    """matplotlib rc settings for the figure's fonts and lines."""
    fig = settings["figure"]
    size = fig["font_size"]
    lw = fig["line_width"]
    family = fig["font_family"]
    fonts = _installed_fonts(fig["fonts"])
    if fig["fonts"] and not fonts:
        print(
            f"NOTE: none of the fonts {', '.join(fig['fonts'])} is installed - "
            "matplotlib's default is used."
        )
    rc = {
        "font.family": family,
        "font.size": size,
        "axes.labelsize": size,
        "axes.titlesize": size,
        "xtick.labelsize": size,
        "ytick.labelsize": size,
        "legend.fontsize": size,
        "axes.linewidth": lw,
        "xtick.major.width": lw,
        "ytick.major.width": lw,
        "xtick.minor.width": lw * 0.75,
        "ytick.minor.width": lw * 0.75,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": fig["tick_direction"],
        "ytick.direction": fig["tick_direction"],
        "hatch.linewidth": 0.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": fig["dpi"],
    }
    if fonts:
        rc[f"font.{family}"] = fonts
    if family == "serif":
        rc["mathtext.fontset"] = "stix"
    elif fonts:
        rc["mathtext.fontset"] = "custom"
        rc["mathtext.rm"] = fonts[0]
        rc["mathtext.it"] = f"{fonts[0]}:italic"
        rc["mathtext.bf"] = f"{fonts[0]}:bold"
    else:
        rc["mathtext.fontset"] = "dejavusans"
    return rc


def _levels(settings, data_max):
    """The band edges (bands fill), or the scale's two ends (smooth fill)."""
    colour = settings["colour"]
    levels = colour["levels"]
    if colour["fill"] == "smooth":
        low = float(colour["zt_min"])
        high = colour["zt_max"]
        if high is None:
            high = data_max if data_max is not None and data_max > low else low + 1.0
        return np.array([low, float(high)])
    if isinstance(levels, (list, tuple)):
        levels = np.array(sorted(float(v) for v in levels))
        if len(levels) < 2:
            raise ValueError("colour.levels: give at least two values")
        return levels
    low = float(colour["zt_min"])
    high = colour["zt_max"]
    if high is None:
        high = data_max if data_max is not None and data_max > low else low + 1.0
    return np.linspace(low, float(high), int(levels) + 1)


def _panel_order(settings):
    """[(row, col, material index, carrier)] for the layout."""
    materials = range(len(settings["materials"]))
    carriers = settings["carriers"]
    if settings["layout"] == "rows":
        return [(m, c, m, carrier) for m in materials for c, carrier in enumerate(carriers)]
    return [(c, m, m, carrier) for m in materials for c, carrier in enumerate(carriers)]


def _figure_size_mm(settings, nrows, ncols):
    """(width, height, panel height) in mm: the height from the panel aspect,
    with margins estimated from the font size; constrained layout fits the
    rest. The panel height sets the colour bar's share of the height."""
    fig = settings["figure"]
    width = figure_width_mm(fig)
    em = fig["font_size"] * PT_TO_MM
    side = settings["annotations"]["material_labels"] == "side"
    left = 6.5 * em
    right = (2.0 * em) if side else 1.0 * em
    gap = 1.2 * em
    top = settings["colour"]["colorbar_thickness_mm"] + 4.0 * em + (1.6 * em)
    bottom = 4.0 * em
    if fig["height_mm"]:
        height = float(fig["height_mm"])
        panel_h = max((height - top - bottom - (nrows - 1) * gap) / nrows, 5.0)
        return width, height, panel_h
    panel_w = (width - left - right - (ncols - 1) * gap) / ncols
    panel_h = panel_w * fig["panel_aspect"]
    return width, top + nrows * panel_h + (nrows - 1) * gap + bottom, panel_h


def _format_power(value, _pos=None):
    return f"$10^{{{int(round(value))}}}$"


def _style_axis(axis, kind, settings, ticks, room_em=None):
    """Tick placement; ``room_em`` (the panel width in font heights) thins
    the ticks of a narrow x axis so neighbouring panels' labels never meet."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator

    if kind == "concentration":
        if ticks:
            axis.set_major_locator(FixedLocator([float(t) for t in ticks]))
        else:
            nbins = 4 if room_em is None else int(min(4, max(2, room_em / 4.5)))
            axis.set_major_locator(MaxNLocator(nbins=nbins, integer=True))
        axis.set_major_formatter(FuncFormatter(_format_power))
        axis.set_minor_locator(MultipleLocator(1))
    else:
        if ticks:
            axis.set_major_locator(FixedLocator([float(t) for t in ticks]))
        else:
            # a label such as '1000' is ~2.5 font heights wide, plus a gap
            nbins = 4 if room_em is None else int(min(4, max(2, room_em / 4.5)))
            axis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 4, 5, 10]))


def _mark_max(ax, x, y, grid, settings, xlim, ylim):
    from matplotlib import patheffects

    notes = settings["annotations"]
    if np.all(np.isnan(grid)):
        return
    i, j = np.unravel_index(np.nanargmax(grid), grid.shape)
    value = grid[i, j]
    px, py = (x[j], y[i]) if settings["x_axis"] == "temperature" else (y[i], x[j])
    size = settings["figure"]["font_size"]
    if notes["mark_max"]:
        ax.plot(
            px, py, marker="*", ms=size * 0.9, mfc="white", mec="black", mew=0.4,
            clip_on=False, zorder=5,
        )
    if notes["max_value"]:
        # put the value on the side of the star away from the nearest edges
        right = (px - xlim[0]) > 0.6 * (xlim[1] - xlim[0])
        upper = (py - ylim[0]) > 0.6 * (ylim[1] - ylim[0])
        offset = (-4 if right else 4, -4 if upper else 4)
        ax.annotate(
            notes["max_format"].format(value), (px, py), xytext=offset,
            textcoords="offset points", ha="right" if right else "left",
            va="top" if upper else "bottom", fontsize=size, color="black",
            path_effects=[patheffects.withStroke(linewidth=1.5, foreground="white")],
            zorder=6,
        )


def draw(settings, base_dir, data=None):
    """Draw the figure; returns the matplotlib Figure.

    ``data`` maps material index to its zT rows (read from each material's
    path when not given).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    validate(settings)
    materials = settings["materials"]
    carriers = settings["carriers"]
    direction = settings["direction"]
    axes_cfg = settings["axes"]
    notes = settings["annotations"]
    t_range = axes_cfg["temperature_range"]
    n_range = axes_cfg["concentration_range"]

    if data is None:
        data = {i: material_rows(m, settings, base_dir) for i, m in enumerate(materials)}
    grids = {
        (i, carrier): panel_grid(data.get(i), carrier, direction, t_range, n_range)
        for i in range(len(materials)) for carrier in carriers
    }
    present = [g for g in grids.values() if g is not None]
    if not present:
        raise ValueError("no zT data to plot for any material - see the messages above")
    data_max = max(float(np.nanmax(g[2])) for g in present if not np.all(np.isnan(g[2])))
    levels = _levels(settings, data_max)
    cmap = _colormap(settings["colour"]["cmap"])
    norm = Normalize(vmin=levels[0], vmax=levels[-1])
    extend = "max" if data_max > levels[-1] + 1e-12 else "neither"

    t_all = np.concatenate([g[0] for g in present])
    n_all = np.concatenate([g[1] for g in present])
    t_lim = tuple(t_range) if t_range else (t_all.min(), t_all.max())
    n_lim = (
        (math.log10(n_range[0]), math.log10(n_range[1])) if n_range
        else (n_all.min(), n_all.max())
    )
    temperature_on_x = settings["x_axis"] == "temperature"
    xlim, ylim = (t_lim, n_lim) if temperature_on_x else (n_lim, t_lim)

    layout_rows = settings["layout"] == "rows"
    nrows, ncols = (
        (len(materials), len(carriers)) if layout_rows else (len(carriers), len(materials))
    )
    width_mm, height_mm, panel_h_mm = _figure_size_mm(settings, nrows, ncols)
    fig_cfg = settings["figure"]
    em = fig_cfg["font_size"] * PT_TO_MM

    with plt.rc_context(_rc(settings)):
        fig = plt.figure(
            figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH),
            layout="constrained",
        )
        # the colour bar has its own row, spanning every column, so it lines
        # up with the panels whatever the figure's shape
        thickness = settings["colour"]["colorbar_thickness_mm"]
        gs = fig.add_gridspec(
            nrows + 1, ncols, height_ratios=[thickness / panel_h_mm] + [1] * nrows
        )
        axes = np.empty((nrows, ncols), dtype=object)
        for r in range(nrows):
            for c in range(ncols):
                first = axes[0, 0] if (r or c) else None
                axes[r, c] = fig.add_subplot(gs[r + 1, c], sharex=first, sharey=first)
        cax = fig.add_subplot(gs[0, :], label="<colorbar>")
        # padding round labels and the gap between panels in mm, so they stay
        # the same however large the figure is
        pad = 0.6 * em / MM_PER_INCH
        fig.get_layout_engine().set(
            w_pad=pad, h_pad=pad, wspace=2.0 * em / width_mm, hspace=1.2 * em / height_mm
        )
        panel_mm = (width_mm - 8 * em) / ncols
        mappable = None
        order = _panel_order(settings)
        if notes["panel_label_order"] == "column":
            order = sorted(order, key=lambda p: (p[1], p[0]))
        else:
            order = sorted(order, key=lambda p: (p[0], p[1]))
        for k, (r, c, m, carrier) in enumerate(order):
            ax = axes[r, c]
            material = materials[m]
            label = material.get("label") or Path(material["path"]).stem
            grid = grids[(m, carrier)]
            # a hatch shows where there is no data, so a gap never reads as zT = 0
            ax.patch.set_facecolor("white")
            ax.patch.set_hatch("////")
            ax.patch.set_edgecolor("0.78")
            if grid is not None:
                temps, logs, values = grid
                X, Y, Z = (temps, logs, values) if temperature_on_x else (logs, temps, values.T)
                if Z.shape[0] >= 2 and Z.shape[1] >= 2:
                    mappable = _fill(ax, X, Y, Z, settings, levels, cmap, norm, extend)
                    if notes["contour_lines"]:
                        _contours(ax, X, Y, Z, settings, levels, fig_cfg)
                    _mark_max(ax, temps, logs, values, settings, xlim, ylim)
                else:
                    _missing(ax, "too few points to contour", fig_cfg)
            else:
                _missing(
                    ax, notes["missing_text"].format(
                        carrier=_carrier_label(settings, carrier), material=label),
                    fig_cfg,
                )
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            _style_axis(ax.xaxis, settings["x_axis"], settings,
                        axes_cfg[f"{settings['x_axis']}_ticks"], panel_mm / em)
            other = "concentration" if temperature_on_x else "temperature"
            _style_axis(ax.yaxis, other, settings, axes_cfg[f"{other}_ticks"])
            mirror = bool(fig_cfg["mirror_ticks"])
            ax.tick_params(which="both", top=mirror, right=mirror)

            # the panel letter, and with 'inside' labels the material and
            # carrier after it, in one box in the chosen corner
            parts = []
            if notes["panel_labels"]:
                parts.append(panel_letter(settings, k))
            if notes["material_labels"] == "inside":
                parts.append(notes["label_format"].format(
                    material=label, carrier=_carrier_label(settings, carrier)))
            if parts:
                corner_label(ax, " ".join(parts), settings, notes["label_position"])

        if notes["material_labels"] != "inside":
            _headers(axes, settings, layout_rows, em)

        for ax in axes.flat:
            ax.label_outer()
        x_label = axes_cfg[f"{settings['x_axis']}_label"]
        y_label = axes_cfg[("concentration" if temperature_on_x else "temperature") + "_label"]
        fig.supxlabel(x_label, fontsize=fig_cfg["font_size"])
        fig.supylabel(y_label, fontsize=fig_cfg["font_size"])

        if mappable is None:
            raise ValueError("no panel has enough points to contour")
        colour = settings["colour"]
        cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend)
        cax.xaxis.set_ticks_position(colour["colorbar_ticks_position"])
        if colour["colorbar_label_position"] == "left":
            # beside the bar and upright, so a thin bar never squeezes it
            cax.set_ylabel(
                colour["colorbar_label"], fontsize=fig_cfg["font_size"], rotation=0,
                ha="right", va="center", labelpad=3,
            )
        else:
            cax.xaxis.set_label_position("top")
            cbar.set_label(colour["colorbar_label"], fontsize=fig_cfg["font_size"])
        cbar.set_ticks(_tick_values(settings, levels))
        cbar.ax.tick_params(length=2, width=fig_cfg["line_width"],
                            direction=fig_cfg["tick_direction"])
        cbar.outline.set_linewidth(fig_cfg["line_width"])
        _hold_colorbar_thickness(fig, gs, cax, axes[0, 0], thickness, nrows, height_mm)
    return fig


def _hold_colorbar_thickness(fig, gs, cax, panel, thickness_mm, nrows, height_mm):
    """Make the colour bar ``thickness_mm`` thick, whatever the rows, columns
    and labels: lay the figure out, measure a panel, set the bar's share of the
    height from it and lay out again (twice, as the margins move a little)."""
    for _ in range(2):
        fig.draw_without_rendering()
        panel_mm = panel.get_position().height * height_mm
        bar_mm = cax.get_position().height * height_mm
        if panel_mm <= 0 or abs(bar_mm - thickness_mm) < 0.05:
            return
        gs.set_height_ratios([thickness_mm / panel_mm] + [1] * nrows)


def _fill(ax, X, Y, Z, settings, levels, cmap, norm, extend):
    """Colour a panel: filled bands, or smooth (Gouraud) shading between the
    points. Returns the mappable for the colour bar."""
    if settings["colour"]["fill"] == "smooth":
        # cells touching a missing point are left out (the hatch shows)
        mesh = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, shading="gouraud",
                             rasterized=False)
        return mesh
    cs = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, norm=norm, extend=extend)
    # bands drawn edge to edge, so PDF viewers show no white seams
    cs.set_edgecolor("face")
    cs.set_linewidth(0.05)
    return cs


def contour_values(settings, levels):
    """The zT values of the contour lines (before trimming to each panel)."""
    from matplotlib.ticker import MaxNLocator

    spec = settings["annotations"]["contour_levels"]
    if isinstance(spec, (list, tuple)):
        return sorted(float(v) for v in spec)
    if spec == "auto":
        values = MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]).tick_values(levels[0], levels[-1])
        return [float(v) for v in values]
    return _tick_values(settings, levels)


def _contours(ax, X, Y, Z, settings, levels, fig_cfg):
    notes = settings["annotations"]
    top = np.nanmax(Z)
    inside = [v for v in contour_values(settings, levels) if levels[0] < v < top]
    if not inside:
        return
    lines = ax.contour(
        X, Y, Z, levels=inside, colors=notes["contour_colour"],
        linewidths=notes["contour_width"], alpha=notes["contour_opacity"],
    )
    if notes["line_labels"]:
        ax.clabel(
            lines, fmt=lambda v: f"{v:g}", inline=True,
            fontsize=max(fig_cfg["font_size"] - 1, 5),
        )


_CORNER_XY = {
    "upper left": (0.03, 0.96, "left", "top"),
    "upper right": (0.97, 0.96, "right", "top"),
    "lower left": (0.03, 0.04, "left", "bottom"),
    "lower right": (0.97, 0.04, "right", "bottom"),
}


def panel_letter(settings, k):
    """The k-th panel letter, formatted (bold unless switched off)."""
    notes = settings["annotations"]
    letter = notes["panel_label_format"].format(_letter(k))
    if notes["bold_letters"] and "$" not in letter:
        return r"$\mathbf{" + letter.replace(" ", r"\ ") + "}$"
    return letter


def corner_label(ax, text, settings, corner):
    """A label in a box in one corner of a panel."""
    x, y, ha, va = _CORNER_XY[corner]
    notes = settings["annotations"]
    fig_cfg = settings["figure"]
    if notes["label_frame"]:
        box = dict(boxstyle="square,pad=0.3", fc="white", ec="black",
                   lw=fig_cfg["line_width"], alpha=0.85)
    else:
        box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fig_cfg["font_size"], zorder=7, bbox=box)


def _tick_values(settings, levels):
    from matplotlib.ticker import MaxNLocator

    ticks = settings["colour"]["colorbar_ticks"]
    if ticks:
        return [float(t) for t in ticks]
    values = MaxNLocator(nbins=5).tick_values(levels[0], levels[-1])
    return [float(v) for v in values if levels[0] - 1e-12 <= v <= levels[-1] + 1e-12]


def _letter(k):
    letters = string.ascii_lowercase
    return letters[k] if k < 26 else letters[k // 26 - 1] + letters[k % 26]


def _missing(ax, text, fig_cfg):
    ax.text(
        0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
        fontsize=fig_cfg["font_size"], color="0.35",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"),
    )


def _headers(axes, settings, layout_rows, em):
    """Carrier types above the top row and materials beside each row (rows
    layout), or materials above and carrier types beside (columns layout)."""
    materials = settings["materials"]
    carriers = settings["carriers"]
    top = [_carrier_label(settings, c) for c in carriers]
    side = [m.get("label") or Path(m["path"]).stem for m in materials]
    if not layout_rows:
        top, side = side, top
    show_side = settings["annotations"]["material_labels"] == "side" or not layout_rows
    show_top = settings["annotations"]["material_labels"] == "side" or layout_rows
    if show_top:
        for c, text in enumerate(top):
            axes[0, c].set_title(text, fontsize=settings["figure"]["font_size"], pad=2)
    if show_side:
        for r, text in enumerate(side):
            ax = axes[r, -1]
            ax.annotate(
                text, xy=(1, 0.5), xycoords="axes fraction", xytext=(3, 0),
                textcoords="offset points", rotation=270, ha="left", va="center",
                fontsize=settings["figure"]["font_size"],
            )


def save(fig, settings, base_dir, output=None):
    """Write the figure in every format asked for; returns the paths.
    ``output`` (a stem relative to ``base_dir``) defaults to figure.output."""
    fig_cfg = settings["figure"]
    stem = Path(output or fig_cfg["output"])
    if not stem.is_absolute():
        stem = Path(base_dir) / stem
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in fig_cfg["formats"]:
        fmt = str(fmt).lower().lstrip(".")
        path = stem.with_suffix(f".{fmt}")
        kwargs = {"dpi": fig_cfg["dpi"], "transparent": fig_cfg["transparent"]}
        if fmt == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, format=fmt, **kwargs)
        paths.append(path)
    return paths


def output_of(name, settings):
    """The file stem a figure is saved to."""
    return settings["figure"]["output"] if name == "zt" else settings[name]["output"]


def draw_named(name, settings, base_dir, cache=None):
    """Draw one of :data:`FIGURES`; ``cache`` shares the zT rows between them
    (so each material's zt.csv is written once per draw)."""
    from gogophono.transport import line_plots

    cache = {} if cache is None else cache
    if name == "zt":
        data = {}
        for i, material in enumerate(settings["materials"]):
            if ("zt", i) not in cache:
                cache[("zt", i)] = material_rows(material, settings, base_dir)
            data[i] = cache[("zt", i)]
        return draw(settings, base_dir, data)
    if name == "electrical_vs_n":
        return line_plots.draw_electrical(settings, base_dir, "n", cache)
    if name == "electrical_vs_t":
        return line_plots.draw_electrical(settings, base_dir, "t", cache)
    if name == "lattice_thermal":
        return line_plots.draw_lattice(settings, base_dir, cache)
    raise ValueError(f"unknown figure '{name}' - one of {', '.join(FIGURES)}")


def plot_from_file(path, overrides=None, figures=None):
    """Load ``path``, apply ``overrides`` (a settings dict), draw and save
    each figure in ``figures`` (default: the file's ``figures`` list).

    A figure that cannot be drawn is reported and the rest still are; a
    ValueError is raised only when none could be. Returns the written paths.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    path = Path(path)
    settings = _merge(load_settings(path), overrides or {})
    validate(settings)
    names = list(figures or settings["figures"])
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        raise ValueError(f"unknown figure(s) {', '.join(unknown)} - one of {', '.join(FIGURES)}")
    cache, written, errors = {}, [], []
    for name in names:
        # text is laid out again when saved, so the fonts must still be set then
        with plt.rc_context(_rc(settings)):
            try:
                fig = draw_named(name, settings, path.parent, cache)
            except ValueError as exc:
                errors.append(f"{name}: {exc}" if not str(exc).startswith(name) else str(exc))
                continue
            try:
                paths = save(fig, settings, path.parent, output_of(name, settings))
            finally:
                plt.close(fig)
        written.extend(paths)
        if name == "zt":
            width = figure_width_mm(settings["figure"])
            what = (f"zT figure ({width:g} mm wide, {settings['layout']}, "
                    f"{settings['direction']} zT, {settings['style']} style)")
        else:
            what = f"{name} figure ({FIGURE_NAMES[name]})"
        print(f"{what} written to:")
        for p in paths:
            print(f"  {p}")
    if errors and not written:
        raise ValueError("\n".join(errors))
    for error in errors:
        print(f"ERROR: {error}")
    return written


# ---------------------------------------------------------------------------
# command line


def _parse_width(text):
    try:
        return float(text)
    except ValueError:
        return text


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="gogophono-zt",
        description="Draw zT contour and transport figures from gogophono's AMSET and "
                    "phono3py results.",
        epilog=describe_widths(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("settings", nargs="?", default=SETTINGS_FILE,
                        help=f"the figure settings (default {SETTINGS_FILE})")
    parser.add_argument("--init", metavar="PARENT_DIR",
                        help="write a settings file listing the structures under PARENT_DIR")
    parser.add_argument("--force", action="store_true",
                        help="with --init: overwrite an existing settings file")
    parser.add_argument("--width", type=_parse_width,
                        help="single, onehalf, double, or a width in mm")
    parser.add_argument("--journal", choices=sorted(JOURNAL_WIDTHS_MM))
    parser.add_argument("--layout", choices=("rows", "columns"))
    parser.add_argument("--direction", choices=zt.DIRECTIONS)
    parser.add_argument("--format", dest="formats", action="append", choices=FORMATS,
                        help="output format (repeat for several)")
    parser.add_argument("--output", help="zT figure file name without extension")
    parser.add_argument("--figure", dest="figures", action="append",
                        choices=(*FIGURES, "all"),
                        help="draw only this figure (repeat for several; default: the "
                             "file's 'figures' list)")
    parser.add_argument("--style", choices=tuple(STYLES),
                        help="with --init: the style the new file starts from")
    args = parser.parse_args(argv)

    if args.init:
        parent = Path(args.init)
        if not parent.is_dir():
            parser.error(f"{parent} is not a folder")
        target = parent / SETTINGS_FILE if args.settings == SETTINGS_FILE else Path(args.settings)
        existed = target.exists()
        path = write_template(parent, target, overwrite=args.force,
                              style=args.style or "gogophono")
        if existed and not args.force:
            print(f"{path} already exists - left as it is (--force to overwrite).")
        else:
            found = discover_materials(parent)
            print(f"Wrote {path} with {len(found)} material(s). Edit it, then run:")
            print(f"  gogophono-zt {path}")
        return 0

    overrides = {"figure": {}}
    if args.width is not None:
        overrides["figure"]["width"] = args.width
    if args.journal:
        overrides["figure"]["journal"] = args.journal
    if args.formats:
        overrides["figure"]["formats"] = args.formats
    if args.output:
        overrides["figure"]["output"] = args.output
    for key in ("layout", "direction"):
        if getattr(args, key):
            overrides[key] = getattr(args, key)
    settings_path = Path(args.settings)
    if not settings_path.is_file():
        parser.error(
            f"{settings_path} not found - write one with: gogophono-zt --init <parent dir>"
        )
    figures = args.figures
    if figures and "all" in figures:
        figures = list(FIGURES)
    try:
        plot_from_file(settings_path, overrides, figures)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
