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

DEFAULTS = {
    "materials": [],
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
        "dpi": 600,
        "formats": ["pdf", "png"],
        "output": "zT_contour",
        "transparent": False,
    },
    "colour": {
        "cmap": DEFAULT_CMAP,
        "zt_min": 0.0,
        "zt_max": None,
        "levels": 20,
        "colorbar_label": "$zT$",
        "colorbar_ticks": None,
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
        "panel_labels": True,
        "panel_label_format": "({})",
        "panel_label_order": "row",
        "contour_lines": True,
        "line_labels": False,
        "mark_max": True,
        "max_value": True,
        "max_format": "{:.2f}",
        "missing_text": "no {carrier} data",
    },
}

TEMPLATE = """\
# zT contour figure - gogophono
#
# Edit this file, then redraw with:   gogophono-zt {name}
# Any setting can be left out: the default (shown here) is used.
# Text can use matplotlib maths: SrTiO$_3$, Bi$_2$Te$_3$, $\\kappa$.

# One entry per material, in the order they are plotted. 'path' is the
# structure folder (relative to this file) - its AMSET and kappa_L results are
# combined into analysis/zt/zt.csv on every draw - or a zT CSV of your own
# (columns carrier, concentration_cm3, temperature_K, zT_iso / zT_mean / ...).
# 'kappa_lattice' can be set per material too.
materials:
{materials}
carriers: [n, p]            # the panels per material, in order (one is fine)
carrier_labels: {{n: n-type, p: p-type}}
direction: iso              # iso (from axis-averaged sigma, S, kappa) | mean (of
                            # the axes' zT) | xx | yy | zz | max (largest axis)
kappa_lattice: {kappa:<13}# rta | lbte | wigner (as exported from phono3py)
layout: rows                # rows: a material per row, n | p side by side
                            # columns: a material per column, n above p
x_axis: temperature         # temperature | concentration (the other goes on y)

figure:
  journal: elsevier         # {journals}
  width: single             # single | onehalf | double, or a width in mm
  height_mm: null           # null: from panel_aspect
  panel_aspect: 0.8         # panel height / width
  font_family: sans-serif   # sans-serif | serif
  fonts: [Arial, Helvetica, Liberation Sans, DejaVu Sans]  # first installed is used
  font_size: 7              # pt; most journals ask for 6-8 pt at print size
  line_width: 0.6           # pt, axes and ticks
  tick_direction: out       # out | in
  dpi: 600                  # raster formats (png, tiff, jpg); 300-600 for line art
  formats: [pdf, png]       # {formats}
  output: zT_contour        # file name without extension, relative to this file
  transparent: false

colour:
  cmap: {cmap}       # or any matplotlib name: viridis, magma, cividis, Blues, ...
  zt_min: 0.0
  zt_max: null              # null: the largest zT plotted; set it to share a
                            # scale with another figure (higher values: arrow)
  levels: 20                # number of filled bands, or a list of zT values
  colorbar_label: $zT$
  colorbar_ticks: null      # null: automatic, or a list of values
  colorbar_thickness_mm: 2.5

axes:
  temperature_range: null   # [min, max] in K, null: all the data
  concentration_range: null # [min, max] in cm^-3, e.g. [1.0e+18, 1.0e+22]
  temperature_label: Temperature (K)
  concentration_label: Carrier concentration (cm$^{{-3}}$)
  temperature_ticks: null   # null: automatic, or a list of values
  concentration_ticks: null # null: automatic, or a list of powers of ten, e.g. [16, 18, 20, 22]

annotations:
  material_labels: side     # side (beside each row / above each column) | inside | none
  panel_labels: true        # (a), (b), ...
  panel_label_format: ({{}})  # {{}} is the letter: '{{}}' gives a, b (Nature style)
  panel_label_order: row    # row: across then down | column: down then across
  contour_lines: true       # thin lines at the colour bar ticks
  line_labels: false        # write their values on them
  mark_max: true            # a star at each panel's largest zT
  max_value: true           # and its value
  max_format: "{{:.2f}}"
  missing_text: no {{carrier}} data
"""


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
    if problems:
        raise ValueError("zT figure settings:\n  " + "\n  ".join(problems))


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
    """The settings in ``path`` over :data:`DEFAULTS`."""
    path = Path(path)
    data = _numbers(yaml.safe_load(path.read_text()) or {})
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping of settings")
    unknown = sorted(set(data) - set(DEFAULTS))
    if unknown and not quiet:
        print(f"WARNING: {path.name}: unknown setting(s) ignored: {', '.join(unknown)}")
    settings = _merge(DEFAULTS, data)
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


def template_text(materials, name=SETTINGS_FILE, kappa_lattice="rta"):
    """A commented settings file listing ``materials`` (path, label) pairs."""
    if materials:
        entries = "\n".join(
            f"  - path: {path}\n    label: {_yaml_str(label)}" for path, label in materials
        )
    else:
        entries = "  - path: MyStructure       # a structure folder\n    label: My material"
    return TEMPLATE.format(
        name=name,
        materials=entries,
        journals=" | ".join(JOURNAL_WIDTHS_MM),
        formats=" | ".join(FORMATS),
        cmap=DEFAULT_CMAP,
        kappa=kappa_lattice,
    )


def _yaml_str(text):
    return yaml.safe_dump(text, default_style=None).strip().removesuffix("...").strip()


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


def write_template(parent_dir, path=None, overwrite=False, kappa_lattice="rta"):
    """Write a settings file for the structures under ``parent_dir``; returns
    its path (an existing file is kept unless ``overwrite``)."""
    path = Path(path) if path else Path(parent_dir) / SETTINGS_FILE
    if path.exists() and not overwrite:
        return path
    materials = discover_materials(parent_dir)
    path.write_text(template_text(materials, path.name, kappa_lattice))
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
    colour = settings["colour"]
    levels = colour["levels"]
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
        pad = 1.0 * em / MM_PER_INCH
        fig.get_layout_engine().set(w_pad=pad, h_pad=pad, wspace=0.04, hspace=0.04)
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
                    cs = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, norm=norm, extend=extend)
                    # bands drawn edge to edge, so PDF viewers show no white seams
                    cs.set_edgecolor("face")
                    cs.set_linewidth(0.05)
                    mappable = cs
                    if notes["contour_lines"]:
                        line_values = _tick_values(settings, levels)
                        inside = [v for v in line_values if levels[0] < v < np.nanmax(Z)]
                        if inside:
                            lines = ax.contour(
                                X, Y, Z, levels=inside, colors="black",
                                linewidths=0.3, alpha=0.45,
                            )
                            if notes["line_labels"]:
                                ax.clabel(
                                    lines, fmt=lambda v: f"{v:g}",
                                    fontsize=max(fig_cfg["font_size"] - 1, 5), inline=True,
                                )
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
            ax.tick_params(which="both", top=False, right=False)

            # the panel letter, and with 'inside' labels the material and
            # carrier after it, in one box in the top-left corner
            parts = []
            if notes["panel_labels"]:
                letter = notes["panel_label_format"].format(_letter(k))
                parts.append(r"$\mathbf{" + letter.replace(" ", r"\ ") + "}$"
                             if "$" not in letter else letter)
            if notes["material_labels"] == "inside":
                parts.append(f"{label}, {_carrier_label(settings, carrier)}")
            if parts:
                ax.text(
                    0.03, 0.96, " ".join(parts), transform=ax.transAxes, ha="left",
                    va="top", fontsize=fig_cfg["font_size"], zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                )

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
        cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
        cbar.set_label(settings["colour"]["colorbar_label"], fontsize=fig_cfg["font_size"])
        cbar.set_ticks(_tick_values(settings, levels))
        cbar.ax.tick_params(length=2, width=fig_cfg["line_width"])
        cbar.outline.set_linewidth(fig_cfg["line_width"])
    return fig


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


def save(fig, settings, base_dir):
    """Write the figure in every format asked for; returns the paths."""
    fig_cfg = settings["figure"]
    stem = Path(fig_cfg["output"])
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


def plot_from_file(path, overrides=None):
    """Load ``path``, apply ``overrides`` (a settings dict), draw and save.

    Returns the written paths.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    path = Path(path)
    settings = _merge(load_settings(path), overrides or {})
    validate(settings)
    # text is laid out again when saved, so the fonts must still be set then
    with plt.rc_context(_rc(settings)):
        fig = draw(settings, path.parent)
        try:
            paths = save(fig, settings, path.parent)
        finally:
            plt.close(fig)
    width = figure_width_mm(settings["figure"])
    print(
        f"zT figure ({width:g} mm wide, {settings['layout']}, {settings['direction']} zT) "
        "written to:"
    )
    for p in paths:
        print(f"  {p}")
    return paths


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
        description="Draw zT contour figures from gogophono's AMSET and phono3py results.",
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
    parser.add_argument("--output", help="output file name without extension")
    args = parser.parse_args(argv)

    if args.init:
        parent = Path(args.init)
        if not parent.is_dir():
            parser.error(f"{parent} is not a folder")
        target = parent / SETTINGS_FILE if args.settings == SETTINGS_FILE else Path(args.settings)
        existed = target.exists()
        path = write_template(parent, target, overwrite=args.force)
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
    try:
        plot_from_file(settings_path, overrides)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
