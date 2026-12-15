"""Line figures of the transport results, drawn from the zT figure's settings.

These are the group's other ZT-Calc-Workflow figures, made from gogophono's own
results so nothing has to be copied or relabelled by hand:

* ``electrical_vs_n``: sigma, |S|, the power factor S^2 sigma, kappa_e (and zT
  if asked) against carrier concentration at one temperature;
* ``electrical_vs_t``: the same against temperature at one concentration;
* ``lattice_thermal``: kappa_L, kappa_L / tau^CRTA and tau^CRTA against
  temperature per tensor component, a material per column (the constant
  relaxation-time analysis of J. M. Skelton, J. Mater. Chem. C 9, 11772
  (2021); written by the phono3py export as kappa_crta_vs_T.csv).

In the electrical figures colour tells the materials apart and the line style
the carrier type (``lines.carrier_lines``). The temperature or concentration
asked for is matched to the nearest calculated one, and a mismatch is
reported. Every setting is in the same zt_plot.yaml as the zT figure (sections
``lines``, ``quantity_labels``, ``electrical_vs_n``, ``electrical_vs_t`` and
``lattice_thermal``), and fonts, widths, ticks and panel letters are shared.
"""

import math
from pathlib import Path

import numpy as np

from gogophono.transport import zt, zt_plot

_DASHES = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}


# ---------------------------------------------------------------------------
# data


def _material_label(material):
    return material.get("label") or Path(material["path"]).stem


def _resolve(material, base_dir):
    path = Path(material["path"])
    return path if path.is_absolute() else Path(base_dir) / path


def electrical_rows(material, index, settings, base_dir, cache, need_zt=False):
    """The AMSET rows (with zT when ``need_zt``) of one material, or None.

    zT rows come from :func:`zt_plot.material_rows` (shared through ``cache``
    with the zT figure, so zt.csv is written once per draw); without zT the
    AMSET transport CSV is read directly, so these figures need no kappa_L.
    """
    path = _resolve(material, base_dir)
    if path.is_file():
        return zt.read_zt_csv(path)
    if need_zt or ("zt", index) in cache:
        if ("zt", index) not in cache:
            cache[("zt", index)] = zt_plot.material_rows(material, settings, base_dir)
        return cache[("zt", index)]
    if not path.is_dir():
        print(f"WARNING: {_material_label(material)}: {path} does not exist.")
        return None
    opt_path = zt.find_opt_final(path)
    transport = zt.transport_csv_path(opt_path) if zt.validate_opt_dir(opt_path) else None
    if transport is None or not transport.is_file():
        print(f"WARNING: {_material_label(material)}: no AMSET transport results yet.")
        return None
    return zt.read_transport_csv(transport)


def quantity(row, name, direction):
    """One row's value of an electrical quantity in the figure's units, or NaN."""
    try:
        sigma = row[f"conductivity_{direction}_S_m"]
        seebeck = row[f"seebeck_{direction}_uV_K"]
        if name == "conductivity":
            return sigma / 100.0  # S/cm
        if name == "seebeck":
            return abs(seebeck)
        if name == "power_factor":
            return sigma * (seebeck * 1e-6) ** 2 * 1e3  # mW/(m K^2)
        if name == "kappa_e":
            return row[f"kappa_e_{direction}_W_mK"]
        if name == "zt":
            return row[f"zT_{direction}"]
    except KeyError:
        return math.nan
    raise ValueError(f"unknown quantity {name}")


def _nearest(values, target, log=False):
    values = sorted(set(values))
    key = (lambda v: abs(math.log10(v) - math.log10(target))) if log else (
        lambda v: abs(v - target))
    return min(values, key=key)


def electrical_series(rows, carrier, along, fixed, settings_section, notes):
    """(x, {quantity: y}) for one carrier along ``along`` ('n' or 't') at the
    calculated point nearest ``fixed``; ``notes`` collects any mismatch."""
    rows = [r for r in rows or () if r.get("carrier") == carrier]
    if not rows:
        return None
    direction = settings_section["direction"]
    if along == "n":
        at = _nearest([r["temperature_K"] for r in rows], fixed)
        if abs(at - fixed) > 1e-6:
            notes.add(f"{at:g} K (nearest to {fixed:g} K)")
        chosen = [r for r in rows if abs(r["temperature_K"] - at) < 1e-6]
        chosen.sort(key=lambda r: r["concentration_cm3"])
        x = np.array([r["concentration_cm3"] for r in chosen])
        window = settings_section.get("concentration_range")
    else:
        at = _nearest([r["concentration_cm3"] for r in rows], fixed, log=True)
        if abs(math.log10(at) - math.log10(fixed)) > 1e-3:
            notes.add(f"{at:.3g} cm^-3 (nearest to {fixed:.3g} cm^-3)")
        chosen = [r for r in rows if abs(math.log10(r["concentration_cm3"]) - math.log10(at)) < 1e-3]
        chosen.sort(key=lambda r: r["temperature_K"])
        x = np.array([r["temperature_K"] for r in chosen])
        window = settings_section.get("temperature_range")
    keep = np.ones(len(x), dtype=bool)
    if window:
        keep = (x >= window[0] * (1 - 1e-9)) & (x <= window[1] * (1 + 1e-9))
    values = {
        q: np.array([quantity(r, q, direction) for r in chosen])[keep]
        for q in settings_section["quantities"]
    }
    return x[keep], values


def lattice_data(material, settings, base_dir):
    """{'T': temperatures, 'kappa': {c: values}, 'kappa_over_tau': ..., 'tau': ...}
    for one material (the CRTA parts only when they can be found), or None."""
    from gogophono.phono3py_calcs import phono3py_process as p3

    path = _resolve(material, base_dir)
    label = _material_label(material)
    if not path.is_dir():
        print(f"WARNING: {label}: no structure folder at {path} - no kappa_L.")
        return None
    opt_path = zt.find_opt_final(path)
    if not zt.validate_opt_dir(opt_path):
        print(f"WARNING: {label}: no optimised structure in {path} - no kappa_L.")
        return None
    mode = material.get("kappa_lattice", settings["kappa_lattice"])
    data = {}
    kappa_csv = zt.kappa_csv_path(opt_path, mode)
    if kappa_csv.is_file():
        temps, kappa = zt.read_kappa_csv(kappa_csv)
        data["kappa"] = (temps, kappa)
    else:
        print(f"WARNING: {label}: no {mode.upper()} kappa_L export ({kappa_csv}).")
    crta = p3.crta_csv_path(opt_path)
    if not crta.is_file():
        # exported before the CRTA analysis existed: make it from the RTA run
        p3.phono3py_crta_export(opt_path, quiet=True)
    if crta.is_file():
        import pandas as pd

        table = pd.read_csv(crta).sort_values("T [K]")
        temps = table["T [K]"].to_numpy(dtype=float)
        data["kappa_over_tau"] = (temps, {
            c: table[f"(k/t)_{c} [W/m.K.ps]"].to_numpy(dtype=float) for c in zt_plot.COMPONENTS
        })
        data["tau"] = (temps, {
            c: table[f"(t^CRTA)_{c} [ps]"].to_numpy(dtype=float) for c in zt_plot.COMPONENTS
        })
    return data or None


# ---------------------------------------------------------------------------
# drawing


def _figure(settings, section, nrows, ncols, sharex=True, sharey=False):
    """A figure of nrows x ncols panels sized from the section's width and
    panel aspect, with constrained layout."""
    import matplotlib.pyplot as plt

    fig_cfg = settings["figure"]
    width_cfg = {**fig_cfg, "width": section["width"] or fig_cfg["width"]}
    width = zt_plot.figure_width_mm(width_cfg)
    em = fig_cfg["font_size"] * zt_plot.PT_TO_MM
    # each panel has its own y label and tick labels to its left
    panel_w = (width - 1.5 * em - ncols * 7.5 * em) / ncols
    panel_h = panel_w * section["panel_aspect"]
    height = nrows * panel_h + (nrows - 1) * 2.5 * em + 5.0 * em + 2.0 * em
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width / zt_plot.MM_PER_INCH, height / zt_plot.MM_PER_INCH),
        layout="constrained", squeeze=False, sharex=sharex, sharey=sharey,
    )
    pad = 0.6 * em / zt_plot.MM_PER_INCH
    gap = 1.5 * em
    fig.get_layout_engine().set(w_pad=pad, h_pad=pad, wspace=gap / width, hspace=gap / height)
    return fig, axes


def _style_panel(ax, settings):
    fig_cfg = settings["figure"]
    mirror = bool(fig_cfg["mirror_ticks"])
    ax.tick_params(which="both", top=mirror, right=mirror, direction=fig_cfg["tick_direction"])
    if settings["lines"]["grid"]:
        ax.grid(color="0.9", linestyle=(0, (3, 1)), linewidth=0.5)
        ax.set_axisbelow(True)


def _auto_limit(ax, curves, log, from_x=None):
    """y limits that fit ``curves`` [(x, y)] (only x >= from_x when given)."""
    values = []
    for x, y in curves:
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(y)
        if from_x is not None:
            mask &= np.asarray(x, dtype=float) >= from_x
        values.extend(y[mask])
    values = np.array(values)
    if log:
        values = values[values > 0]
        if values.size:
            ax.set_ylim(values.min() / 1.5, values.max() * 1.5)
        return
    if values.size:
        top = values.max()
        bottom = min(0.0, values.min())
        ax.set_ylim(bottom, top * 1.05 if top > 0 else 1.0)


def _axes_points(ax, curves):
    """The curves in axes coordinates, filled in between their points so a
    line crossing a corner counts even with no data point there."""
    to_axes = ax.transData + ax.transAxes.inverted()
    points = []
    for x, y in curves:
        xy = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if ax.get_yscale() == "log":
            xy = xy[xy[:, 1] > 0]
        if ax.get_xscale() == "log":
            xy = xy[xy[:, 0] > 0]
        if len(xy) == 0:
            continue
        xy = to_axes.transform(xy)
        if len(xy) > 1:
            steps = np.linspace(0, 1, 12)[:-1]
            starts, ends = xy[:-1], xy[1:]
            filled = starts[:, None, :] + (ends - starts)[:, None, :] * steps[None, :, None]
            xy = np.vstack([filled.reshape(-1, 2), xy[-1:]])
        points.append(xy)
    return np.vstack(points) if points else np.zeros((0, 2))


def _best_corner(ax, curves, preferred, size=(0.25, 0.25), exclude=()):
    """The corner of ``ax`` that the curves cross least (``preferred`` first
    on a tie), leaving out the corners in ``exclude``. ``size`` is the box
    tested, as fractions of the panel."""
    points = _axes_points(ax, curves)
    w, h = size
    boxes = {
        "upper left": (0.0, w, 1 - h, 1.0), "upper right": (1 - w, 1.0, 1 - h, 1.0),
        "lower left": (0.0, w, 0.0, h), "lower right": (1 - w, 1.0, 0.0, h),
    }
    order = [preferred] + [c for c in zt_plot.CORNERS if c != preferred]
    order = [c for c in order if c not in exclude] or order

    def crossings(corner):
        x0, x1, y0, y1 = boxes[corner]
        inside = (
            (points[:, 0] >= x0) & (points[:, 0] <= x1)
            & (points[:, 1] >= y0) & (points[:, 1] <= y1)
        )
        return int(inside.sum())

    return min(order, key=crossings)


def _legend(fig, ax, handles, settings, curves=(), letter_corner=None):
    """The key: in a strip above the panels ('top'), or inside ``ax`` in the
    corner its curves cross least, away from the panel letter ('inside')."""
    if not handles:
        return
    size = settings["figure"]["font_size"]
    if settings["lines"]["legend"] == "top":
        legend = fig.legend(
            handles=handles, loc="outside upper center", ncols=min(len(handles), 6),
            fontsize=size, handlelength=2.2, columnspacing=1.5,
        )
    else:
        # a legend of n entries covers roughly this much of a panel
        height = min(0.12 * len(handles) + 0.08, 0.8)
        corner = _best_corner(ax, curves, "upper right", (0.45, height),
                              exclude=(letter_corner,) if letter_corner else ())
        legend = ax.legend(handles=handles, loc=corner, fontsize=size,
                           handlelength=2.2, borderaxespad=0.4)
    frame = legend.get_frame()
    if settings["lines"]["legend_frame"]:
        frame.set_edgecolor("black")
        frame.set_linewidth(settings["figure"]["line_width"])
        frame.set_facecolor((1, 1, 1, 0.8))
    else:
        frame.set_visible(False)


def _hide_unused(axes, used):
    for k, ax in enumerate(axes.flat):
        if k >= used:
            ax.set_visible(False)


def draw_electrical(settings, base_dir, along, cache=None):
    """The electrical properties against concentration (``along`` 'n') or
    temperature ('t'); returns the Figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullFormatter

    cache = {} if cache is None else cache
    name = "electrical_vs_n" if along == "n" else "electrical_vs_t"
    section = settings[name]
    quantities = section["quantities"]
    materials = settings["materials"]
    carriers = settings["carriers"]
    lines_cfg = settings["lines"]
    fixed = section["temperature"] if along == "n" else section["concentration"]

    series = {}
    notes = set()
    for i, material in enumerate(materials):
        rows = electrical_rows(material, i, settings, base_dir, cache, need_zt="zt" in quantities)
        for carrier in carriers:
            found = electrical_series(rows, carrier, along, fixed, section, notes)
            if found is not None and len(found[0]):
                series[(i, carrier)] = found
    if not series:
        raise ValueError(f"{name}: no AMSET results to plot for any material")
    for note in sorted(notes):
        print(f"NOTE: {name}: drawn at {note}.")

    ncols = min(section["columns"], len(quantities))
    nrows = math.ceil(len(quantities) / ncols)
    fig_cfg = settings["figure"]
    with plt.rc_context(zt_plot._rc(settings)):
        fig, axes = _figure(settings, section, nrows, ncols, sharex=True)
        _hide_unused(axes, len(quantities))
        colours = lines_cfg["material_colours"]
        for k, q in enumerate(quantities):
            ax = axes.flat[k]
            curves = []
            for (i, carrier), (x, values) in series.items():
                ax.plot(
                    x, values[q], color=colours[i % len(colours)],
                    linestyle=_DASHES[lines_cfg["carrier_lines"].get(carrier, "solid")],
                    linewidth=lines_cfg["width"],
                )
                curves.append((x, values[q]))
            log = q in (section.get("log_y") or [])
            if log:
                ax.set_yscale("log")
            if along == "n":
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
                ax.xaxis.set_minor_formatter(NullFormatter())
            limit = (section.get("limits") or {}).get(q)
            if limit:
                ax.set_ylim(*limit)
            else:
                _auto_limit(ax, curves, log)
            x_all = np.concatenate([c[0] for c in curves])
            window = section.get("concentration_range" if along == "n" else "temperature_range")
            ax.set_xlim(*(window or (x_all.min(), x_all.max())))
            ax.set_ylabel(settings["quantity_labels"][q])
            _style_panel(ax, settings)
            corner = None
            if settings["annotations"]["panel_labels"]:
                corner = _best_corner(ax, curves, settings["annotations"]["label_position"])
                zt_plot.corner_label(ax, zt_plot.panel_letter(settings, k), settings, corner)
            if k == 0:
                first = (curves, corner)
        # x labels on the lowest panel of each column only
        x_label = settings["axes"]["concentration_label" if along == "n" else "temperature_label"]
        for k in range(len(quantities)):
            below = k + ncols
            ax = axes.flat[k]
            if below < len(quantities):
                ax.tick_params(labelbottom=False)
            else:
                ax.tick_params(labelbottom=True)
                ax.set_xlabel(x_label)
        handles = []
        if len(materials) > 1 or len(carriers) == 1:
            handles += [
                Line2D([], [], color=colours[i % len(colours)], linewidth=lines_cfg["width"],
                       label=_material_label(m))
                for i, m in enumerate(materials)
                if any((i, c) in series for c in carriers)
            ]
        if len(carriers) > 1:
            handles += [
                Line2D([], [], color="black", linewidth=lines_cfg["width"],
                       linestyle=_DASHES[lines_cfg["carrier_lines"].get(c, "solid")],
                       label=zt_plot._carrier_label(settings, c))
                for c in carriers
            ]
        _legend(fig, axes.flat[0], handles, settings, *first)
        for ax in axes.flat:
            for spine in ax.spines.values():
                spine.set_linewidth(fig_cfg["line_width"])
    return fig


def draw_lattice(settings, base_dir, cache=None):
    """kappa_L, kappa_L / tau^CRTA and tau^CRTA against temperature, a
    material per column; returns the Figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    section = settings["lattice_thermal"]
    quantities = section["quantities"]
    components = section["components"]
    materials = settings["materials"]
    lines_cfg = settings["lines"]
    data = {i: lattice_data(m, settings, base_dir) for i, m in enumerate(materials)}
    if not any(data.values()):
        raise ValueError("lattice_thermal: no kappa_L results to plot for any material")
    missing_crta = [
        _material_label(materials[i]) for i, d in data.items()
        if d and any(q != "kappa" and q not in d for q in quantities)
    ]
    if missing_crta:
        print(
            "NOTE: lattice_thermal: no CRTA analysis for "
            f"{', '.join(missing_crta)} (it needs the RTA kappa-m*.hdf5 file)."
        )

    nrows, ncols = len(quantities), len(materials)
    window = section["temperature_range"]
    with plt.rc_context(zt_plot._rc(settings)):
        fig, axes = _figure(settings, section, nrows, ncols, sharex=True, sharey="row")
        for r, q in enumerate(quantities):
            row_curves = []
            for c, material in enumerate(materials):
                ax = axes[r, c]
                found = (data[c] or {}).get(q)
                curves = []
                if found is None:
                    ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center",
                            va="center", color="0.35", fontsize=settings["figure"]["font_size"])
                else:
                    temps, values = found
                    keep = np.ones(len(temps), dtype=bool)
                    if window:
                        keep = (temps >= window[0]) & (temps <= window[1])
                    for comp in components:
                        ax.plot(temps[keep], values[comp][keep],
                                color=lines_cfg["axis_colours"].get(comp, "black"),
                                linewidth=lines_cfg["width"],
                                label=lines_cfg["component_labels"].get(comp, comp))
                        curves.append((temps[keep], values[comp][keep]))
                row_curves.extend(curves)
                _style_panel(ax, settings)
                if r == 0:
                    ax.set_title(_material_label(material), fontsize=settings["figure"]["font_size"])
                if c == 0:
                    ax.set_ylabel(settings["quantity_labels"][q])
                else:
                    ax.tick_params(labelleft=False)
                if r == nrows - 1:
                    ax.set_xlabel(settings["axes"]["temperature_label"])
            limit = (section.get("limits") or {}).get(q)
            if limit:
                axes[r, 0].set_ylim(*limit)
            elif row_curves:
                t_top = max(float(np.max(t)) for t, _ in row_curves if len(t))
                _auto_limit(axes[r, 0], row_curves, False, from_x=0.2 * t_top)
            all_t = [t for t, _ in row_curves if len(t)]
            if all_t:
                lo = window[0] if window else min(float(np.min(t)) for t in all_t)
                hi = window[1] if window else max(float(np.max(t)) for t in all_t)
                axes[r, 0].set_xlim(lo, hi)
        # letters after the limits are final, in the chosen order
        cells = [(r, c) for r in range(nrows) for c in range(ncols)]
        if settings["annotations"]["panel_label_order"] == "column":
            cells.sort(key=lambda rc: (rc[1], rc[0]))
        letter_corners = {}
        if settings["annotations"]["panel_labels"]:
            for k, (r, c) in enumerate(cells):
                ax = axes[r, c]
                curves = [(line.get_xdata(), line.get_ydata()) for line in ax.get_lines()]
                corner = _best_corner(ax, curves, settings["annotations"]["label_position"])
                letter_corners[(r, c)] = corner
                zt_plot.corner_label(ax, zt_plot.panel_letter(settings, k), settings, corner)
        handles = [
            Line2D([], [], color=lines_cfg["axis_colours"].get(comp, "black"),
                   linewidth=lines_cfg["width"],
                   label=lines_cfg["component_labels"].get(comp, comp))
            for comp in components
        ]
        legend_ax = axes[0, -1]
        curves = [(line.get_xdata(), line.get_ydata()) for line in legend_ax.get_lines()]
        _legend(fig, legend_ax, handles, settings, curves, letter_corners.get((0, ncols - 1)))
        for ax in axes.flat:
            for spine in ax.spines.values():
                spine.set_linewidth(settings["figure"]["line_width"])
    return fig
