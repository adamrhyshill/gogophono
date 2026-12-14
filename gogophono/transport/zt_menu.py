"""The zT figure menu: every setting of the contour figure, from the menus.

The menu edits the same zt_plot.yaml that ``gogophono-zt`` draws, so a figure
set up here redraws identically from the command line, and a file edited by
hand opens here with its changes. Each change is written to the file straight
away (comments kept) and checked: a value the figure cannot use is put back
and the reason shown.
"""

import copy
import io
import os
from pathlib import Path

from prompt_toolkit.completion import PathCompleter
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from gogophono.io_menu.file_validation import find_opt_final, validate_opt_dir
from gogophono.io_menu.prompts import (
    ask,
    cancellable,
    clear_screen,
    item,
    menu_choice,
    menu_title,
    pause,
    section,
)
from gogophono.phono3py_calcs import phono3py_process as p3
from gogophono.transport import zt, zt_plot

CMAP_SUGGESTIONS = (
    (zt_plot.DEFAULT_CMAP, "one hue, white to dark blue (default; prints well)"),
    ("viridis", "perceptually uniform, purple to yellow"),
    ("cividis", "perceptually uniform, readable with colour-vision deficiency"),
    ("magma", "perceptually uniform, black to pale yellow"),
    ("Blues", "matplotlib's one-hue blue"),
    ("Greys", "greyscale"),
)


def _represent_none(representer, _data):
    return representer.represent_scalar("tag:yaml.org,2002:null", "null")


def _represent_float(representer, data):
    # 1.0e+18, not 1e+18: YAML 1.1 readers (PyYAML) take the latter as text
    text = repr(float(data))
    if "e" in text and "." not in text.split("e")[0]:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}.0e{exponent}"
    return representer.represent_scalar("tag:yaml.org,2002:float", text)


def _yaml():
    rt = YAML()
    rt.preserve_quotes = True
    rt.width = 100
    rt.indent(mapping=2, sequence=4, offset=2)
    rt.representer.add_representer(type(None), _represent_none)
    rt.representer.add_representer(float, _represent_float)
    return rt


def _flow(values):
    seq = CommentedSeq(values)
    seq.fa.set_flow_style()
    return seq


class Settings:
    """A zt_plot.yaml open for editing: its round-trip data and its path."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.data = _yaml().load(self.path.read_text()) or CommentedMap()

    @property
    def base_dir(self):
        return self.path.parent

    def merged(self):
        """The file's settings over the defaults (plain dicts)."""
        return zt_plot.load_settings(self.path, need_materials=False, quiet=True)

    def get(self, *keys):
        value = self.merged()
        for key in keys:
            value = value[key]
        return value

    def set(self, keys, value):
        """Write one setting and save; returns an error message or None
        (the file is then left as it was)."""
        before = self.path.read_text()
        node = self.data
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = CommentedMap()
            node = node[key]
        if isinstance(value, list) and all(not isinstance(v, dict) for v in value):
            value = _flow(value)
        node[keys[-1]] = value
        return self._save(before)

    def set_materials(self, materials):
        before = self.path.read_text()
        seq = CommentedSeq()
        for material in materials:
            entry = CommentedMap()
            for key in ("path", "label", "kappa_lattice"):
                if material.get(key) not in (None, ""):
                    entry[key] = material[key]
            seq.append(entry)
        self.data["materials"] = seq
        return self._save(before)

    def _save(self, before):
        buffer = io.StringIO()
        _yaml().dump(self.data, buffer)
        self.path.write_text(buffer.getvalue())
        try:
            zt_plot.load_settings(self.path, need_materials=False, quiet=True)
        except ValueError as exc:
            self.path.write_text(before)
            self.data = _yaml().load(before) or CommentedMap()
            return str(exc)
        return None

    def reset_style(self):
        """Every setting back to its default, except the materials."""
        before = self.path.read_text()
        materials = self.data.get("materials", [])
        text = zt_plot.template_text([], self.path.name)
        self.data = _yaml().load(text)
        self.data["materials"] = materials
        return self._save(before)


# ---------------------------------------------------------------------------
# questions (Enter keeps the current value)


def _show(value):
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (list, tuple)):
        return ", ".join(_show(v) for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _choose(title, options, current):
    """Pick one of ``options`` ((value, description) pairs); Enter keeps."""
    print(f"\n{title}")
    for n, (value, description) in enumerate(options, 1):
        mark = "*" if value == current else " "
        print(f" {mark}{n}. {_show(value):<18} {description}")
    while True:
        answer = ask(f"Choose 1-{len(options)} [Enter keeps {_show(current)}]: ").strip()
        if not answer:
            return current
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        print("ERROR: choose one of the numbers listed.")


def _ask_number(prompt, current, kind=float, allow_auto=False, low=None):
    hint = " ('auto' to clear)" if allow_auto else ""
    while True:
        answer = ask(f"{prompt}{hint} [{_show(current)}]: ").strip()
        if not answer:
            return current
        if allow_auto and answer.lower() in ("auto", "none", "null"):
            return None
        try:
            value = kind(float(answer)) if kind is int else kind(answer)
        except ValueError:
            print("ERROR: enter a number.")
            continue
        if low is not None and value < low:
            print(f"ERROR: enter a number of at least {low:g}.")
            continue
        return value


def _ask_bool(prompt, current):
    while True:
        answer = ask(f"{prompt} (y/n) [{'y' if current else 'n'}]: ").strip().lower()
        if not answer:
            return current
        if answer in ("y", "n"):
            return answer == "y"
        print("ERROR: enter y or n.")


def _ask_text(prompt, current):
    answer = ask(f"{prompt} [{_show(current)}]: ")
    return current if not answer.strip() else answer.strip()


def _ask_list(prompt, current, kind=float, allow_auto=True, length=None):
    """A list of numbers, separated by spaces or commas."""
    hint = " ('auto' for automatic)" if allow_auto else ""
    while True:
        answer = ask(f"{prompt}{hint} [{_show(current)}]: ").strip()
        if not answer:
            return current
        if allow_auto and answer.lower() in ("auto", "none", "null"):
            return None
        try:
            values = [kind(v) for v in answer.replace(",", " ").split()]
        except ValueError:
            print("ERROR: enter numbers separated by spaces.")
            continue
        if length and len(values) != length:
            print(f"ERROR: enter {length} numbers.")
            continue
        return values


def _apply(settings, keys, value):
    error = settings.set(keys, value)
    if error:
        print(f"\nNot changed - {error}")
    return error is None


# ---------------------------------------------------------------------------
# summaries for the menu


def _material_summary(s):
    labels = [m.get("label") or Path(m["path"]).stem for m in s["materials"]]
    return ", ".join(labels) if labels else "none yet"


def _size_summary(s):
    try:
        nrows, ncols = (
            (len(s["materials"]), len(s["carriers"])) if s["layout"] == "rows"
            else (len(s["carriers"]), len(s["materials"]))
        )
        width, height, _ = zt_plot._figure_size_mm(s, max(nrows, 1), max(ncols, 1))
    except ValueError as exc:
        return f"(invalid: {exc})"
    fig = s["figure"]
    named = str(fig["width"]).lower() in zt_plot.WIDTH_NAMES
    where = f"{fig['width']} column, {fig['journal']}" if named else "custom"
    return f"{where}: {width:g} x {height:.0f} mm"


def _colour_summary(s):
    c = s["colour"]
    levels = c["levels"] if isinstance(c["levels"], int) else f"{len(c['levels'])} values"
    return f"{c['cmap']}, {_show(c['zt_min'])} to {_show(c['zt_max'])}, {levels} bands"


def _font_summary(s):
    fig = s["figure"]
    installed = zt_plot._installed_fonts(fig["fonts"])
    font = installed[0] if installed else "matplotlib default"
    return f"{font} {fig['font_size']:g} pt ({fig['font_family']})"


def _axes_summary(s):
    a = s["axes"]
    t = (
        "all temperatures" if not a["temperature_range"]
        else "-".join(f"{v:g}" for v in a["temperature_range"]) + " K"
    )
    n = (
        "all concentrations" if not a["concentration_range"]
        else " to ".join(f"{v:.0e}" for v in a["concentration_range"]) + " cm^-3"
    )
    return f"{t}, {n}"


def _notes_summary(s):
    n = s["annotations"]
    bits = [f"labels {n['material_labels']}"]
    if n["panel_labels"]:
        bits.append(n["panel_label_format"].format("a"))
    if n["mark_max"]:
        bits.append("max star")
    if n["contour_lines"]:
        bits.append("contour lines")
    return ", ".join(bits)


def _output_summary(s):
    fig = s["figure"]
    return f"{', '.join(fig['formats'])} at {fig['dpi']} dpi -> {fig['output']}"


# ---------------------------------------------------------------------------
# opening a settings file


def settings_path_for(target, kappa_lattice="rta"):
    """The zt_plot.yaml for a path: the file itself, a structure folder's
    analysis/zt/zt_plot.yaml, or a batch folder's zt_plot.yaml. Writes one
    (listing the structures found, with ``kappa_lattice``) if there is none."""
    target = Path(target).resolve()
    if target.is_file():
        return target
    opt_path = find_opt_final(target)
    if validate_opt_dir(opt_path):
        path = zt.analysis_folder(opt_path) / zt_plot.SETTINGS_FILE
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                zt_plot.template_text([("../..", target.name)], path.name, kappa_lattice)
            )
            print(f"Wrote {path} for {target.name}.")
        return path
    path = target / zt_plot.SETTINGS_FILE
    if not path.exists():
        zt_plot.write_template(target, path, kappa_lattice=kappa_lattice)
        found = zt_plot.discover_materials(target)
        print(f"Wrote {path} listing {len(found)} structure(s) with transport results.")
    return path


def _ask_open():
    print(
        "\nA batch folder (its zt_plot.yaml, written if missing), one structure's "
        "folder,\nor a zt_plot.yaml file:"
    )
    answer = ask("Path: ", completer=PathCompleter()).strip()
    if not answer:
        return None
    target = Path(answer).expanduser()
    if not target.exists():
        print(f"ERROR: {target} does not exist.")
        return None
    try:
        return Settings(settings_path_for(target))
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return None


# ---------------------------------------------------------------------------
# the option screens


def _materials_menu(settings):
    while True:
        clear_screen()
        menu_title("zT Figure: Materials")
        s = settings.merged()
        materials = copy.deepcopy(s["materials"])
        print(f"\n Paths are relative to {settings.base_dir}")
        if not materials:
            print("\n (none yet)")
        for n, m in enumerate(materials, 1):
            extra = f"  [kappa_L: {m['kappa_lattice']}]" if m.get("kappa_lattice") else ""
            print(f" {n:>2}. {m.get('label') or Path(m['path']).stem:<22} {m['path']}{extra}")
        section("Change")
        item("a. Add a material (structure folder or zT CSV)")
        item("f. Add every structure found under the folder not yet listed")
        item("r. Remove one")
        item("m. Move one (plot order)")
        item("l. Relabel one (matplotlib maths: SrTiO$_3$)")
        item("k. Lattice thermal conductivity for one material")
        item("\nq. Back")
        choice = menu_choice("\nChoose an option: ")
        with cancellable():
            if choice == "q":
                return
            if choice == "a":
                answer = ask("Path: ", completer=PathCompleter()).strip()
                if not answer:
                    continue
                path = Path(answer).expanduser().resolve()
                if not path.exists():
                    print(f"ERROR: {path} does not exist.")
                    pause()
                    continue
                try:
                    rel = Path(os.path.relpath(path, settings.base_dir)).as_posix()
                except ValueError:  # another drive
                    rel = path.as_posix()
                default = path.stem if path.is_file() else path.name
                label = _ask_text("Label", default)
                materials.append({"path": rel, "label": label})
            elif choice == "f":
                listed = {(settings.base_dir / m["path"]).resolve() for m in materials}
                added = 0
                for rel, label in zt_plot.discover_materials(settings.base_dir):
                    if (settings.base_dir / rel).resolve() not in listed:
                        materials.append({"path": rel, "label": label})
                        added += 1
                print(f"\nAdded {added} structure(s).")
            elif choice in ("r", "m", "l", "k"):
                n = _pick(materials)
                if n is None:
                    continue
                if choice == "r":
                    materials.pop(n)
                elif choice == "m":
                    to = _ask_number("New position", n + 1, int, low=1)
                    materials.insert(min(to, len(materials)) - 1, materials.pop(n))
                elif choice == "l":
                    current = materials[n].get("label") or Path(materials[n]["path"]).stem
                    materials[n]["label"] = _ask_text("Label", current)
                else:
                    options = [(None, f"the figure's setting ({s['kappa_lattice']})")] + [
                        (mode, p3.TRANSPORT_NAMES[mode]) for mode in zt.KAPPA_MODES
                    ]
                    materials[n]["kappa_lattice"] = _choose(
                        "Lattice thermal conductivity", options, materials[n].get("kappa_lattice")
                    )
            else:
                print("\nERROR: Invalid choice.")
                pause()
                continue
            error = settings.set_materials(materials)
            if error:
                print(f"\nNot changed - {error}")
            pause()


def _pick(materials):
    if not materials:
        print("No materials listed.")
        pause()
        return None
    n = _ask_number("Which material (number)", None, int, low=1)
    if n is None or n > len(materials):
        print("ERROR: no such material.")
        pause()
        return None
    return n - 1


def _carriers(settings):
    s = settings.merged()
    options = [
        (["n", "p"], "n-type then p-type"),
        (["p", "n"], "p-type then n-type"),
        (["n"], "n-type only"),
        (["p"], "p-type only"),
    ]
    carriers = _choose("Carrier types (panels per material)", options, s["carriers"])
    if _apply(settings, ["carriers"], list(carriers)):
        labels = dict(s["carrier_labels"])
        for c in ("n", "p"):
            labels[c] = _ask_text(f"Heading for {c}-type panels", labels.get(c, f"{c}-type"))
        _apply(settings, ["carrier_labels"], CommentedMap(labels))


def _direction(settings):
    options = [(d, zt.DIRECTION_NAMES[d]) for d in zt.DIRECTIONS]
    value = _choose("zT direction", options, settings.get("direction"))
    _apply(settings, ["direction"], value)


def _kappa(settings):
    s = settings.merged()
    options = []
    for mode in zt.KAPPA_MODES:
        have = 0
        for m in s["materials"]:
            path = settings.base_dir / m["path"]
            opt = find_opt_final(path) if path.is_dir() else None
            if opt and validate_opt_dir(opt) and zt.kappa_csv_path(opt, mode).is_file():
                have += 1
        options.append(
            (mode, f"{p3.TRANSPORT_NAMES[mode]} - exported for {have}/{len(s['materials'])}")
        )
    _apply(settings, ["kappa_lattice"], _choose("Lattice thermal conductivity", options,
                                                s["kappa_lattice"]))


def _layout(settings):
    s = settings.merged()
    layout = _choose("Layout", [
        ("rows", "a material per row, n | p side by side"),
        ("columns", "a material per column, n above p"),
    ], s["layout"])
    if _apply(settings, ["layout"], layout):
        x_axis = _choose("Horizontal axis", [
            ("temperature", "temperature on x, concentration on y"),
            ("concentration", "concentration on x, temperature on y"),
        ], s["x_axis"])
        _apply(settings, ["x_axis"], x_axis)


def _width(settings):
    s = settings.merged()
    fig = s["figure"]
    options = []
    for journal, (single, onehalf, double) in zt_plot.JOURNAL_WIDTHS_MM.items():
        mid = f"{onehalf:g}" if onehalf else f"{(single + double) / 2:g}*"
        options.append((journal, f"{single:g} / {mid} / {double:g} mm"))
    print("\n Single / 1.5 / double column widths (* midpoint: no 1.5 width published)."
          "\n Check them against your journal's author guide.")
    journal = _choose("Journal", options, str(fig["journal"]).lower())
    if not _apply(settings, ["figure", "journal"], journal):
        return
    widths = zt_plot.JOURNAL_WIDTHS_MM[journal]
    current = str(fig["width"]).lower()
    current = {"1": "single", "1.5": "onehalf", "2": "double"}.get(current, current)
    choice = _choose("Width", [
        ("single", f"{widths[0]:g} mm"),
        ("onehalf", f"{zt_plot.figure_width_mm({'width': 'onehalf', 'journal': journal}):g} mm"),
        ("double", f"{widths[2]:g} mm"),
        ("custom", "a width in mm"),
    ], current if current in ("single", "onehalf", "double") else "custom")
    if choice == "custom":
        now = fig["width"] if isinstance(fig["width"], (int, float)) else 120
        choice = _ask_number("Width in mm", now, float, low=20)
    _apply(settings, ["figure", "width"], choice)


def _height(settings):
    fig = settings.merged()["figure"]
    height = _ask_number("Figure height in mm", fig["height_mm"], float, allow_auto=True, low=20)
    if _apply(settings, ["figure", "height_mm"], height) and height is None:
        aspect = _ask_number("Panel height / width", fig["panel_aspect"], float, low=0.1)
        _apply(settings, ["figure", "panel_aspect"], aspect)


def _fonts(settings):
    fig = settings.merged()["figure"]
    family = _choose("Font family", [
        ("sans-serif", "Arial / Helvetica style"),
        ("serif", "Times style (maths in STIX)"),
    ], fig["font_family"])
    if not _apply(settings, ["figure", "font_family"], family):
        return
    installed = zt_plot._installed_fonts(fig["fonts"])
    print(f"\n Fonts tried in order: {', '.join(fig['fonts'])}"
          f"\n Installed of those: {', '.join(installed) or 'none (matplotlib default used)'}")
    answer = ask("Fonts, comma separated [Enter keeps]: ").strip()
    if answer:
        fonts = [f.strip() for f in answer.split(",") if f.strip()]
        missing = [f for f in fonts if f not in zt_plot._installed_fonts(fonts)]
        if missing:
            print(f"NOTE: not installed here: {', '.join(missing)}")
        _apply(settings, ["figure", "fonts"], fonts)
    _apply(settings, ["figure", "font_size"],
           _ask_number("Font size in pt (journals: 6-8)", fig["font_size"], float, low=4))
    _apply(settings, ["figure", "line_width"],
           _ask_number("Axis line width in pt", fig["line_width"], float, low=0.1))
    _apply(settings, ["figure", "tick_direction"],
           _choose("Ticks", [("out", "outside the panels"), ("in", "inside the panels")],
                   fig["tick_direction"]))


def _colour(settings):
    c = settings.merged()["colour"]
    options = list(CMAP_SUGGESTIONS)
    if c["cmap"] not in [o[0] for o in options]:
        options.append((c["cmap"], "current"))
    options.append(("other", "any matplotlib colour map by name"))
    cmap = _choose("Colour map", options, c["cmap"])
    if cmap == "other":
        cmap = _ask_text("Colour map name", c["cmap"])
        try:
            zt_plot._colormap(cmap)
        except ValueError as exc:
            print(f"ERROR: {exc}")
            cmap = c["cmap"]
    _apply(settings, ["colour", "cmap"], cmap)
    _apply(settings, ["colour", "zt_min"], _ask_number("Bottom of the scale", c["zt_min"], float))
    _apply(settings, ["colour", "zt_max"],
           _ask_number("Top of the scale (auto: the largest zT)", c["zt_max"], float,
                       allow_auto=True))
    levels = c["levels"]
    answer = ask(
        f"Bands: a number, or the zT values between them [{_show(levels)}]: "
    ).strip()
    if answer:
        try:
            values = [float(v) for v in answer.replace(",", " ").split()]
            levels = int(values[0]) if len(values) == 1 else values
        except ValueError:
            print("ERROR: enter a number or a list of numbers.")
        _apply(settings, ["colour", "levels"], levels)
    _apply(settings, ["colour", "colorbar_ticks"],
           _ask_list("Colour bar ticks", c["colorbar_ticks"]))
    _apply(settings, ["colour", "colorbar_label"],
           _ask_text("Colour bar label", c["colorbar_label"]))
    _apply(settings, ["colour", "colorbar_thickness_mm"],
           _ask_number("Colour bar thickness in mm", c["colorbar_thickness_mm"], float, low=0.5))


def _axes(settings):
    a = settings.merged()["axes"]
    _apply(settings, ["axes", "temperature_range"],
           _ask_list("Temperature range in K, min max", a["temperature_range"], length=2))
    _apply(settings, ["axes", "concentration_range"],
           _ask_list("Concentration range in cm^-3, min max (e.g. 1e18 1e22)",
                     a["concentration_range"], length=2))
    _apply(settings, ["axes", "temperature_ticks"],
           _ask_list("Temperature ticks in K", a["temperature_ticks"]))
    _apply(settings, ["axes", "concentration_ticks"],
           _ask_list("Concentration ticks as powers of ten (e.g. 16 18 20 22)",
                     a["concentration_ticks"]))
    _apply(settings, ["axes", "temperature_label"],
           _ask_text("Temperature label", a["temperature_label"]))
    _apply(settings, ["axes", "concentration_label"],
           _ask_text("Concentration label", a["concentration_label"]))


def _annotations(settings):
    n = settings.merged()["annotations"]
    _apply(settings, ["annotations", "material_labels"], _choose("Material labels", [
        ("side", "beside each row / above each column"),
        ("inside", "in each panel, after its letter"),
        ("none", "no material labels"),
    ], n["material_labels"]))
    if _apply(settings, ["annotations", "panel_labels"],
              _ask_bool("Panel letters", n["panel_labels"])) and \
            settings.get("annotations", "panel_labels"):
        styles = [(f, f.format("a")) for f in ("({})", "{}", "{})")]
        if n["panel_label_format"] not in [s[0] for s in styles]:
            styles.append((n["panel_label_format"], "current"))
        _apply(settings, ["annotations", "panel_label_format"],
               _choose("Letter style", styles, n["panel_label_format"]))
        _apply(settings, ["annotations", "panel_label_order"], _choose("Lettering order", [
            ("row", "across, then down"), ("column", "down, then across"),
        ], n["panel_label_order"]))
    _apply(settings, ["annotations", "contour_lines"],
           _ask_bool("Contour lines at the colour bar ticks", n["contour_lines"]))
    if settings.get("annotations", "contour_lines"):
        _apply(settings, ["annotations", "line_labels"],
               _ask_bool("Values on the contour lines", n["line_labels"]))
    _apply(settings, ["annotations", "mark_max"],
           _ask_bool("Star at each panel's largest zT", n["mark_max"]))
    _apply(settings, ["annotations", "max_value"],
           _ask_bool("Its value beside it", n["max_value"]))
    if settings.get("annotations", "max_value"):
        decimals = n["max_format"].count("0") or 2
        if n["max_format"].startswith("{:.") and n["max_format"].endswith("f}"):
            decimals = int(n["max_format"][3:-2])
        decimals = _ask_number("Decimal places", decimals, int, low=0)
        _apply(settings, ["annotations", "max_format"], f"{{:.{decimals}f}}")


def _output(settings):
    fig = settings.merged()["figure"]
    answer = ask(
        f"Formats ({', '.join(zt_plot.FORMATS)}), space separated "
        f"[{', '.join(fig['formats'])}]: "
    ).strip()
    if answer:
        _apply(settings, ["figure", "formats"], answer.replace(",", " ").lower().split())
    _apply(settings, ["figure", "dpi"],
           _ask_number("Resolution for png / tiff / jpg in dpi", fig["dpi"], int, low=72))
    _apply(settings, ["figure", "output"],
           _ask_text(f"File name without extension (relative to {settings.base_dir})",
                     fig["output"]))
    _apply(settings, ["figure", "transparent"],
           _ask_bool("Transparent background", fig["transparent"]))


def _row(key, label, value=None):
    """A menu option with its current value in a column."""
    if value is None:
        item(f"{key:>2}. {label}")
    else:
        item(f"{key:>2}. {label:<30}[{value}]")


def _draw(settings):
    try:
        zt_plot.plot_from_file(settings.path)
        return True
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return False


OPTIONS = {
    "3": _carriers,
    "4": _direction,
    "5": _kappa,
    "6": _layout,
    "7": _width,
    "8": _height,
    "9": _fonts,
    "10": _colour,
    "11": _axes,
    "12": _annotations,
    "13": _output,
}


def zt_figure_menu(target=None, draw_first=False, kappa_lattice=None):
    """The zT figure menu; ``target`` opens a batch folder, structure folder
    or settings file at once (and ``draw_first`` draws it before the menu).
    ``kappa_lattice`` is the treatment just used for the zT tables: a new
    settings file takes it, and an existing one that differs is pointed out."""
    settings = None
    auto = False
    if target is not None:
        try:
            settings = Settings(settings_path_for(target, kappa_lattice or "rta"))
            chosen = settings.get("kappa_lattice")
            if kappa_lattice and chosen != kappa_lattice:
                print(
                    f"NOTE: {settings.path.name} draws with kappa_lattice: {chosen}, "
                    f"not {kappa_lattice} - option 5 changes it."
                )
        except ValueError as exc:
            print(f"ERROR: {exc}")
        if settings and draw_first:
            _draw(settings)
            pause()
    while True:
        clear_screen()
        menu_title("zT Figure")
        if settings is None:
            print("\n No settings open: choose 1 to open a batch or structure folder.")
            s = None
        else:
            try:
                s = settings.merged()
            except ValueError as exc:
                print(f"\n {settings.path} has a problem:\n {exc}\n Fix it by hand or open another.")
                s = None
            print(f"\n Settings: {settings.path}")
        section("File")
        _row("1", "Open a batch folder, structure folder or zt_plot.yaml")
        if s is not None:
            _row("2", "Materials", _material_summary(s))
            section("Data")
            _row("3", "Carrier types", ', '.join(s['carriers']))
            _row("4", "zT direction", s['direction'])
            _row("5", "Lattice thermal conductivity", s['kappa_lattice'])
            section("Layout & size")
            _row("6", "Layout", f"{s['layout']}, {s['x_axis']} on x")
            _row("7", "Width & journal", _size_summary(s))
            fig = s["figure"]
            height = f"{fig['height_mm']:g} mm" if fig["height_mm"] else (
                f"auto, panel aspect {fig['panel_aspect']:g}")
            _row("8", "Height", height)
            section("Style")
            _row("9", "Fonts", _font_summary(s))
            _row("10", "Colour scale", _colour_summary(s))
            _row("11", "Axes", _axes_summary(s))
            _row("12", "Labels & markers", _notes_summary(s))
            _row("13", "Output files", _output_summary(s))
            section("Draw")
            _row("d", "Draw the figure (recomputes each material's zt.csv)")
            _row("a", "Redraw after every change", 'on' if auto else 'off')
            _row("v", "View the settings file")
            _row("r", "Reset every setting except the materials to its default")
        item("\nq. Back")
        choice = menu_choice("\nChoose an option: ")
        with cancellable():
            if choice == "q":
                return
            if choice == "1":
                opened = _ask_open()
                if opened:
                    settings = opened
                else:
                    pause()
                continue
            if s is None:
                print("\nERROR: open a settings file first (option 1).")
                pause()
                continue
            if choice == "2":
                _materials_menu(settings)
                if not auto:
                    continue
                changed = True
            elif choice in OPTIONS:
                OPTIONS[choice](settings)
                changed = True
            elif choice == "d":
                _draw(settings)
                changed = False
            elif choice == "a":
                auto = not auto
                print(f"Redraw after every change: {'on' if auto else 'off'}.")
                changed = False
            elif choice == "v":
                print()
                print(settings.path.read_text())
                changed = False
            elif choice == "r":
                answer = ask("Reset every setting except the materials? (y/n): ").strip()
                if answer.lower() != "y":
                    continue
                error = settings.reset_style()
                print(f"Not reset - {error}" if error else "Reset to the defaults.")
                changed = True
            else:
                print("\nERROR: Invalid choice in zT figure menu.")
                pause()
                continue
            if changed and auto:
                print()
                _draw(settings)
            pause()
