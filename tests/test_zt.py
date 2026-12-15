"""Tests for zT (gogophono.transport.zt) and its contour figures
(gogophono.transport.zt_plot).

Structures are built in a temporary folder with hand-written AMSET and kappa_L
CSVs, so every zT can be checked by hand. The figures are drawn for real
(Agg) and checked by their layout: panel count, colour bar, missing-data
panels and the files written.
"""

import csv
import math
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from gogophono.transport import zt, zt_plot  # noqa: E402

KAPPA_HEADER = [
    "T [K]", "k_xx [W/m.K]", "k_yy [W/m.K]", "k_zz [W/m.K]",
    "k_yz [W/m.K]", "k_xz [W/m.K]", "k_xy [W/m.K]", "k_iso [W/m.K]",
]


def transport_row(carrier, conc, T, sigma=(1e5, 1e5, 1e5), seebeck=(200, 200, 200),
                  kappa_e=(0.5, 0.5, 0.5)):
    row = {
        "interpolation_factor": 20, "carrier": carrier, "concentration_cm3": conc,
        "temperature_K": T, "fermi_level_eV": 4.5,
    }
    for name, unit, values in (
        ("conductivity", "S_m", sigma), ("seebeck", "uV_K", seebeck),
        ("kappa_e", "W_mK", kappa_e),
    ):
        for axis, value in zip(("xx", "yy", "zz"), values):
            row[f"{name}_{axis}_{unit}"] = value
        row[f"{name}_iso_{unit}"] = sum(values) / 3
    return row


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def kappa_rows(temperatures, k=(1.5, 1.5, 1.5)):
    return [
        dict(zip(KAPPA_HEADER, [T, *k, 0.0, 0.0, 0.0, sum(k) / 3]))
        for T in temperatures
    ]


def make_structure(parent, name, transport=None, kappa=None, mode="rta"):
    struct = Path(parent) / name
    opt = struct / "1_structure_optimisation"
    opt.mkdir(parents=True)
    (opt / "POSCAR.Opt").write_text("Sr Ti O\n")
    if transport is not None:
        write_csv(zt.transport_csv_path(opt), transport)
    if kappa is not None:
        write_csv(zt.kappa_csv_path(opt, mode), kappa, KAPPA_HEADER)
    return struct, opt


def grid_rows(carrier, scale=1.0):
    """A 3 x 3 grid with one clear maximum at 1e20 cm^-3, 600 K."""
    rows = []
    for conc in (1e18, 1e20, 1e22):
        for T in (300.0, 600.0, 900.0):
            peak = 2.0 if conc == 1e20 else 1.0
            rows.append(transport_row(carrier, conc, T, sigma=(1e5 * scale * peak,) * 3))
    return rows


class ZTTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_zt_by_hand(self):
        # 1e5 S/m * (200e-6 V/K)^2 * 600 K / (0.5 + 1.5) W/(m K) = 1.2
        T, kappa = zt.read_kappa_csv(self._kappa_file([0.0, 300.0, 600.0]))
        rows, report = zt.combine([transport_row("n", 1e20, 600.0)], T, kappa)
        self.assertAlmostEqual(rows[0]["zT_iso"], 1.2)
        self.assertAlmostEqual(rows[0]["zT_mean"], 1.2)
        self.assertEqual(report, {"interpolated": [], "outside": []})

    def test_anisotropic_averages_differ(self):
        T, kappa = zt.read_kappa_csv(self._kappa_file([600.0], k=(1.0, 2.0, 3.0)))
        source = transport_row("p", 1e19, 600.0, sigma=(3e5, 1e5, 0.5e5))
        rows, _ = zt.combine([source], T, kappa)
        row = rows[0]
        per_axis = [
            s * 200e-12 * 200 * 600 / (0.5 + k)
            for s, k in zip((3e5, 1e5, 0.5e5), (1.0, 2.0, 3.0))
        ]
        for axis, expected in zip(("xx", "yy", "zz"), per_axis):
            self.assertAlmostEqual(row[f"zT_{axis}"], expected)
        self.assertAlmostEqual(row["zT_mean"], sum(per_axis) / 3)
        iso = (sum((3e5, 1e5, 0.5e5)) / 3) * 4e-8 * 600 / (0.5 + 2.0)
        self.assertAlmostEqual(row["zT_iso"], iso)
        self.assertNotAlmostEqual(row["zT_iso"], row["zT_mean"])
        self.assertAlmostEqual(zt.zt_value(row, "max"), max(per_axis))

    def test_off_grid_temperature_is_interpolated_and_outside_left_out(self):
        T, kappa = zt.read_kappa_csv(self._kappa_rows_file())
        rows, report = zt.combine(
            [transport_row("n", 1e20, 350.0), transport_row("n", 1e20, 1200.0)], T, kappa
        )
        self.assertEqual(report["interpolated"], [350.0])
        self.assertEqual(report["outside"], [1200.0])
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["kappa_l_iso_W_mK"], 1.5)  # between 1.0 and 2.0

    def test_collect_writes_zt_csv(self):
        _, opt = make_structure(
            self.tmp, "STO", grid_rows("n"), kappa_rows([0.0, 300.0, 600.0, 900.0])
        )
        rows = zt.zt_collect(opt, quiet=True)
        path = self.tmp / "STO" / "analysis" / "zt" / "zt.csv"
        self.assertTrue(path.is_file())
        self.assertEqual(len(rows), 9)
        best = zt.best_zt(zt.read_zt_csv(path))
        self.assertEqual(best["n"]["concentration_cm3"], 1e20)
        self.assertEqual(best["n"]["temperature_K"], 900.0)

    def test_collect_reports_missing_inputs(self):
        _, opt = make_structure(self.tmp, "STO", grid_rows("n"))
        self.assertIsNone(zt.zt_collect(opt, quiet=True))
        self.assertFalse(zt.zt_csv_path(opt).exists())

    def test_lbte_kappa_is_read_from_its_own_export(self):
        _, opt = make_structure(
            self.tmp, "STO", grid_rows("n"), kappa_rows([300.0, 600.0, 900.0], (3.5,) * 3),
            mode="lbte",
        )
        self.assertIsNone(zt.zt_collect(opt, "rta", quiet=True))
        rows = zt.zt_collect(opt, "lbte", quiet=True)
        self.assertAlmostEqual(rows[0]["kappa_l_iso_W_mK"], 3.5)

    def test_batch_skips_structures_without_inputs(self):
        make_structure(self.tmp, "A", grid_rows("n"), kappa_rows([300.0, 600.0, 900.0]))
        make_structure(self.tmp, "B", grid_rows("n"))
        done = zt.batch_zt_collect(self.tmp)
        self.assertEqual([p.name for p in done], ["A"])

    def _kappa_file(self, temperatures, k=(1.5, 1.5, 1.5)):
        path = self.tmp / "kappa.csv"
        write_csv(path, kappa_rows(temperatures, k), KAPPA_HEADER)
        return path

    def _kappa_rows_file(self):
        path = self.tmp / "kappa.csv"
        rows = kappa_rows([300.0], (1.0,) * 3) + kappa_rows([400.0], (2.0,) * 3)
        write_csv(path, rows, KAPPA_HEADER)
        return path


class WidthTests(unittest.TestCase):
    def fig(self, width, journal="elsevier"):
        return zt_plot.figure_width_mm({"width": width, "journal": journal})

    def test_column_presets(self):
        self.assertEqual(self.fig("single"), 90)
        self.assertEqual(self.fig("onehalf"), 140)
        self.assertEqual(self.fig("double"), 190)
        self.assertEqual(self.fig("1.5", "nature"), 120)
        self.assertEqual(self.fig("double", "acs"), 177.8)

    def test_journal_without_a_one_and_a_half_column_uses_the_midpoint(self):
        self.assertAlmostEqual(self.fig("onehalf", "rsc"), (83 + 171) / 2)

    def test_width_in_mm(self):
        self.assertEqual(self.fig(120), 120)
        self.assertEqual(self.fig("120mm"), 120)

    def test_column_counts_as_numbers(self):
        self.assertEqual(self.fig(1.5), 140)
        self.assertEqual(self.fig(2), 190)

    def test_bad_widths_raise(self):
        for width, journal in (("triple", "elsevier"), ("single", "nojournal"), (5, "elsevier")):
            with self.assertRaises(ValueError):
                self.fig(width, journal)


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_template_gives_the_defaults(self):
        path = self.tmp / "zt_plot.yaml"
        path.write_text(zt_plot.template_text([("STO", "SrTiO$_3$")]))
        loaded = zt_plot.load_settings(path)
        self.assertEqual(loaded["materials"], [{"path": "STO", "label": "SrTiO$_3$"}])
        for key, value in zt_plot.DEFAULTS.items():
            if key != "materials":
                self.assertEqual(loaded[key], value, key)

    def test_partial_file_keeps_other_defaults(self):
        path = self.tmp / "zt_plot.yaml"
        path.write_text(yaml.safe_dump({
            "materials": [{"path": "A"}], "figure": {"width": "double"},
        }))
        settings = zt_plot.load_settings(path)
        self.assertEqual(settings["figure"]["width"], "double")
        self.assertEqual(settings["figure"]["font_size"], zt_plot.DEFAULTS["figure"]["font_size"])

    def test_invalid_settings_are_all_named(self):
        path = self.tmp / "zt_plot.yaml"
        path.write_text(yaml.safe_dump({
            "materials": [], "layout": "diagonal", "direction": "up",
            "figure": {"formats": ["doc"]},
        }))
        with self.assertRaises(ValueError) as ctx:
            zt_plot.load_settings(path)
        message = str(ctx.exception)
        for name in ("materials", "layout", "direction", "figure.formats"):
            self.assertIn(name, message)

    def test_exponents_without_a_decimal_point_are_numbers(self):
        # PyYAML reads 1e18 as text; a hand-written range must still work
        path = self.tmp / "zt_plot.yaml"
        path.write_text("materials: [{path: A}]\naxes: {concentration_range: [1e18, 1e+22]}\n")
        self.assertEqual(
            zt_plot.load_settings(path)["axes"]["concentration_range"], [1e18, 1e22]
        )

    def test_init_lists_structures_with_results(self):
        make_structure(self.tmp, "A", grid_rows("n"), kappa_rows([300.0, 600.0, 900.0]))
        make_structure(self.tmp, "B")
        self.assertEqual(zt_plot.main(["--init", str(self.tmp)]), 0)
        settings = zt_plot.load_settings(self.tmp / zt_plot.SETTINGS_FILE)
        self.assertEqual([m["path"] for m in settings["materials"]], ["A"])


class FigureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        kappa = kappa_rows([0.0, 300.0, 600.0, 900.0])
        make_structure(self.tmp, "A", grid_rows("n") + grid_rows("p", 0.5), kappa)
        make_structure(self.tmp, "B", grid_rows("n", 1.5), kappa)  # n-type only

    def settings(self, **figure):
        base = {
            "materials": [{"path": "A", "label": "Mat$_A$"}, {"path": "B"}],
            "figure": {"formats": ["png"], "dpi": 50, **figure},
        }
        return zt_plot._merge(zt_plot.DEFAULTS, base)

    def test_rows_layout(self):
        fig = zt_plot.draw(self.settings(), self.tmp)
        try:
            panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
            self.assertEqual(len(panels), 4)
            self.assertEqual(len(fig.axes), 5)  # one shared colour bar
            width, _ = fig.get_size_inches()
            self.assertAlmostEqual(width * 25.4, 90)
            texts = [t.get_text() for ax in panels for t in ax.texts]
            self.assertIn("no p-type data", texts)
            self.assertEqual(panels[0].get_title(), "n-type")
        finally:
            plt.close(fig)

    def test_columns_layout_and_width(self):
        settings = self.settings(width="double")
        settings["layout"] = "columns"
        fig = zt_plot.draw(settings, self.tmp)
        try:
            width, _ = fig.get_size_inches()
            self.assertAlmostEqual(width * 25.4, 190)
            titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
            self.assertEqual(titles, ["Mat$_A$", "B"])
        finally:
            plt.close(fig)

    def test_shared_scale_reaches_the_largest_zt(self):
        fig = zt_plot.draw(self.settings(), self.tmp)
        try:
            cbar = fig.axes[-1]
            best = max(
                zt.best_zt(zt.read_zt_csv(self.tmp / s / "analysis/zt/zt.csv"))["n"]["zT_iso"]
                for s in ("A", "B")
            )
            # colorbar axis spans the levels: 0 to the largest zT
            low, high = sorted(cbar.get_xlim())
            self.assertAlmostEqual(low, 0.0)
            self.assertAlmostEqual(high, best)
        finally:
            plt.close(fig)

    def test_fixed_maximum_extends_the_colour_bar(self):
        settings = self.settings()
        settings["colour"]["zt_max"] = 0.5
        fig = zt_plot.draw(settings, self.tmp)
        try:
            self.assertEqual(fig.axes[-1]._colorbar.extend, "max")
        finally:
            plt.close(fig)

    def test_missing_material_is_drawn_empty(self):
        settings = self.settings()
        settings["materials"].append({"path": "C"})
        fig = zt_plot.draw(settings, self.tmp)
        try:
            panels = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
            self.assertEqual(len(panels), 6)
        finally:
            plt.close(fig)

    def test_material_from_a_zt_csv(self):
        zt.zt_collect(self.tmp / "A" / "1_structure_optimisation", quiet=True)
        settings = self.settings()
        settings["materials"] = [{"path": "A/analysis/zt/zt.csv", "label": "A"}]
        fig = zt_plot.draw(settings, self.tmp)
        plt.close(fig)

    def test_cli_writes_every_format(self):
        path = self.tmp / zt_plot.SETTINGS_FILE
        path.write_text(yaml.safe_dump({
            "materials": [{"path": "A"}, {"path": "B"}],
            "figure": {"dpi": 50, "output": "fig/zt"},
        }))
        code = zt_plot.main([
            str(path), "--width", "onehalf", "--layout", "columns",
            "--format", "pdf", "--format", "png", "--format", "tiff",
        ])
        self.assertEqual(code, 0)
        for ext in ("pdf", "png", "tiff"):
            self.assertTrue((self.tmp / "fig" / f"zt.{ext}").is_file(), ext)
        pdf = (self.tmp / "fig" / "zt.pdf").read_bytes()
        self.assertNotIn(b"/Subtype /Type3", pdf)  # fonts embedded as TrueType

    def test_concentration_on_x(self):
        settings = self.settings()
        settings["x_axis"] = "concentration"
        settings["axes"]["concentration_range"] = [1e18, 1e20]
        fig = zt_plot.draw(settings, self.tmp)
        try:
            ax = fig.axes[0]
            self.assertEqual(tuple(round(v, 6) for v in ax.get_xlim()), (18.0, 20.0))
            self.assertTrue(math.isclose(ax.get_ylim()[1], 900.0))
        finally:
            plt.close(fig)



class MenuBase(unittest.TestCase):
    """Two structures and a scripted menu (no tests of its own)."""

    def setUp(self):
        from gogophono.transport import zt_menu

        self.menu = zt_menu
        self.tmp = Path(tempfile.mkdtemp())
        kappa = kappa_rows([0.0, 300.0, 600.0, 900.0])
        make_structure(self.tmp, "A", grid_rows("n") + grid_rows("p", 0.5), kappa)
        make_structure(self.tmp, "B", grid_rows("n", 1.5), kappa)

    def run_menu(self, choices, answers, **kwargs):
        from unittest import mock

        choices, answers = iter(choices), iter(answers)
        with mock.patch.object(self.menu, "menu_choice", lambda *a, **k: next(choices)), \
                mock.patch.object(self.menu, "ask", lambda *a, **k: next(answers)), \
                mock.patch.object(self.menu, "pause", lambda: None), \
                mock.patch.object(self.menu, "clear_screen", lambda *a, **k: None):
            self.menu.zt_figure_menu(**kwargs)
        self.assertIsNone(next(answers, None), "unused answers")

    def settings(self):
        return zt_plot.load_settings(self.tmp / zt_plot.SETTINGS_FILE)


class MenuTests(MenuBase):
    """The zT figure menu, driven by scripted answers."""

    def test_open_a_batch_and_set_the_width(self):
        self.run_menu(["1", "7", "q"], [str(self.tmp), "", "3"])
        text = (self.tmp / zt_plot.SETTINGS_FILE).read_text()
        self.assertEqual(self.settings()["figure"]["width"], "double")
        self.assertEqual([m["path"] for m in self.settings()["materials"]], ["A", "B"])
        self.assertIn("# zT contour and transport figures", text)  # the comments survive
        self.assertIn("# single | onehalf | double", text)

    def test_custom_width_and_journal(self):
        journals = list(zt_plot.JOURNAL_WIDTHS_MM)
        self.run_menu(
            ["7", "q"], [str(journals.index("nature") + 1), "4", "120"], target=self.tmp
        )
        fig = self.settings()["figure"]
        self.assertEqual((fig["journal"], fig["width"]), ("nature", 120.0))

    def test_layout_fonts_and_colours(self):
        self.run_menu(
            ["6", "9", "10", "q"],
            [
                "2", "2",                     # columns; concentration on x
                "2", "Times New Roman", "8", "", "2", "",   # serif, font, 8 pt, lw, in, mirror
                # bands; viridis, min, max 3, 12 bands; ticks, their side, label side,
                # label, thickness
                "", "2", "", "3", "12", "", "", "", "", "",
            ],
            target=self.tmp,
        )
        s = self.settings()
        self.assertEqual((s["layout"], s["x_axis"]), ("columns", "concentration"))
        self.assertEqual(s["figure"]["fonts"], ["Times New Roman"])
        self.assertEqual(s["figure"]["font_size"], 8.0)
        self.assertEqual(s["figure"]["tick_direction"], "in")
        self.assertEqual(s["colour"]["cmap"], "viridis")
        self.assertEqual(s["colour"]["zt_max"], 3.0)
        self.assertEqual(s["colour"]["levels"], 12)

    def test_materials_relabel_move_remove(self):
        from unittest import mock

        sub = iter(["l", "m", "r", "q"])
        answers = iter(["1", "SrTiO$_3$", "2", "1", "2"])
        with mock.patch.object(self.menu, "menu_choice", lambda *a, **k: next(sub)), \
                mock.patch.object(self.menu, "ask", lambda *a, **k: next(answers)), \
                mock.patch.object(self.menu, "pause", lambda: None), \
                mock.patch.object(self.menu, "clear_screen", lambda *a, **k: None):
            settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
            self.menu._materials_menu(settings)
        # A relabelled, B moved to the front, then the second (A) removed
        self.assertEqual(self.settings()["materials"], [{"path": "B", "label": "B"}])

    def test_an_invalid_value_is_put_back(self):
        settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
        before = settings.path.read_text()
        error = settings.set(["layout"], "diagonal")
        self.assertIn("layout", error)
        self.assertEqual(settings.path.read_text(), before)
        self.assertEqual(settings.get("layout"), "rows")

    def test_menu_writes_numbers_and_nulls_that_read_back(self):
        settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
        self.assertIsNone(settings.set(["axes", "concentration_range"], [1e18, 1e22]))
        self.assertIsNone(settings.set(["colour", "zt_max"], None))
        text = settings.path.read_text()
        self.assertIn("concentration_range: [1.0e+18, 1.0e+22]", text)
        self.assertIn("zt_max: null", text)
        raw = yaml.safe_load(text)  # what gogophono-zt and other readers see
        self.assertEqual(raw["axes"]["concentration_range"], [1e18, 1e22])

    def test_no_materials_while_editing(self):
        settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
        self.assertIsNone(settings.set_materials([]))
        self.assertIsNone(settings.set(["layout"], "columns"))

    def test_reset_keeps_the_materials(self):
        settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
        settings.set(["figure", "font_size"], 9)
        settings.set_materials([{"path": "B", "label": "Bee"}])
        self.assertIsNone(settings.reset_style())
        s = self.settings()
        self.assertEqual(s["figure"]["font_size"], zt_plot.DEFAULTS["figure"]["font_size"])
        self.assertEqual(s["materials"], [{"path": "B", "label": "Bee"}])

    def test_draw_and_auto_redraw(self):
        self.run_menu(["d", "a", "4", "q"], ["6"], target=self.tmp)  # 6th: max
        self.assertEqual(self.settings()["direction"], "max")
        self.assertTrue((self.tmp / "zT_contour.pdf").is_file())
        self.assertTrue((self.tmp / "zT_contour.png").is_file())

    def test_structure_folder_gets_its_own_settings(self):
        self.run_menu(["q"], [], target=self.tmp / "A", kappa_lattice="lbte")
        path = self.tmp / "A" / "analysis" / "zt" / zt_plot.SETTINGS_FILE
        s = zt_plot.load_settings(path)
        self.assertEqual(s["materials"], [{"path": "../..", "label": "A"}])
        self.assertEqual(s["kappa_lattice"], "lbte")


class StyleTests(unittest.TestCase):
    """The group style: a set of defaults under the file's own values."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        kappa = kappa_rows([0.0, 300.0, 600.0, 900.0])
        make_structure(self.tmp, "A", grid_rows("n") + grid_rows("p", 0.5), kappa)
        make_structure(self.tmp, "B", grid_rows("n", 1.5), kappa)

    def write(self, data):
        path = self.tmp / zt_plot.SETTINGS_FILE
        path.write_text(yaml.safe_dump(data))
        return path

    def test_style_sets_the_defaults_and_the_file_still_wins(self):
        s = zt_plot.load_settings(self.write({
            "style": "group", "materials": [{"path": "A"}], "colour": {"cmap": "magma"},
        }))
        self.assertEqual(s["colour"]["fill"], "smooth")
        self.assertEqual(s["x_axis"], "concentration")
        self.assertEqual(s["carriers"], ["p", "n"])
        self.assertEqual(s["annotations"]["contour_colour"], "red")
        self.assertEqual(s["colour"]["cmap"], "magma")  # the file's own value

    def test_group_template_gives_the_group_defaults(self):
        path = self.tmp / "zt_plot.yaml"
        path.write_text(zt_plot.template_text([("A", "A")], style="group"))
        loaded = zt_plot.load_settings(path)
        for key, value in zt_plot.style_defaults("group").items():
            if key not in ("materials", "style"):
                self.assertEqual(loaded[key], value, key)
        self.assertEqual(loaded["style"], "group")

    def test_unknown_style_and_new_settings_are_named(self):
        with self.assertRaises(ValueError) as ctx:
            zt_plot.load_settings(self.write({
                "style": "fancy", "materials": [{"path": "A"}], "figures": ["zt", "pie"],
                "colour": {"fill": "spray"}, "annotations": {"contour_levels": "some"},
                "electrical_vs_n": {"quantities": ["mass"]},
            }))
        for name in ("style", "figures", "colour.fill", "contour_levels",
                     "electrical_vs_n.quantities"):
            self.assertIn(name, str(ctx.exception))

    def draw(self, **settings):
        base = zt_plot._merge(zt_plot.style_defaults("group"), {
            "style": "group", "materials": [{"path": "A"}, {"path": "B"}], **settings,
        })
        return zt_plot.draw(base, self.tmp)

    def bar_mm(self, fig):
        height = fig.get_size_inches()[1] * 25.4
        cax = [a for a in fig.axes if a.get_label() == "<colorbar>"][0]
        return cax.get_position().height * height

    def test_colour_bar_keeps_its_thickness_whatever_the_panels(self):
        for extra in ({}, {"carriers": ["n"], "materials": [{"path": "A"}]},
                      {"layout": "columns"}, {"figure": {"height_mm": 200}}):
            fig = self.draw(**extra)
            try:
                self.assertAlmostEqual(self.bar_mm(fig), 4.0, delta=0.1, msg=str(extra))
            finally:
                plt.close(fig)

    def test_smooth_fill_and_red_labelled_contours(self):
        from matplotlib.collections import QuadMesh
        from matplotlib.contour import ContourSet

        fig = self.draw()
        try:
            panel = fig.axes[0]
            self.assertTrue(any(isinstance(c, QuadMesh) for c in panel.collections))
            lines = [c for c in panel.collections if isinstance(c, ContourSet)]
            self.assertTrue(lines)
            self.assertEqual(tuple(lines[0].get_edgecolor()[0][:3]), (1.0, 0.0, 0.0))
            self.assertTrue(lines[0].labelTexts)
            texts = [t.get_text() for t in panel.texts]
            self.assertIn("(a) p-type A", texts)
            cax = fig.axes[-1]
            self.assertEqual(cax.get_ylabel(), "$ZT$")  # beside the bar
        finally:
            plt.close(fig)

    def test_auto_contour_levels_are_round_values(self):
        settings = zt_plot.style_defaults("group")
        values = zt_plot.contour_values(settings, [0.0, 3.1])
        self.assertEqual([v for v in values if 0 < v < 3.1], [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        settings["annotations"]["contour_levels"] = [0.25, 1]
        self.assertEqual(zt_plot.contour_values(settings, [0, 3]), [0.25, 1.0])


class CRTATests(unittest.TestCase):
    """kappa / tau^CRTA and tau^CRTA from an RTA kappa file built by hand."""

    def test_crta_by_hand(self):
        import h5py
        import numpy as np
        from gogophono.phono3py_calcs import phono3py_process as p3

        tmp = Path(tempfile.mkdtemp())
        path = tmp / "kappa-m444.hdf5"
        # two modes at one temperature: lifetimes 1/(4 pi gamma) = 1 ps and 0.5 ps
        gamma = np.array([[[1 / (4 * np.pi), 2 / (4 * np.pi), 0.0]]])  # (T, q, band)
        mode_kappa = np.zeros((1, 1, 3, 6))
        mode_kappa[0, 0, 0, :3] = 6.0  # 3 W/mK each once divided by N = 2
        mode_kappa[0, 0, 1, :3] = 2.0
        with h5py.File(path, "w") as f:
            f["temperature"] = [300.0]
            f["kappa"] = mode_kappa.sum(axis=(1, 2)) / 2
            f["mode_kappa"] = mode_kappa
            f["gamma"] = gamma
        temps, kappa, over_tau, tau = p3.crta_table(path)
        self.assertAlmostEqual(kappa[0, 0], 4.0)
        # (6 / 1 ps + 2 / 0.5 ps) / 2 = 5 W/(m K ps); tau = 4 / 5 ps
        self.assertAlmostEqual(over_tau[0, 0], 5.0)
        self.assertAlmostEqual(tau[0, 0], 0.8)
        self.assertTrue(math.isnan(tau[0, 3]))  # no off-diagonal kappa
        csv_path = p3.write_crta_vs_temperature(path, tmp / "crta.csv")
        with open(csv_path) as handle:
            header = handle.readline().strip().split(",")
        self.assertEqual(header, p3.CRTA_COLUMNS)
        self.assertIn("(t^CRTA)_iso [ps]", header)  # the group's CRTA.py names


class LineFigureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        kappa = kappa_rows([0.0, 300.0, 600.0, 900.0], (2.0, 3.0, 4.0))
        _, self.opt_a = make_structure(self.tmp, "A", grid_rows("n") + grid_rows("p", 0.5), kappa)
        make_structure(self.tmp, "B", grid_rows("n", 1.5), kappa)

    def settings(self, style="gogophono", **extra):
        return zt_plot._merge(zt_plot.style_defaults(style), {
            "style": style, "materials": [{"path": "A"}, {"path": "B"}], **extra,
        })

    def visible_panels(self, fig):
        return [ax for ax in fig.axes if ax.get_visible()]

    def test_electrical_against_concentration(self):
        from gogophono.transport import line_plots

        settings = self.settings(electrical_vs_n={"temperature": 650})
        fig = line_plots.draw_electrical(settings, self.tmp, "n")
        try:
            panels = self.visible_panels(fig)
            self.assertEqual(len(panels), 4)
            self.assertEqual(panels[0].get_xscale(), "log")
            self.assertEqual(panels[0].get_yscale(), "log")  # conductivity
            # A n, A p and B n: three lines in each panel
            self.assertEqual(len(panels[0].get_lines()), 3)
            sigma = sorted(max(line.get_ydata()) for line in panels[0].get_lines())
            self.assertAlmostEqual(sigma[-1], 1.5 * 2e5 / 100)  # B, peak, in S/cm
        finally:
            plt.close(fig)

    def test_electrical_against_temperature_with_zt(self):
        from gogophono.transport import line_plots

        settings = self.settings(electrical_vs_t={
            "concentration": 2e20, "quantities": ["power_factor", "zt", "seebeck"], "columns": 2,
        })
        fig = line_plots.draw_electrical(settings, self.tmp, "t")
        try:
            panels = self.visible_panels(fig)
            self.assertEqual(len(panels), 3)
            pf = panels[0].get_lines()[0].get_ydata()
            # 2e5 S/m * (200e-6)^2 = 8e-3 W/(m K^2) = 8 mW/(m K^2) at the 1e20 peak
            self.assertAlmostEqual(max(pf), 8.0)
        finally:
            plt.close(fig)

    def test_lattice_with_and_without_the_crta_analysis(self):
        from gogophono.phono3py_calcs import phono3py_process as p3
        from gogophono.transport import line_plots

        settings = self.settings()
        fig = line_plots.draw_lattice(settings, self.tmp)
        try:
            self.assertEqual(len(fig.axes), 6)  # 3 quantities x 2 materials
            self.assertEqual(len(fig.axes[0].get_lines()), 4)  # xx yy zz iso
            texts = [t.get_text() for ax in fig.axes for t in ax.texts]
            self.assertIn("no data", texts)  # no CRTA file yet
        finally:
            plt.close(fig)
        rows = [{c: 0.0 for c in p3.CRTA_COLUMNS} for _ in range(2)]
        for row, T in zip(rows, (300.0, 600.0)):
            row["T [K]"] = T
            for c in ("xx", "yy", "zz", "iso"):
                row[f"(k/t)_{c} [W/m.K.ps]"] = 2.0
                row[f"(t^CRTA)_{c} [ps]"] = 1.5
        write_csv(p3.crta_csv_path(self.opt_a), rows, p3.CRTA_COLUMNS)
        fig = line_plots.draw_lattice(settings, self.tmp)
        try:
            tau_panel = fig.axes[4]  # third row, first material
            self.assertAlmostEqual(tau_panel.get_lines()[0].get_ydata()[0], 1.5)
        finally:
            plt.close(fig)

    def test_every_figure_is_written_and_a_failure_does_not_stop_the_rest(self):
        path = self.tmp / zt_plot.SETTINGS_FILE
        path.write_text(yaml.safe_dump({
            "style": "group", "materials": [{"path": "A"}, {"path": "B"}],
            "figure": {"formats": ["png"], "dpi": 50},
            # zT on a quantity the data cannot give: only that figure fails
            "electrical_vs_t": {"temperature_range": [2000, 3000]},
        }))
        paths = zt_plot.plot_from_file(path)
        names = {p.stem for p in paths}
        self.assertEqual(names, {"zT_contour", "electrical_vs_concentration", "kappa_lattice"})
        only = zt_plot.plot_from_file(path, figures=["lattice_thermal"])
        self.assertEqual([p.stem for p in only], ["kappa_lattice"])

    def test_cli_draws_one_figure(self):
        path = self.tmp / zt_plot.SETTINGS_FILE
        path.write_text(yaml.safe_dump({
            "materials": [{"path": "A"}], "figure": {"formats": ["png"], "dpi": 50},
        }))
        self.assertEqual(zt_plot.main([str(path), "--figure", "electrical_vs_n"]), 0)
        self.assertTrue((self.tmp / "electrical_vs_concentration.png").is_file())
        self.assertFalse((self.tmp / "zT_contour.png").exists())

    def test_init_in_the_group_style(self):
        self.assertEqual(zt_plot.main(["--init", str(self.tmp), "--style", "group"]), 0)
        s = zt_plot.load_settings(self.tmp / zt_plot.SETTINGS_FILE)
        self.assertEqual((s["style"], s["colour"]["fill"]), ("group", "smooth"))


class StyleMenuTests(MenuBase):
    """The menu's style, figures, contour and line-figure screens."""

    def test_switching_style_keeps_the_data(self):
        settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
        settings.set(["carriers"], ["n"])
        settings.set(["figure", "font_size"], 9)
        self.run_menu(["s", "q"], ["2", "y"], target=self.tmp)
        s = self.settings()
        self.assertEqual(s["style"], "group")
        self.assertEqual(s["carriers"], ["n"])  # kept
        self.assertEqual(s["figure"]["font_size"], 8)  # the group's
        self.assertEqual([m["path"] for m in s["materials"]], ["A", "B"])
        self.run_menu(["r", "q"], ["y"], target=self.tmp)  # reset stays in the style
        self.assertEqual(self.settings()["colour"]["fill"], "smooth")

    def test_figures_and_contours(self):
        self.run_menu(
            ["f", "14", "q"],
            ["1 3",                                   # zT and electrical vs T
             "", "3", "0.5 1 2", "blue", "0.4", "", "y"],  # on, list, colour, width, opacity, labels
            target=self.tmp,
        )
        s = self.settings()
        self.assertEqual(s["figures"], ["zt", "electrical_vs_t"])
        notes = s["annotations"]
        self.assertEqual(notes["contour_levels"], [0.5, 1.0, 2.0])
        self.assertEqual((notes["contour_colour"], notes["contour_width"]), ("blue", 0.4))
        self.assertTrue(notes["line_labels"])

    def test_electrical_screen_sets_limits_and_clears_them(self):
        answers = [
            "700", "",                       # temperature, concentration range
            "seebeck zt",                    # quantities
            "", "1", "none",                 # direction, columns, no log scale
            "y", "0 500", "",                # fixed ranges: seebeck set, zt auto
            "double", "", "",                # width, aspect, output
        ]
        self.run_menu(["15", "q"], answers, target=self.tmp)
        sec = self.settings()["electrical_vs_n"]
        self.assertEqual(sec["temperature"], 700.0)
        self.assertEqual(sec["quantities"], ["seebeck", "zt"])
        self.assertEqual((sec["columns"], sec["log_y"], sec["width"]), (1, [], "double"))
        self.assertEqual(sec["limits"], {"seebeck": [0.0, 500.0]})
        settings = self.menu.Settings(self.menu.settings_path_for(self.tmp))
        self.assertIsNone(settings.unset(["electrical_vs_n", "limits", "seebeck"]))
        self.assertEqual(self.settings()["electrical_vs_n"]["limits"], {})


if __name__ == "__main__":
    unittest.main()
