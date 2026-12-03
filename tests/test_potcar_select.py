import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import accuracy
from gogophono.tools import potcar_select as ps
from gogophono.tools import vasp_parse


def _set(version="64", functional="PBE"):
    return ps.PotSet(version, functional)


class ReferenceTableTests(unittest.TestCase):
    def test_all_eight_tables_parse(self):
        tables = ps.load_reference()
        self.assertEqual(
            sorted(tables),
            sorted(
                [
                    ("64", "PBE", "standard"),
                    ("64", "PBE", "gw"),
                    ("64", "PBE", "reference"),
                    ("64", "LDA", "standard"),
                    ("64", "LDA", "gw"),
                    ("54", "PBE", "standard"),
                    ("54", "PBE", "gw"),
                    ("54", "LDA", "standard"),
                    ("54", "LDA", "gw"),
                ]
            ),
        )
        # full PBE standard tables run H..Cm
        self.assertEqual(len(tables[("64", "PBE", "standard")]), 96)
        self.assertEqual(len(tables[("54", "PBE", "standard")]), 96)

    def test_known_entries(self):
        tables = ps.load_reference()
        self.assertEqual(tables[("64", "PBE", "standard")]["Sn"], ("Sn_d", 14, 241.083))
        self.assertEqual(tables[("64", "PBE", "standard")]["Ge"], ("Ge_d", 14, 310.294))
        # the October 2026 change: .64 standard moved Mg to Mg_pv, .54 kept Mg
        self.assertEqual(tables[("64", "PBE", "standard")]["Mg"][0], "Mg_pv")
        self.assertEqual(tables[("54", "PBE", "standard")]["Mg"][0], "Mg")
        self.assertEqual(tables[("54", "PBE", "standard")]["Yb"][0], "Yb_2")
        self.assertEqual(tables[("64", "PBE", "reference")]["O"][0], "O_h_GW")
        self.assertEqual(tables[("64", "LDA", "gw")]["Sn"], ("Sn_d_GW", 14, 260.086))

    def test_space_separated_rows_and_prose_end_tables(self):
        text = (
            "Standard potentials (PBE, potpaw.64)\n"
            "Element Potential Number of valence electrons ENMAX [eV] SHA256\n"
            "In In_d 13 239.211\n"
            "Sn Sn_d 14 241.083\n"
            "In this paragraph prose follows the table\n"
            "Pb Pb_d 14 237.835\n"
        )
        tables = ps.parse_reference(text)
        self.assertEqual(set(tables[("64", "PBE", "standard")]), {"In", "Sn"})


class DetectPotSetTests(unittest.TestCase):
    def setUp(self):
        ps.detect_pot_set.cache_clear()

    def test_from_folder_name(self):
        cases = {
            "/opt/vasp/potpaw_PBE.54": ("54", "PBE"),
            "/opt/vasp/potpaw_PBE.64/": ("64", "PBE"),
            "/opt/vasp/potpaw_LDA.64": ("64", "LDA"),
            "/opt/vasp/potpaw_LDA.54": ("54", "LDA"),
            "/opt/vasp/PBE_64": ("64", "PBE"),
        }
        for pot_dir, expected in cases.items():
            with self.subTest(pot_dir=pot_dir):
                found = ps.detect_pot_set(pot_dir)
                self.assertEqual((found.version, found.functional), expected)
                self.assertEqual(found.notes, ())

    def test_config_overrides_win(self):
        found = ps.detect_pot_set("/opt/vasp/potpaw_PBE.54", "potpaw.64", "lda")
        self.assertEqual((found.version, found.functional), ("64", "LDA"))

    def test_bad_pot_set_override(self):
        with self.assertRaises(ValueError):
            ps.detect_pot_set("/x/potpaw_PBE.54", "latest")

    def test_unnamed_folder_read_from_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            pot_dir = Path(tmp) / "pseudo"
            (pot_dir / "H").mkdir(parents=True)
            (pot_dir / "Yb_h").mkdir()  # only in potpaw.64
            (pot_dir / "H" / "POTCAR").write_text(
                "  PAW H 15Jun2001\n   LEXCH  = CA    exchange correlation\n"
            )
            found = ps.detect_pot_set(str(pot_dir))
            self.assertEqual((found.version, found.functional), ("64", "LDA"))
            self.assertEqual(found.notes, ())

    def test_unknown_folder_defaults_with_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            found = ps.detect_pot_set(tmp)
        self.assertEqual((found.version, found.functional), ("54", "PBE"))
        self.assertEqual(len(found.notes), 2)

    def test_versions_outside_the_tables(self):
        newer = ps.detect_pot_set("/x/potpaw_PBE.66")
        self.assertEqual(newer.version, "64")
        older = ps.detect_pot_set("/x/potpaw_PBE.52")
        self.assertEqual(older.version, "54")
        self.assertTrue(newer.notes and older.notes)


class ChoosePotentialsTests(unittest.TestCase):
    def test_sn_ge_every_set(self):
        for version in ("54", "64"):
            for functional in ("PBE", "LDA"):
                names, notes = ps.choose_potentials(
                    ["Sn", "Ge", "Se"], _set(version, functional), "standard"
                )
                self.assertEqual(names, ["Sn_d", "Ge_d", "Se"])
                self.assertEqual(notes, [])

    def test_set_decides_name(self):
        elements = ["Mg", "Ni", "O"]
        self.assertEqual(
            ps.choose_potentials(elements, _set("64"), "standard")[0],
            ["Mg_pv", "Ni_pv", "O"],
        )
        self.assertEqual(
            ps.choose_potentials(elements, _set("54"), "standard")[0],
            ["Mg", "Ni", "O"],
        )

    def test_options_per_set(self):
        self.assertEqual(ps.accuracy_options(_set("64")), ("standard", "gw", "high"))
        self.assertEqual(ps.accuracy_options(_set("64", "LDA")), ("standard", "gw", "high"))
        self.assertEqual(ps.accuracy_options(_set("54")), ("standard", "high"))

    def test_64_unoccupied_is_gw_and_high_is_reference(self):
        names, notes = ps.choose_potentials(["Sr", "Ti", "O"], _set("64"), "gw")
        self.assertEqual(names, ["Sr_sv_GW", "Ti_sv_GW", "O_GW"])
        self.assertEqual(notes, [])
        names, notes = ps.choose_potentials(["Sr", "Ti", "O"], _set("64"), "high")
        self.assertEqual(names, ["Sr_sv_GW", "Ti_sv_GW", "O_h_GW"])
        self.assertEqual(notes, [])
        # the reference table carries the hard lanthanides
        self.assertEqual(ps.choose_potentials(["Eu"], _set("64"), "high")[0], ["Eu_h"])

    def test_54_high_is_the_gw_table_without_a_note(self):
        for functional in ("PBE", "LDA"):
            with self.subTest(functional=functional):
                names, notes = ps.choose_potentials(
                    ["Sn", "Ge", "O"], _set("54", functional), "high"
                )
                self.assertEqual(names, ["Sn_d_GW", "Ge_d_GW", "O_GW"])
                self.assertEqual(notes, [])

    def test_gw_falls_back_to_standard_for_missing_element(self):
        # the GW tables have no lanthanides Pr-Lu
        names, notes = ps.choose_potentials(["Eu", "O"], _set("64"), "gw")
        self.assertEqual(names, ["Eu_3", "O_GW"])
        self.assertEqual(len(notes), 1)
        self.assertIn("Eu", notes[0])

    def test_64_lda_high_falls_back_to_gw_with_note(self):
        # VASP gives no LDA reference table
        names, notes = ps.choose_potentials(["Sn"], _set("64", "LDA"), "high")
        self.assertEqual(names, ["Sn_d_GW"])
        self.assertEqual(len(notes), 1)
        self.assertIn("no reference table", notes[0])

    def test_element_in_no_table_uses_bare_symbol(self):
        names, notes = ps.choose_potentials(["Cf"], _set("64"), "standard")
        self.assertEqual(names, ["Cf"])
        self.assertEqual(len(notes), 1)


class CreatePotcarTests(unittest.TestCase):
    def setUp(self):
        ps.detect_pot_set.cache_clear()
        ps._reported.clear()
        accuracy.reset_overrides()
        self.addCleanup(accuracy.reset_overrides)
        self.addCleanup(accuracy.set_accuracy, accuracy.get_accuracy())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.pot_dir = root / "potpaw_PBE.64"
        for name in ("Sn_d", "Se", "Sn_d_GW", "Se_GW"):
            (self.pot_dir / name).mkdir(parents=True)
            (self.pot_dir / name / "POTCAR").write_bytes(
                f"PAW_PBE {name}\nEnd of Dataset\n".encode()
            )
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        self.poscar = self.run_dir / "POSCAR"
        self.poscar.write_text(
            "SnSe\n1.0\n4 0 0\n0 4 0\n0 0 4\nSn Se\n1 1\nDirect\n"
            "0 0 0\n0.5 0.5 0.5\n"
        )

    def _create(self, **extra):
        config = {"pot_dir": str(self.pot_dir), **extra}
        with mock.patch.object(vasp_parse, "get_config", return_value=config), \
                mock.patch("sys.stdout", io.StringIO()):
            return vasp_parse.create_potcar(self.poscar)

    def test_config_pot_overrides_apply(self):
        accuracy.set_accuracy("standard")
        self.assertTrue(self._create(pot_overrides={"Sn": "Sn_d_GW"}))
        self.assertIn(b"PAW_PBE Sn_d_GW", (self.run_dir / "POTCAR").read_bytes())

    def test_menu_change_outlasts_config(self):
        accuracy.set_accuracy("standard")
        self.assertTrue(self._create(pot_overrides={"Sn": "Sn_d_GW"}))
        # the user reverts Sn in the menu; the config is not re-applied
        accuracy.clear_override("Sn")
        self.assertTrue(self._create(pot_overrides={"Sn": "Sn_d_GW"}))
        self.assertTrue(
            (self.run_dir / "POTCAR").read_bytes().startswith(b"PAW_PBE Sn_d\n")
        )
        self.assertEqual(accuracy.get_config_overrides(), {"Sn": "Sn_d_GW"})

    def test_concatenates_in_poscar_order(self):
        accuracy.set_accuracy("standard")
        self.assertTrue(self._create())
        self.assertEqual(
            (self.run_dir / "POTCAR").read_bytes(),
            b"PAW_PBE Sn_d\nEnd of Dataset\nPAW_PBE Se\nEnd of Dataset\n",
        )

    def test_hand_picked_potential_wins(self):
        accuracy.set_accuracy("standard")
        accuracy.set_override("Se", "Se_GW")
        self.addCleanup(accuracy.clear_override)
        self.assertTrue(self._create())
        self.assertEqual(
            (self.run_dir / "POTCAR").read_bytes(),
            b"PAW_PBE Sn_d\nEnd of Dataset\nPAW_PBE Se_GW\nEnd of Dataset\n",
        )

    def test_follows_menu_accuracy(self):
        accuracy.set_accuracy("gw")
        self.assertTrue(self._create())
        self.assertIn(b"PAW_PBE Sn_d_GW", (self.run_dir / "POTCAR").read_bytes())

    def test_missing_potential_leaves_no_potcar(self):
        accuracy.set_accuracy("standard")
        (self.run_dir / "POTCAR").write_text("stale")
        (self.pot_dir / "Se" / "POTCAR").unlink()
        self.assertFalse(self._create())
        self.assertFalse((self.run_dir / "POTCAR").exists())


class OverrideNoteTests(unittest.TestCase):
    def setUp(self):
        ps.detect_pot_set.cache_clear()

    def test_stale_override_is_flagged(self):
        # the user moved pot_dir to a .54 LDA set but left the old overrides
        found = ps.detect_pot_set("/x/potpaw_LDA.54", 64, "PBE")
        self.assertEqual((found.version, found.functional), ("64", "PBE"))
        self.assertEqual(len(found.notes), 2)

    def test_agreeing_override_is_quiet(self):
        self.assertEqual(ps.detect_pot_set("/x/potpaw_PBE.64", 64, "PBE").notes, ())

    def test_new_path_is_detected_afresh(self):
        self.assertEqual(ps.detect_pot_set("/x/potpaw_PBE.54").version, "54")
        self.assertEqual(ps.detect_pot_set("/x/potpaw_PBE.64").version, "64")


class FunctionalCheckTests(unittest.TestCase):
    def test_incar_functional(self):
        cases = [
            ({}, None),
            ({"GGA": "PS"}, "GGA"),
            ({"GGA": "PE"}, "GGA"),
            ({"GGA": "CA"}, "LDA"),
            ({"XC": "LDA"}, "LDA"),
            ({"METAGGA": "R2SCAN"}, "GGA"),
            ({"METAGGA": "NONE", "GGA": "CA"}, "LDA"),
            ({"LHFCALC": ".TRUE.", "GGA": "PE"}, "GGA"),
            ({"LHFCALC": ".FALSE.", "GGA": "CA"}, "LDA"),
        ]
        for incar, family in cases:
            with self.subTest(incar=incar):
                self.assertEqual(ps.incar_functional(incar)[0], family)

    def test_mismatches(self):
        self.assertIsNone(ps.functional_mismatch({"GGA": "PS"}, {"PBE"}))
        self.assertIsNone(ps.functional_mismatch({}, {"LDA"}))
        self.assertIsNone(ps.functional_mismatch({"GGA": "CA"}, {"LDA"}))
        self.assertIn("LDA potentials", ps.functional_mismatch({"GGA": "PS"}, {"LDA"}))
        self.assertIn("hybrid", ps.functional_mismatch({"LHFCALC": True}, {"LDA"}))
        self.assertIn("PBE potentials", ps.functional_mismatch({"GGA": "CA"}, {"PBE"}))
        self.assertIn("mixes", ps.functional_mismatch({}, {"PBE", "LDA"}))

    def test_check_functional_reads_files_and_warns_once(self):
        ps._reported.clear()
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            for name in ("a", "b"):
                run = Path(tmp) / name
                run.mkdir()
                (run / "INCAR").write_text("GGA = PS\nENCUT = 520\n")
                (run / "POTCAR").write_text(
                    "  PAW Sn_d 06Sep2000\n   LEXCH  = CA\n"
                    "  PAW Se 06Sep2000\n   LEXCH  = CA\n"
                )
                with mock.patch("sys.stdout", out):
                    message = vasp_parse.check_functional(run / "INCAR")
                self.assertIn("LDA potentials", message)
            # two folders, one printed warning
            self.assertEqual(out.getvalue().count("WARNING"), 1)
            # nothing to compare without a POTCAR
            (Path(tmp) / "a" / "POTCAR").unlink()
            self.assertIsNone(vasp_parse.check_functional(Path(tmp) / "a" / "INCAR"))


class HandPickTests(unittest.TestCase):
    def test_parse_elements(self):
        cases = {
            "Sn Se": ["Sn", "Se"],
            "sn, se": ["Sn", "Se"],
            "SnSe2": ["Sn", "Se"],
            "SrTiO3": ["Sr", "Ti", "O"],
            "O O2 o": ["O"],
            "  ": [],
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(ps.parse_elements(text), expected)

    def test_available_potentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            pot_dir = Path(tmp)
            headers = {
                "S": (6, 258.689), "S_h": (6, 402.0), "Sn": (4, 103.2),
                "Sn_d": (14, 241.083), "Sn_d_GW": (14, 260.066), "Se": (6, 211.555),
                "H": (1, 250.0), "H.5": (0.5, 250.0),
            }
            for name, (zval, enmax) in headers.items():
                (pot_dir / name).mkdir()
                (pot_dir / name / "POTCAR").write_text(
                    f"  PAW_PBE {name}\n   POMASS =  1.0; ZVAL   =  {zval}    mass and valenz\n"
                    f"   ENMAX  =  {enmax}; ENMIN  =  100.0 eV\n"
                )
            (pot_dir / "Sn_empty").mkdir()  # no POTCAR: not offered
            self.assertEqual(
                [row[0] for row in ps.available_potentials(pot_dir, "S")], ["S", "S_h"]
            )
            self.assertEqual(
                ps.available_potentials(pot_dir, "Sn"),
                [("Sn", 4.0, 103.2), ("Sn_d", 14.0, 241.083), ("Sn_d_GW", 14.0, 260.066)],
            )
            self.assertEqual(
                [row[0] for row in ps.available_potentials(pot_dir, "H")], ["H", "H.5"]
            )
            self.assertEqual(ps.available_potentials(pot_dir, "Ge"), [])
        self.assertEqual(ps.available_potentials("/no/such/dir", "Sn"), [])

    def test_override_in_choose_potentials(self):
        names, notes = ps.choose_potentials(
            ["Sn", "Se"], _set("64"), "standard", overrides={"Sn": "Sn"}
        )
        self.assertEqual(names, ["Sn", "Se"])
        self.assertEqual(notes, [])
        # an override also beats an element VASP does not list
        names, notes = ps.choose_potentials(["Cf"], _set("64"), "high", {"Cf": "Cf_x"})
        self.assertEqual((names, notes), (["Cf_x"], []))

    def test_override_store(self):
        self.addCleanup(accuracy.clear_override)
        accuracy.set_override("Sn", "Sn")
        accuracy.set_override("Ge", "Ge_d_GW")
        accuracy.clear_override("Sn")
        self.assertEqual(accuracy.get_overrides(), {"Ge": "Ge_d_GW"})
        accuracy.clear_override()
        self.assertEqual(accuracy.get_overrides(), {})


class ConfigOverrideTests(unittest.TestCase):
    def setUp(self):
        ps._reported.clear()
        accuracy.reset_overrides()
        self.addCleanup(accuracy.reset_overrides)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pot_dir = Path(self.tmp.name)
        for name in ("Sn_d_GW", "Se", "No"):
            (self.pot_dir / name).mkdir()
            (self.pot_dir / name / "POTCAR").write_text("PAW\n")

    def _config(self, text):
        import yaml

        data = yaml.safe_load(text) or {}
        data["pot_dir"] = str(self.pot_dir)
        return data

    def test_valid_block(self):
        overrides, notes = ps.config_overrides(
            self._config("pot_overrides:\n  Sn: Sn_d_GW\n  Se: Se\n")
        )
        self.assertEqual(overrides, {"Sn": "Sn_d_GW", "Se": "Se"})
        self.assertEqual(notes, [])

    def test_absent_or_wrong_shape(self):
        self.assertEqual(ps.config_overrides(self._config("")), ({}, []))
        overrides, notes = ps.config_overrides(self._config("pot_overrides: Sn_d_GW\n"))
        self.assertEqual(overrides, {})
        self.assertEqual(len(notes), 1)

    def test_bare_no_is_flagged_and_quoted_no_works(self):
        # YAML 1.1 reads a bare No as false
        overrides, notes = ps.config_overrides(self._config("pot_overrides:\n  No: No\n"))
        self.assertEqual(overrides, {})
        self.assertIn("quote", notes[0])
        overrides, notes = ps.config_overrides(
            self._config("pot_overrides:\n  'No': 'No'\n")
        )
        self.assertEqual((overrides, notes), ({"No": "No"}, []))

    def test_suspicious_entries_kept_with_notes(self):
        overrides, notes = ps.config_overrides(
            self._config("pot_overrides:\n  Sn: Se\n  Ge: Ge_d_GW\n  Te:\n")
        )
        # Sn -> Se looks wrong; Ge_d_GW is missing; Te has no value (dropped)
        self.assertEqual(overrides, {"Sn": "Se", "Ge": "Ge_d_GW"})
        self.assertEqual(len(notes), 3)

    def test_seeded_once(self):
        with mock.patch("sys.stdout", io.StringIO()):
            ps.load_config_overrides(self._config("pot_overrides:\n  Sn: Sn_d_GW\n"))
            accuracy.set_override("Se", "Se")
            ps.load_config_overrides(self._config("pot_overrides:\n  Sn: Sn\n"))
        self.assertEqual(accuracy.get_overrides(), {"Sn": "Sn_d_GW", "Se": "Se"})


class AccuracySettingTests(unittest.TestCase):
    def test_rejects_unknown(self):
        with self.assertRaises(ValueError):
            accuracy.set_accuracy("reference")


if __name__ == "__main__":
    unittest.main()
