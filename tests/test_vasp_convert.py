"""Tests for turning <name>.vasp structure files into structure folders."""

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ase.io import read as ase_read

from gogophono.workflow import workflow


# SnSe-like cell in VASP 5 format (element line present)
VASP5 = """SnSe pnma
1.0
  11.50 0.00 0.00
  0.00 4.15 0.00
  0.00 0.00 4.44
Sn Se
2 2
Direct
  0.12 0.25 0.10
  0.62 0.75 0.40
  0.85 0.25 0.48
  0.35 0.75 0.98
"""

# the same cell with a lattice scale factor and Cartesian coordinates
VASP5_SCALED_CART = """scaled
2.0
  2.00 0.00 0.00
  0.00 2.00 0.00
  0.00 0.00 2.00
Mg O
1 1
Cartesian
  0.0 0.0 0.0
  2.0 2.0 2.0
"""


def _write(path, text=VASP5):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class VaspConvertTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _run(self, root=None):
        # print is captured directly: inside the progress bar, lines are routed
        # around a patched sys.stdout
        printed = []
        with mock.patch(
            "builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))
        ):
            created = workflow.vasp_convert_batch(root or self.tmp)
        return created, "\n".join(printed)

    def test_compound_folders_with_several_phases(self):
        # parent/structure1/structure1_pnma.vasp, structure1_p21c.vasp, ...
        files = [
            _write(self.tmp / s / f"{s}_{phase}.vasp")
            for s in ("structure1", "structure2")
            for phase in ("pnma", "p21c")
        ]
        created, _ = self._run()

        for src in files:
            folder = src.parent / src.stem
            self.assertTrue((folder / "POSCAR").is_file(), folder)
            self.assertIn(folder, created)
            self.assertEqual(src.read_text(), VASP5)  # original untouched
        # each phase is its own structure, with a unique name
        starting = workflow.starting_poscars(self.tmp)
        self.assertEqual(
            sorted(p.parent.name for p in starting),
            ["structure1_p21c", "structure1_pnma", "structure2_p21c", "structure2_pnma"],
        )

    def test_written_poscar_matches_the_structure(self):
        src = _write(self.tmp / "MgO" / "rocksalt.vasp", VASP5_SCALED_CART)
        self._run()
        before = ase_read(str(src), format="vasp")
        after = ase_read(str(src.parent / "rocksalt" / "POSCAR"), format="vasp")
        self.assertEqual(after.get_chemical_symbols(), before.get_chemical_symbols())
        self.assertTrue(abs(after.cell - before.cell).max() < 1e-8)
        self.assertTrue(abs(after.positions - before.positions).max() < 1e-8)
        lines = (src.parent / "rocksalt" / "POSCAR").read_text().splitlines()
        self.assertEqual(lines[5].split(), ["Mg", "O"])  # VASP 5 element line

    def test_rerun_leaves_converted_structures_alone(self):
        _write(self.tmp / "SnSe" / "pnma.vasp")
        self._run()
        poscar = self.tmp / "SnSe" / "pnma" / "POSCAR"
        poscar.write_text("edited by the user")
        created, _ = self._run()
        self.assertEqual(created, [])
        self.assertEqual(poscar.read_text(), "edited by the user")
        self.assertFalse((self.tmp / "SnSe" / "pnma" / "pnma").exists())

    def test_file_named_after_its_folder_is_converted_in_place(self):
        src = _write(self.tmp / "SnSe_pnma" / "SnSe_pnma.vasp")
        created, _ = self._run()
        self.assertTrue((src.parent / "POSCAR").is_file())
        self.assertFalse((src.parent / "SnSe_pnma").exists())
        self.assertEqual(created, [src.parent / "POSCAR"])
        self.assertTrue(src.exists())

    def test_vasp_beside_a_poscar_is_not_converted(self):
        _write(self.tmp / "SnSe" / "POSCAR")
        _write(self.tmp / "SnSe" / "pnma.vasp")
        created, _ = self._run()
        self.assertEqual(created, [])
        self.assertFalse((self.tmp / "SnSe" / "pnma").exists())

    def test_files_in_stage_folders_are_ignored(self):
        _write(self.tmp / "SnSe" / "1_structure_optimisation" / "relaxed.vasp")
        _write(self.tmp / "SnSe" / "analysis" / "phonons" / "cell.vasp")
        created, _ = self._run()
        self.assertEqual(created, [])
        self.assertFalse((self.tmp / "SnSe" / "1_structure_optimisation" / "relaxed").exists())

    def test_unreadable_file_gets_no_folder(self):
        _write(self.tmp / "SnSe" / "good.vasp")
        _write(self.tmp / "SnSe" / "broken.vasp", "not a structure\n")
        _write(self.tmp / "SnSe" / "empty.vasp", "")
        created, out = self._run()
        self.assertEqual(created, [self.tmp / "SnSe" / "good"])
        self.assertFalse((self.tmp / "SnSe" / "broken").exists())
        self.assertFalse((self.tmp / "SnSe" / "empty").exists())
        self.assertIn("ERROR processing", out)
        self.assertIn("Skipped (unreadable, left out of later steps): broken.vasp, empty.vasp", out)

    def test_poscar_named_vasp_files_are_left_to_the_poscar_search(self):
        # POSCAR_1.vasp is already a POSCAR to starting_poscars; converting it
        # too would set the same structure up twice
        src = _write(self.tmp / "SnSe" / "POSCAR_1.vasp")
        created, _ = self._run()
        self.assertEqual(created, [])
        self.assertEqual(workflow.starting_poscars(self.tmp), [src])

    def test_upper_case_extension(self):
        _write(self.tmp / "SnSe" / "pnma.VASP")
        self._run()
        self.assertTrue((self.tmp / "SnSe" / "pnma" / "POSCAR").is_file())

    def test_menu_converts_vasp_files_before_scanning(self):
        import gogophono.main as main

        _write(self.tmp / "SnSe" / "pnma.vasp")
        submitted = {}

        def fake_submit(parent_dir, resources, poscars):
            submitted["poscars"] = poscars

        with mock.patch.object(main, "menu_choice", side_effect=["1", "q"]), \
                mock.patch.object(main, "get_valid_dir", return_value=str(self.tmp)), \
                mock.patch.object(main, "prompt_job_resources", return_value={}), \
                mock.patch.object(main.workflow, "POSCAR_convert_batch", fake_submit), \
                mock.patch.object(main, "pause"), \
                mock.patch.object(main, "clear_screen"), \
                mock.patch.object(main, "_cluster_ready", return_value=True), \
                mock.patch("sys.stdout", io.StringIO()):
            main.workflow_convergence_menu()
        self.assertEqual(
            submitted["poscars"], [self.tmp / "SnSe" / "pnma" / "POSCAR"]
        )


def _capture(func, *args, **kwargs):
    printed = []
    with mock.patch(
        "builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))
    ):
        result = func(*args, **kwargs)
    return result, [line for line in printed if line.startswith("WARNING")]


class LayoutWarningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _convert_and_scan(self):
        _capture(workflow.vasp_convert_batch, self.tmp)
        return _capture(workflow.starting_poscars, self.tmp, warn=True)

    # --- stray POSCAR in a compound folder ---

    def test_stray_poscar_beside_unconverted_phases(self):
        _write(self.tmp / "structure1" / "POSCAR")
        _write(self.tmp / "structure1" / "structure1_pnma.vasp")
        _write(self.tmp / "structure1" / "structure1_p21c.vasp")
        ok = _write(self.tmp / "structure2" / "structure2_pnma.vasp")

        found, warnings_ = self._convert_and_scan()
        # the clean compound is set up; neither the stray POSCAR nor its
        # neighbours are
        self.assertEqual(found, [ok.parent / "structure2_pnma" / "POSCAR"])
        self.assertFalse((self.tmp / "structure1" / "structure1_pnma").exists())
        self.assertEqual(len(warnings_), 1)
        self.assertIn(str(self.tmp / "structure1" / "POSCAR"), warnings_[0])
        self.assertIn("structure1_p21c.vasp, structure1_pnma.vasp", warnings_[0])
        self.assertIn("delete it", warnings_[0])

    def test_stray_poscar_added_after_the_phases_were_converted(self):
        _write(self.tmp / "structure1" / "structure1_pnma.vasp")
        _capture(workflow.vasp_convert_batch, self.tmp)
        _write(self.tmp / "structure1" / "POSCAR")  # dropped in later

        found, warnings_ = self._convert_and_scan()
        self.assertEqual(
            found, [self.tmp / "structure1" / "structure1_pnma" / "POSCAR"]
        )
        self.assertEqual(len(warnings_), 1)
        self.assertIn("structure1_pnma.vasp", warnings_[0])

    def test_stray_poscar_beside_a_cif(self):
        _write(self.tmp / "GeSe" / "POSCAR")
        _write(self.tmp / "GeSe" / "GeSe_pnma.cif")
        found, warnings_ = _capture(workflow.starting_poscars, self.tmp, warn=True)
        self.assertEqual(found, [])
        self.assertIn("GeSe_pnma.cif", warnings_[0])

    def test_source_converted_in_place_is_not_a_stray(self):
        # MgO/MgO.cif and SnSe_pnma/SnSe_pnma.vasp sit beside the POSCAR they
        # produced - the normal result of conversion
        cif_poscar = _write(self.tmp / "MgO" / "POSCAR")
        _write(self.tmp / "MgO" / "MgO.cif")
        _write(self.tmp / "SnSe_pnma" / "SnSe_pnma.vasp")
        found, warnings_ = self._convert_and_scan()
        self.assertEqual(
            found, sorted([cif_poscar, self.tmp / "SnSe_pnma" / "POSCAR"])
        )
        self.assertEqual(warnings_, [])

    def test_already_set_up_folders_are_not_rechecked(self):
        # a structure set up before this check existed keeps going quietly
        _write(self.tmp / "MgO" / "POSCAR")
        _write(self.tmp / "MgO" / "mgo_exp.cif")
        (self.tmp / "MgO" / "0_convergence_test").mkdir()
        found, warnings_ = _capture(workflow.starting_poscars, self.tmp, warn=True)
        self.assertEqual((found, warnings_), ([], []))

    # --- duplicate structure names ---

    def test_matching_phase_names_are_warned_about(self):
        for compound in ("SnSe", "GeSe"):
            _write(self.tmp / compound / "pnma.vasp")
            _write(self.tmp / compound / "cmcm.vasp")
        found, warnings_ = self._convert_and_scan()
        self.assertEqual(len(found), 4)  # still set up - they run independently
        self.assertEqual(len(warnings_), 2)
        cmcm, pnma = warnings_
        self.assertIn("2 structures are called 'cmcm'", cmcm)
        self.assertIn("2 structures are called 'pnma'", pnma)
        self.assertIn(str(Path("GeSe") / "pnma"), pnma)
        self.assertIn(str(Path("SnSe") / "pnma"), pnma)

    def test_unique_names_give_no_warning(self):
        for compound in ("structure1", "structure2"):
            for phase in ("pnma", "p21c"):
                _write(self.tmp / compound / f"{compound}_{phase}.vasp")
        _, warnings_ = self._convert_and_scan()
        self.assertEqual(warnings_, [])

    def test_new_structure_clashing_with_one_already_set_up(self):
        _write(self.tmp / "SnSe" / "pnma" / "0_convergence_test" / "INCAR")
        _write(self.tmp / "SnSe" / "pnma" / "POSCAR")
        _write(self.tmp / "GeSe" / "pnma.vasp")
        found, warnings_ = self._convert_and_scan()
        self.assertEqual(found, [self.tmp / "GeSe" / "pnma" / "POSCAR"])
        self.assertEqual(len(warnings_), 1)
        self.assertIn("'pnma'", warnings_[0])

    def test_later_stages_warn_too(self):
        for compound in ("SnSe", "GeSe"):
            _write(self.tmp / compound / "pnma" / "1_structure_optimisation" / "POSCAR.Opt")
        dirs, warnings_ = _capture(workflow._optimised_structure_dirs, self.tmp)
        self.assertEqual(len(dirs), 2)
        self.assertEqual(len(warnings_), 1)
        self.assertIn("2 structures are called 'pnma'", warnings_[0])


class LayoutFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _names(self, renames):
        return sorted(
            (str(old.relative_to(self.tmp)), new.name) for old, new in renames
        )

    # --- finding issues ---

    def test_issues_found_before_conversion(self):
        _write(self.tmp / "SnSe" / "pnma.vasp")
        _write(self.tmp / "GeSe" / "pnma.cif")
        _write(self.tmp / "PbTe" / "POSCAR")
        _write(self.tmp / "PbTe" / "PbTe_fm3m.vasp")
        issues = workflow.input_layout_issues(self.tmp)
        self.assertEqual(
            issues.strays, [(self.tmp / "PbTe" / "POSCAR", ["PbTe_fm3m.vasp"])]
        )
        self.assertEqual(list(issues.duplicates), ["pnma"])
        self.assertEqual(
            [e.struct_dir for e in issues.duplicates["pnma"]],
            [self.tmp / "GeSe" / "pnma", self.tmp / "SnSe" / "pnma"],
        )

    def test_clean_layout_has_no_issues(self):
        for s in ("structure1", "structure2"):
            for phase in ("pnma", "p21c"):
                _write(self.tmp / s / f"{s}_{phase}.vasp")
        self.assertFalse(workflow.input_layout_issues(self.tmp))

    def test_stage_folders_are_not_searched(self):
        _write(self.tmp / "a" / "pnma" / "POSCAR")
        _write(self.tmp / "a" / "pnma" / "2_phonopy_calcs" / "pnma" / "POSCAR")
        self.assertFalse(workflow.input_layout_issues(self.tmp))

    # --- prefix renames ---

    def test_prefix_renames_sources_and_converted_folders(self):
        _write(self.tmp / "SnSe" / "pnma.vasp")
        _write(self.tmp / "SnSe" / "pnma" / "POSCAR")  # converted, not set up
        _write(self.tmp / "GeSe" / "pnma" / "pnma.cif")  # in place, not converted
        _write(self.tmp / "PbSe" / "pnma" / "POSCAR")  # a POSCAR given directly
        renames, unresolved = workflow.plan_prefix_renames(
            workflow.input_layout_issues(self.tmp)
        )
        self.assertEqual(unresolved, [])
        self.assertEqual(self._names(renames), sorted([
            (str(Path("SnSe/pnma.vasp")), "SnSe_pnma.vasp"),
            (str(Path("SnSe/pnma")), "SnSe_pnma"),
            (str(Path("GeSe/pnma/pnma.cif")), "GeSe_pnma.cif"),
            (str(Path("GeSe/pnma")), "GeSe_pnma"),
            (str(Path("PbSe/pnma")), "PbSe_pnma"),
        ]))

        workflow.apply_renames(renames)
        self.assertTrue((self.tmp / "SnSe" / "SnSe_pnma.vasp").is_file())
        self.assertTrue((self.tmp / "SnSe" / "SnSe_pnma" / "POSCAR").is_file())
        # still converted in place: file and folder share the new name
        self.assertTrue((self.tmp / "GeSe" / "GeSe_pnma" / "GeSe_pnma.cif").is_file())
        self.assertTrue((self.tmp / "PbSe" / "PbSe_pnma" / "POSCAR").is_file())
        self.assertFalse(workflow.input_layout_issues(self.tmp))

        # and conversion then sets each one up under its new name, once
        _capture(workflow.vasp_convert_batch, self.tmp)
        found, warnings_ = _capture(workflow.starting_poscars, self.tmp, warn=True)
        self.assertEqual(
            sorted(p.parent.name for p in found), ["PbSe_pnma", "SnSe_pnma"]
        )
        self.assertEqual(warnings_, [])

    def test_set_up_structures_keep_their_names(self):
        _write(self.tmp / "SnSe" / "pnma" / "POSCAR")
        (self.tmp / "SnSe" / "pnma" / "0_convergence_test").mkdir()
        _write(self.tmp / "GeSe" / "pnma.vasp")
        renames, unresolved = workflow.plan_prefix_renames(
            workflow.input_layout_issues(self.tmp)
        )
        # only the new one moves - which is enough to end the clash
        self.assertEqual(self._names(renames), [(str(Path("GeSe/pnma.vasp")), "GeSe_pnma.vasp")])
        self.assertEqual(unresolved, [])

    def test_clash_between_set_up_structures_is_left_alone(self):
        for compound in ("SnSe", "GeSe"):
            _write(self.tmp / compound / "pnma" / "POSCAR")
            (self.tmp / compound / "pnma" / "0_convergence_test").mkdir()
        renames, unresolved = workflow.plan_prefix_renames(
            workflow.input_layout_issues(self.tmp)
        )
        self.assertEqual(renames, [])
        self.assertIn("already set up", unresolved[0])

    def test_prefix_that_would_still_clash_is_not_applied(self):
        # same compound name in two places: SnSe_pnma twice after prefixing
        _write(self.tmp / "batch1" / "SnSe" / "pnma.vasp")
        _write(self.tmp / "batch2" / "SnSe" / "pnma.vasp")
        renames, unresolved = workflow.plan_prefix_renames(
            workflow.input_layout_issues(self.tmp)
        )
        self.assertEqual(renames, [])
        self.assertEqual(len(unresolved), 2)
        self.assertIn("rename it by hand", unresolved[0])

    def test_prefix_that_matches_an_existing_structure_is_not_applied(self):
        _write(self.tmp / "SnSe" / "pnma.vasp")
        _write(self.tmp / "GeSe" / "pnma.vasp")
        _write(self.tmp / "elsewhere" / "SnSe_pnma" / "POSCAR")
        renames, unresolved = workflow.plan_prefix_renames(
            workflow.input_layout_issues(self.tmp)
        )
        self.assertEqual(self._names(renames), [(str(Path("GeSe/pnma.vasp")), "GeSe_pnma.vasp")])
        self.assertEqual(len(unresolved), 1)
        self.assertIn("'SnSe_pnma'", unresolved[0])

    # --- stray POSCAR ---

    def test_move_stray_poscar(self):
        poscar = _write(self.tmp / "SnSe" / "POSCAR", "stray")
        moved = workflow.move_stray_poscar(poscar, "SnSe_other")
        self.assertEqual(moved, self.tmp / "SnSe" / "SnSe_other" / "POSCAR")
        self.assertEqual(moved.read_text(), "stray")
        self.assertFalse(poscar.exists())

    def test_move_stray_poscar_rejects_bad_names(self):
        poscar = _write(self.tmp / "SnSe" / "POSCAR")
        (self.tmp / "SnSe" / "taken").mkdir()
        for bad in ("", "a/b", "..", "my_POSCAR", "taken", "2_phonopy_calcs"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                workflow.move_stray_poscar(poscar, bad)
        self.assertTrue(poscar.exists())

    # --- the interactive step ---

    def _menu(self, answers, confirms):
        import gogophono.main as main

        printed = []
        with mock.patch.object(main, "ask", side_effect=answers), \
                mock.patch.object(main, "get_confirm", side_effect=confirms), \
                mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            main.fix_input_layout_menu(self.tmp)
        return "\n".join(printed)

    def test_menu_deletes_stray_then_renames_clashes(self):
        _write(self.tmp / "GeSe" / "POSCAR")
        _write(self.tmp / "GeSe" / "pnma.vasp")
        _write(self.tmp / "SnSe" / "pnma.vasp")
        # 'x' is re-asked; 'd' + yes deletes; then yes to the renames
        out = self._menu(["x", "d"], [True, True])
        self.assertFalse((self.tmp / "GeSe" / "POSCAR").exists())
        self.assertTrue((self.tmp / "GeSe" / "GeSe_pnma.vasp").exists())
        self.assertTrue((self.tmp / "SnSe" / "SnSe_pnma.vasp").exists())
        self.assertIn("Please enter d, m or s", out)
        self.assertIn("-> GeSe_pnma.vasp", out)

    def test_menu_moves_stray_and_retries_a_bad_name(self):
        _write(self.tmp / "SnSe" / "POSCAR")
        _write(self.tmp / "SnSe" / "SnSe_pnma.vasp")
        out = self._menu(["m", "my_POSCAR", "m", "SnSe_other"], [])
        self.assertTrue((self.tmp / "SnSe" / "SnSe_other" / "POSCAR").exists())
        self.assertIn("Not moved", out)
        self.assertFalse(workflow.input_layout_issues(self.tmp))

    def test_menu_declining_changes_nothing(self):
        _write(self.tmp / "GeSe" / "POSCAR")
        _write(self.tmp / "GeSe" / "GeSe_pnma.vasp")
        _write(self.tmp / "a" / "pnma.vasp")
        _write(self.tmp / "b" / "pnma.vasp")
        self._menu(["s"], [False])
        self.assertTrue((self.tmp / "GeSe" / "POSCAR").exists())
        self.assertTrue((self.tmp / "a" / "pnma.vasp").exists())
        self.assertTrue((self.tmp / "b" / "pnma.vasp").exists())

    def test_menu_is_silent_for_a_clean_layout(self):
        _write(self.tmp / "SnSe" / "SnSe_pnma.vasp")
        self.assertEqual(self._menu([], []), "")


if __name__ == "__main__":
    unittest.main()
