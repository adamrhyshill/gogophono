"""Directory-structure tests for the gas-phase workflow.

These exercise the path/orchestration logic only -- the chemistry step
(``extract_confs``, which needs a real CIF plus ase/pymatgen/chmpy) is mocked
out, so the tests confirm *where* files land without running any VASP or CIF
parsing.

The modules under test import several heavy third-party libraries at load time
even though the functions exercised here never call them. To keep the test
runnable in a bare interpreter, those libraries are replaced with lightweight
stand-ins *only when they are not installed*; in the full project environment
the real libraries are used instead.
"""

import sys
import types
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _stub_missing_dependencies():
    # tqdm needs to stay iterable (it wraps the batch loops), so give it a
    # transparent pass-through rather than a MagicMock.
    try:
        import tqdm  # noqa: F401
    except Exception:
        fake_tqdm = types.ModuleType("tqdm")
        fake_tqdm.tqdm = lambda iterable=None, *a, **k: (
            iterable if iterable is not None else []
        )
        sys.modules["tqdm"] = fake_tqdm

    # Everything else is only touched inside code paths we don't drive here, so
    # a MagicMock that fabricates any attribute/submodule access is enough.
    optional = [
        "ase",
        "ase.io",
        "pymatgen",
        "pymatgen.core",
        "chmpy",
        "pandas",
        "numpy",
        "matplotlib",
        "prompt_toolkit",
        "prompt_toolkit.completion",
        "importlib_resources",
        "yaml",
    ]
    for name in optional:
        try:
            __import__(name)
        except Exception:
            sys.modules[name] = mock.MagicMock()


_stub_missing_dependencies()

from gogophono.tools.file_search import find_files  # noqa: E402
from gogophono.tools import common_file_conversion  # noqa: E402
from gogophono.tools.common_file_conversion import (  # noqa: E402
    setup_gas_confs,
    batch_confs,
)
from gogophono.workflow.workflow import cif_convert_batch  # noqa: E402
from gogophono.workflow import workflow  # noqa: E402
from gogophono.optimisation import opt_process  # noqa: E402
from gogophono.io_menu import hpc_scripts as hpc  # noqa: E402


def _write(path, text="stub"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _fake_extract_confs(input_struct):
    """Stand-in for extract_confs: drop two gas .poscar files next to its input."""
    p = Path(input_struct)
    _write(p.with_name(p.stem + "_0.poscar"))
    _write(p.with_name(p.stem + "_1.poscar"))


class FindFilesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # a small tree mixing solid POSCARs and gas .poscar files
        _write(self.tmp / "a.cif")
        _write(self.tmp / "sub" / "b.cif")
        _write(self.tmp / "struct1" / "POSCAR")
        _write(self.tmp / "struct1" / "Gas_mols" / "g_0.poscar")
        _write(self.tmp / "struct1" / "Gas_mols" / "g_1.poscar")

    def test_cif_search_is_recursive(self):
        found = find_files(self.tmp, "cif")
        self.assertEqual({p.name for p in found}, {"a.cif", "b.cif"})

    def test_empty_result_is_a_list_not_none(self):
        empty = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty, ignore_errors=True)
        result = find_files(empty, "cif")
        self.assertEqual(result, [])  # would be None before the fix -> len() crash

    def test_unknown_search_type_returns_empty_list(self):
        self.assertEqual(find_files(self.tmp, "not_a_type"), [])

    def test_poscar_search_excludes_gas_poscar_files(self):
        found = find_files(self.tmp, "poscar")
        # only the solid POSCAR, never the gas ".poscar" conformers
        self.assertEqual([p.name for p in found], ["POSCAR"])
        self.assertTrue(all(p.suffix.lower() != ".poscar" for p in found))

    def test_poscar_search_has_no_duplicates(self):
        # regression: the old two-glob search double-counted on case-insensitive
        # (Windows) filesystems
        _write(self.tmp / "struct2" / "POSCAR")
        found = find_files(self.tmp, "poscar")
        self.assertEqual(len(found), len(set(found)))
        self.assertEqual(len(found), 2)

    def test_gas_search_finds_only_poscar_extension(self):
        found = find_files(self.tmp, "gas")
        self.assertEqual({p.name for p in found}, {"g_0.poscar", "g_1.poscar"})

    def test_file_path_input_searches_containing_directory(self):
        # handing a file (not a dir) should search the file's parent
        found = find_files(self.tmp / "a.cif", "cif")
        self.assertEqual({p.name for p in found}, {"a.cif", "b.cif"})


class SetupGasConfsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.patcher = mock.patch.object(
            common_file_conversion, "extract_confs", _fake_extract_confs
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_creates_stem_folder_with_gas_mols_subfolder(self):
        cif = _write(self.tmp / "foo.cif")
        setup_gas_confs(cif)

        struct = self.tmp / "foo"
        gas = struct / "Gas_mols"
        self.assertTrue(gas.is_dir())
        poscars = sorted(gas.glob("*.poscar"))
        self.assertEqual([p.name for p in poscars], ["foo_0.poscar", "foo_1.poscar"])
        # the copied cif is cleaned up so cif searches don't loop on it
        self.assertFalse((gas / "foo.cif").exists())
        # original cif is left untouched
        self.assertTrue(cif.exists())

    def test_layout_matches_batch_gas_optimise_expectations(self):
        # a gas poscar's grandparent must be the structure folder, so that
        # batch_gas_optimise_calc derives conv_parent = <stem>/0_convergence_test
        cif = _write(self.tmp / "foo.cif")
        setup_gas_confs(cif)

        gas_poscar = next((self.tmp / "foo" / "Gas_mols").glob("*.poscar"))
        struct_parent = gas_poscar.parent.parent
        self.assertEqual(struct_parent, self.tmp / "foo")
        self.assertEqual(
            struct_parent / "0_convergence_test",
            self.tmp / "foo" / "0_convergence_test",
        )

    def test_cif_already_inside_stem_folder_is_not_double_nested(self):
        # a cif copy left inside its own stem folder (e.g. by the solid
        # conversion) must reuse that folder, not create <stem>/<stem>/Gas_mols
        inner = self.tmp / "foo"
        cif = _write(inner / "foo.cif")
        setup_gas_confs(cif)

        self.assertTrue((inner / "Gas_mols").is_dir())
        self.assertFalse((inner / "foo").exists())

    def test_folders_land_next_to_cif_regardless_of_cwd(self):
        # regression for the old cwd-relative bug: nested cif, called from an
        # unrelated working directory
        cif = _write(self.tmp / "deep" / "bar.cif")
        other_cwd = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, other_cwd, ignore_errors=True)
        prev = os.getcwd()
        os.chdir(other_cwd)
        try:
            setup_gas_confs(cif)
        finally:
            os.chdir(prev)

        self.assertTrue((self.tmp / "deep" / "bar" / "Gas_mols").is_dir())
        # nothing was written under the unrelated working directory
        self.assertEqual(list(other_cwd.iterdir()), [])


class BatchConfsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.patcher = mock.patch.object(
            common_file_conversion, "extract_confs", _fake_extract_confs
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_processes_every_cif_and_skips_copies_inside_stem_folders(self):
        _write(self.tmp / "x.cif")            # flat -> processed
        _write(self.tmp / "deep" / "z.cif")   # nested -> processed
        _write(self.tmp / "w" / "w.cif")      # copy inside its stem folder -> skipped

        batch_confs(self.tmp)

        self.assertTrue((self.tmp / "x" / "Gas_mols").is_dir())
        self.assertTrue((self.tmp / "deep" / "z" / "Gas_mols").is_dir())
        # skipped: no double-nested folder created for the in-stem copy
        self.assertFalse((self.tmp / "w" / "w" / "Gas_mols").exists())


class BatchGasOptimiseConvLocationTests(unittest.TestCase):
    """batch_gas_optimise_calc must find convergence data whether it was left
    by the batch flow (nested in the stem folder) or by the single-menu flow
    (flat, beside the stem folder)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # gas poscars always live at <stem>/Gas_mols/*.poscar
        _write(self.tmp / "foo" / "Gas_mols" / "foo_0.poscar")

        # capture the conv_parent that opt_gas_setup is invoked with, without
        # running any real optimisation setup
        self.calls = []
        self._patchers = [
            mock.patch.object(
                workflow.opt_process,
                "opt_gas_setup",
                lambda gas, conv_parent, vals, res: self.calls.append(conv_parent),
            ),
            mock.patch.object(
                workflow.conv_process,
                "get_conv_val",
                lambda conv_path: [1, 1, 1, 500],
            ),
            # the real progress() routes stdout through tqdm.write, which the
            # lightweight tqdm stub used in these tests doesn't provide; the bar
            # is irrelevant to path resolution, so make it a pass-through
            mock.patch.object(workflow, "progress", lambda it, **k: it),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    @staticmethod
    def _make_conv_dir(path):
        # validate_conv_dir only requires these two files to exist
        _write(path / "INCAR_CONV")
        _write(path / "KPOINTS_CONV")

    def test_finds_nested_convergence(self):
        self._make_conv_dir(self.tmp / "foo" / "0_convergence_test")

        workflow.batch_gas_optimise_calc(self.tmp, False, [0, 0, 0, 0], None)

        self.assertEqual(self.calls, [self.tmp / "foo" / "0_convergence_test"])

    def test_finds_flat_single_menu_convergence(self):
        self._make_conv_dir(self.tmp / "0_convergence_test")

        workflow.batch_gas_optimise_calc(self.tmp, False, [0, 0, 0, 0], None)

        self.assertEqual(self.calls, [self.tmp / "0_convergence_test"])

    def test_nested_wins_when_both_exist(self):
        self._make_conv_dir(self.tmp / "foo" / "0_convergence_test")
        self._make_conv_dir(self.tmp / "0_convergence_test")

        workflow.batch_gas_optimise_calc(self.tmp, False, [0, 0, 0, 0], None)

        self.assertEqual(self.calls, [self.tmp / "foo" / "0_convergence_test"])

    def test_missing_convergence_is_skipped(self):
        # no convergence anywhere, no override -> file skipped, no setup call
        workflow.batch_gas_optimise_calc(self.tmp, False, [0, 0, 0, 0], None)

        self.assertEqual(self.calls, [])


class GasKpointsAreAlwaysGammaTests(unittest.TestCase):
    """opt_gas_setup must write a gamma-only KPOINTS regardless of the k-mesh in
    the convergence values it is handed (the molecule sits isolated in a box)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # a gas POSCAR to feed in, and a stand-in convergence parent whose
        # .parent is where opt_gas_setup builds the Gas_mols tree
        self.gas_poscar = _write(self.tmp / "foo" / "0_convergence_test" / "mol.poscar")
        self.conv_parent = self.tmp / "foo" / "0_convergence_test"

        # capture the k_points argument write_k_points is called with, and stub
        # out every other side-effecting call so no VASP/HPC work runs
        self.kpoints_calls = []
        patches = {
            "shutil": mock.patch.object(opt_process.shutil, "copy", lambda *a, **k: None),
            "files": mock.patch.object(
                opt_process, "files", lambda pkg: self.tmp / "templates"
            ),
            "create_potcar": mock.patch.object(
                opt_process.vp, "create_potcar", lambda *a, **k: True
            ),
            "resolve": mock.patch.object(
                opt_process.hpc,
                "resolve_resources_for_poscar",
                lambda res, poscar: res,
            ),
            "write_incar": mock.patch.object(
                opt_process.vp, "write_incar", lambda *a, **k: None
            ),
            "incar_change": mock.patch.object(
                opt_process.vp, "incar_change", lambda *a, **k: None
            ),
            "write_kp": mock.patch.object(
                opt_process.vp,
                "write_k_points",
                lambda path, k_points, name: self.kpoints_calls.append(list(k_points)),
            ),
            "check_poscar": mock.patch.object(
                opt_process.vp, "check_poscar", lambda *a, **k: True
            ),
            "job_script": mock.patch.object(
                opt_process.hpc, "write_job_script", lambda *a, **k: "script"
            ),
            "submit": mock.patch.object(
                opt_process.hpc, "submit_job", lambda *a, **k: None
            ),
        }
        for p in patches.values():
            p.start()
            self.addCleanup(p.stop)

    def test_non_gamma_conv_mesh_is_forced_to_gamma(self):
        # convergence says 4x4x4, ENCUT 520 -- gas must still be 1x1x1
        opt_process.opt_gas_setup(
            self.gas_poscar,
            self.conv_parent,
            [4, 4, 4, 520],
            hpc.JobResources(12, "1-0", 1),
        )

        self.assertEqual(self.kpoints_calls, [[1, 1, 1]])


class CifConvertBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        # stand-in for the real cif->vasp conversion: drop a POSCAR next to the
        # cif, as cif_convert would
        def fake_conversion(batch=False, file_path="", fmt_in="", fmt_out="", **kwargs):
            _write(Path(file_path).with_name("POSCAR"))

        self.patcher = mock.patch.object(
            common_file_conversion, "conversion", fake_conversion
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_copied_cif_is_removed_after_conversion(self):
        _write(self.tmp / "foo.cif")
        cif_convert_batch(self.tmp)

        struct = self.tmp / "foo"
        self.assertTrue((struct / "POSCAR").exists())
        # the copied cif must be cleaned up so a rerun can't reprocess it
        self.assertFalse((struct / "foo.cif").exists())
        # the original cif in the parent directory is left untouched
        self.assertTrue((self.tmp / "foo.cif").exists())

    def test_rerun_does_not_double_process_into_nested_folder(self):
        _write(self.tmp / "foo.cif")
        cif_convert_batch(self.tmp)
        cif_convert_batch(self.tmp)

        # no nested foo/foo folder from reprocessing a stray copied cif
        self.assertFalse((self.tmp / "foo" / "foo").exists())

    def test_failure_line_names_message_less_exception(self):
        # a bare StopIteration (what ase.io.read raises for a CIF with no atom
        # sites) has an empty str(); the ERROR line must still say what happened
        _write(self.tmp / "bad.cif")
        printed = []
        with mock.patch.object(
            common_file_conversion, "conversion", side_effect=StopIteration()
        ), mock.patch("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))):
            cif_convert_batch(self.tmp)

        errors = [line for line in printed if line.startswith("ERROR processing")]
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].endswith(": StopIteration"), errors[0])

    def test_already_converted_cif_is_left_alone(self):
        _write(self.tmp / "foo.cif")
        _write(self.tmp / "foo" / "POSCAR", "original")
        cif_convert_batch(self.tmp)
        self.assertEqual((self.tmp / "foo" / "POSCAR").read_text(), "original")

    def _run_capturing(self):
        printed = []
        with mock.patch(
            "builtins.print",
            lambda *a, **k: printed.append(" ".join(map(str, a))),
        ):
            cif_convert_batch(self.tmp)
        return printed

    def test_cif_named_after_its_folder_is_converted_in_place(self):
        cif = _write(self.tmp / "MgO" / "MgO.cif")
        cif_convert_batch(self.tmp)
        self.assertTrue((self.tmp / "MgO" / "POSCAR").exists())
        self.assertFalse((self.tmp / "MgO" / "MgO").exists())
        # the user's own file is kept
        self.assertTrue(cif.exists())

    def test_cif_beside_a_poscar_is_not_converted(self):
        # ambiguous which is wanted: neither is set up, and starting_poscars
        # (not the conversion) reports the folder once
        _write(self.tmp / "MgO" / "POSCAR")
        _write(self.tmp / "MgO" / "mgo_exp.cif")
        printed = self._run_capturing()
        self.assertFalse((self.tmp / "MgO" / "mgo_exp").exists())
        self.assertFalse([line for line in printed if line.startswith("WARNING")])

    def test_cif_in_a_stage_folder_is_ignored(self):
        _write(self.tmp / "MgO" / "1_structure_optimisation" / "relaxed.cif")
        cif_convert_batch(self.tmp)
        self.assertFalse(
            (self.tmp / "MgO" / "1_structure_optimisation" / "relaxed").exists()
        )

    def test_broken_cif_gets_no_folder(self):
        _write(self.tmp / "good.cif")
        _write(self.tmp / "broken.cif")

        def conversion(batch=False, file_path="", fmt_in="", fmt_out="", **kwargs):
            if Path(file_path).stem == "broken":
                raise ValueError("No structure found in the input file.")
            _write(Path(file_path).with_name("POSCAR"))

        with mock.patch.object(common_file_conversion, "conversion", conversion):
            cif_convert_batch(self.tmp)

        self.assertTrue((self.tmp / "good" / "POSCAR").exists())
        # nothing for later steps to find, and the original is untouched
        self.assertFalse((self.tmp / "broken").exists())
        self.assertTrue((self.tmp / "broken.cif").exists())

    def test_conversion_that_skips_without_raising_gets_no_folder(self):
        # cif_convert prints "Skipping file" and returns without a POSCAR
        _write(self.tmp / "broken.cif")
        with mock.patch.object(
            common_file_conversion, "conversion", lambda **kwargs: None
        ):
            cif_convert_batch(self.tmp)
        self.assertFalse((self.tmp / "broken").exists())

    def test_stale_folder_from_older_run_is_cleared(self):
        # older versions left the failed copy behind in its own folder
        _write(self.tmp / "broken.cif")
        _write(self.tmp / "broken" / "broken.cif")
        with mock.patch.object(
            common_file_conversion, "conversion", side_effect=ValueError("bad")
        ):
            cif_convert_batch(self.tmp)
        self.assertFalse((self.tmp / "broken").exists())

    def test_failed_reconversion_keeps_folder_with_other_files(self):
        _write(self.tmp / "foo.cif")
        _write(self.tmp / "foo" / "0_convergence_test" / "INCAR")
        with mock.patch.object(
            common_file_conversion, "conversion", side_effect=ValueError("bad")
        ):
            cif_convert_batch(self.tmp)
        self.assertTrue((self.tmp / "foo" / "0_convergence_test" / "INCAR").exists())
        self.assertFalse((self.tmp / "foo" / "foo.cif").exists())


class StartingPoscarsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_only_new_structures_are_picked(self):
        new = _write(self.tmp / "new" / "POSCAR")
        loose = _write(self.tmp / "POSCAR_extra")
        # a structure already set up, with POSCARs throughout its stages
        done = self.tmp / "done"
        _write(done / "POSCAR")
        _write(done / "0_convergence_test" / "POSCAR")
        _write(done / "1_structure_optimisation" / "POSCAR.Opt")
        _write(done / "1A_structure_optimisation" / "POSCAR")
        _write(done / "2_phonopy_calcs" / "SPOSCAR")
        _write(done / "2_phonopy_calcs" / "POSCAR-001")
        _write(done / "3_phono3py_calcs" / "POSCAR-00001")
        _write(done / "qha_calcs" / "v_0.98" / "POSCAR")
        # stage folders are skipped even when the structure folder is not
        # (yet) set up, e.g. phonons run straight from a POSCAR
        _write(self.tmp / "direct" / "2_phonopy_calcs" / "POSCAR")

        self.assertEqual(
            workflow.starting_poscars(self.tmp), sorted([new, loose])
        )

    def test_folder_with_two_poscars_is_left_out_with_a_warning(self):
        good = _write(self.tmp / "Si" / "POSCAR")
        _write(self.tmp / "MgO" / "POSCAR")
        _write(self.tmp / "MgO" / "POSCAR_2")
        printed = []
        with mock.patch(
            "builtins.print",
            lambda *a, **k: printed.append(" ".join(map(str, a))),
        ):
            found = workflow.starting_poscars(self.tmp, warn=True)
        self.assertEqual(found, [good])
        warnings_ = [line for line in printed if line.startswith("WARNING")]
        self.assertEqual(len(warnings_), 1)
        self.assertIn("POSCAR, POSCAR_2", warnings_[0])

    def test_user_folder_names_with_numbers_are_kept(self):
        poscar = _write(self.tmp / "01_oxides" / "MgO" / "POSCAR")
        self.assertEqual(workflow.starting_poscars(self.tmp), [poscar])


class DescribeExcTests(unittest.TestCase):
    def test_message_less_exception_gives_type_name(self):
        self.assertEqual(workflow._describe_exc(StopIteration()), "StopIteration")

    def test_message_is_prefixed_with_type(self):
        self.assertEqual(
            workflow._describe_exc(KeyError("pot_dir")), "KeyError: 'pot_dir'"
        )


@unittest.skipIf(
    isinstance(sys.modules.get("ase"), mock.MagicMock),
    "needs the real ase exception classes",
)
class BatchReadErrorTests(unittest.TestCase):
    def _read_with(self, exc):
        with mock.patch.object(common_file_conversion.io, "read", side_effect=exc):
            return common_file_conversion.path_find_and_read(
                batch=True, file_path="x.cif"
            )

    def test_empty_structure_file_raises_readable_error(self):
        with self.assertRaisesRegex(ValueError, "No structure found"):
            self._read_with(StopIteration())

    def test_unknown_format_is_caught_not_leaked(self):
        # UnknownFileTypeError is not a ValueError; it used to escape the
        # 'except A and B' clause, which only ever caught B
        from ase.io.formats import UnknownFileTypeError

        with self.assertRaisesRegex(ValueError, "Unsupported file format"):
            self._read_with(UnknownFileTypeError("xyz?"))


class HydrogenTidyTests(unittest.TestCase):
    """Orchestration tests for the missing-hydrogen warning / tidy features.

    The chemistry engines (pymatgen's Structure, Open Babel) are stubbed out, so
    these confirm *which files are acted on* and how the counts/flow behave --
    not the correctness of the added H positions themselves.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_add_hydrogens_returns_empty_without_openbabel(self):
        # Open Babel is an optional, non-declared dependency: when it is absent
        # the call must degrade gracefully to "" rather than raising.
        if "openbabel" in sys.modules:
            self.skipTest("Open Babel is installed; the fallback path is not exercised")
        self.assertEqual(
            common_file_conversion.add_hydrogens_to_cif(self.tmp / "x.cif"), ""
        )

    def test_tidy_processes_every_cif_but_skips_previous_outputs(self):
        _write(self.tmp / "good.cif")  # already complete
        _write(self.tmp / "bad.cif")  # missing H
        _write(self.tmp / "bad_H.cif")  # a previous tidy output -> skipped

        # Open Babel decides deficiency, so tidy hands every non-_H cif to
        # add_hydrogens_to_cif; the _H guard must skip the prior output.
        def fake_add(path, out_path=None, symmetrise=False):
            attempted.append(Path(path).name)
            # only "bad.cif" gains hydrogens
            return Path(path).with_name(Path(path).stem + "_H.cif") if Path(
                path
            ).name == "bad.cif" else ""

        attempted = []
        with mock.patch.object(
            common_file_conversion, "_openbabel", lambda: object()
        ), mock.patch.object(
            common_file_conversion, "add_hydrogens_to_cif", fake_add
        ):
            common_file_conversion.tidy_cifs(self.tmp)

        self.assertEqual(sorted(attempted), ["bad.cif", "good.cif"])

    def test_tidy_reports_missing_openbabel_and_skips_all(self):
        # with no Open Babel, tidy must warn and not touch any file.
        if "openbabel" in sys.modules:
            self.skipTest("Open Babel is installed; the fallback path is not exercised")
        _write(self.tmp / "bad.cif")

        add = mock.MagicMock()
        with mock.patch.object(common_file_conversion, "add_hydrogens_to_cif", add):
            common_file_conversion.tidy_cifs(self.tmp)

        add.assert_not_called()

    def test_cif_convert_interactive_uses_hydrogenated_file(self):
        fixed = self.tmp / "s_H.cif"

        captured = {}

        def fake_structure_from_file(path):
            captured["converted"] = Path(path)
            return mock.MagicMock()

        with mock.patch.object(
            common_file_conversion, "cif_missing_hydrogens", lambda p: True
        ), mock.patch.object(
            common_file_conversion, "_confirm", lambda prompt: True
        ), mock.patch.object(
            common_file_conversion, "add_hydrogens_to_cif", lambda p: fixed
        ), mock.patch.object(
            common_file_conversion.Structure, "from_file", fake_structure_from_file
        ):
            common_file_conversion.cif_convert(self.tmp / "s.cif", interactive=True)

        # the fixed CIF, not the original, is what gets converted
        self.assertEqual(captured["converted"], fixed)

    def test_cif_convert_batch_does_not_add_hydrogens(self):
        # non-interactive (batch) runs must warn but never prompt/modify.
        called = {"added": False}

        def fake_add(path, out_path=None):
            called["added"] = True
            return path

        with mock.patch.object(
            common_file_conversion, "cif_missing_hydrogens", lambda p: True
        ), mock.patch.object(
            common_file_conversion, "add_hydrogens_to_cif", fake_add
        ), mock.patch.object(
            common_file_conversion.Structure, "from_file", lambda p: mock.MagicMock()
        ):
            common_file_conversion.cif_convert(self.tmp / "s.cif", interactive=False)

        self.assertFalse(called["added"])


class CifCliTests(unittest.TestCase):
    """The terminal entry point wires arguments through to the tidy/add/check
    handlers (heavy imports stay lazy, so parsing needs no chemistry libs)."""

    def test_tidy_dispatches_with_symmetrise_flag(self):
        from gogophono.tools import cif_cli

        captured = {}
        with mock.patch(
            "gogophono.tools.common_file_conversion.tidy_cifs",
            lambda folder, symmetrise=False: captured.update(
                folder=folder, symmetrise=symmetrise
            ),
        ):
            rc = cif_cli.main(["tidy", "some/dir", "--symmetrise"])

        self.assertEqual(rc, 0)
        self.assertEqual(captured, {"folder": "some/dir", "symmetrise": True})

    def test_add_reports_failure_when_nothing_written(self):
        from gogophono.tools import cif_cli

        with mock.patch(
            "gogophono.tools.common_file_conversion.add_hydrogens_to_cif",
            lambda cif, out_path=None, symmetrise=False: "",
        ):
            self.assertEqual(cif_cli.main(["add", "x.cif"]), 1)

    def test_check_subcommand_parses(self):
        from gogophono.tools import cif_cli

        args = cif_cli.build_parser().parse_args(["check", "a.cif", "b.cif"])
        self.assertEqual((args.original, args.tidied), ("a.cif", "b.cif"))


if __name__ == "__main__":
    unittest.main()
