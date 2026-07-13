"""Directory-structure tests for the high-throughput phonopy workflow.

These exercise the path/orchestration logic of the two batch phonopy stages
(``batch_phonopy_setup`` and ``batch_force_constants``) only -- the phonopy /
VASP steps they drive are mocked out, so the tests confirm *which* structures
get processed and *which* optimisation path is carried forward, without running
any phonopy command or submitting anything.

As with test_gas_workflow, heavy third-party libraries the modules import at load
time are replaced with lightweight stand-ins only when they are not installed.
"""

import sys
import types
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock


def _stub_missing_dependencies():
    try:
        import tqdm  # noqa: F401
    except Exception:
        fake_tqdm = types.ModuleType("tqdm")
        fake_tqdm.tqdm = lambda iterable=None, *a, **k: (
            iterable if iterable is not None else []
        )
        sys.modules["tqdm"] = fake_tqdm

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

from gogophono.workflow import workflow  # noqa: E402
from gogophono.phonopy_calcs import phonopy_process  # noqa: E402
from gogophono.tools import vasp_parse  # noqa: E402
from gogophono.io_menu import hpc_scripts as hpc  # noqa: E402


def _numpy_available():
    try:
        import numpy  # noqa: F401

        # the shared stub replaces numpy with a MagicMock when it isn't installed
        return not isinstance(numpy, mock.MagicMock)
    except Exception:
        return False


def _write(path, text="stub"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _make_opt(struct_dir, label="1"):
    """Create a completed optimisation folder (validate_opt_dir passes)."""
    opt_dir = struct_dir / f"{label}_structure_optimisation"
    _write(opt_dir / "POSCAR.Opt")
    return opt_dir


class BatchPhonopySetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        # record the opt paths each mocked phonopy step is invoked with
        self.setup_calls = []
        self.submit_calls = []
        # auto-sizing is exercised on its own (SupercellSizingTests); here it is
        # stubbed to a fixed multiplier that also records the POSCAR it was asked
        # to size, so the orchestration/override logic is tested without numpy
        self.autosize_calls = []
        self._patchers = [
            mock.patch.object(
                workflow.phonopy_process,
                "supercell_for_target_length",
                lambda poscar, target: (
                    self.autosize_calls.append((Path(poscar), target))
                    or [2, 2, 2]
                ),
            ),
            mock.patch.object(
                workflow.phonopy_process,
                "phonopy_setup",
                lambda disp, opt_path, exists, *a, **k: self.setup_calls.append(
                    (Path(opt_path), tuple(disp), exists)
                ),
            ),
            mock.patch.object(
                workflow.phonopy_process,
                "phonopy_forces_submit",
                lambda opt_path, res, dry: self.submit_calls.append(
                    (Path(opt_path), dry)
                ),
            ),
            # the lightweight tqdm stub used here has no tqdm.write, which the
            # real progress() relies on; path resolution doesn't need the bar
            mock.patch.object(workflow, "progress", lambda it, **k: it),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    def test_processes_each_optimised_structure(self):
        _make_opt(self.tmp / "a")
        _make_opt(self.tmp / "b")

        workflow.batch_phonopy_setup(
            self.tmp, 15.0, hpc.JobResources(12, "1-0", 1), dry_run=False
        )

        processed = {opt.parent for opt, _disp, _e in self.setup_calls}
        self.assertEqual(processed, {self.tmp / "a", self.tmp / "b"})
        # each setup is followed by a force submission for the same opt path
        self.assertEqual(
            {opt for opt, _ in self.submit_calls},
            {opt for opt, _d, _e in self.setup_calls},
        )
        # auto-sized supercell and exists flag are forwarded
        self.assertTrue(all(disp == (2, 2, 2) for _o, disp, _e in self.setup_calls))
        self.assertTrue(all(exists for _o, _d, exists in self.setup_calls))

    def test_auto_sizes_from_each_structures_own_poscar(self):
        _make_opt(self.tmp / "a")
        _make_opt(self.tmp / "b")

        workflow.batch_phonopy_setup(
            self.tmp, 12.5, hpc.JobResources(12, "1-0", 1)
        )

        # every structure is sized from its own POSCAR.Opt at the given target
        sized = {poscar.parent.parent for poscar, _t in self.autosize_calls}
        self.assertEqual(sized, {self.tmp / "a", self.tmp / "b"})
        self.assertTrue(all(t == 12.5 for _p, t in self.autosize_calls))
        self.assertTrue(
            all(p.name == "POSCAR.Opt" for p, _t in self.autosize_calls)
        )

    def test_override_wins_over_autosizing(self):
        _make_opt(self.tmp / "a")
        _make_opt(self.tmp / "b")
        # only "a" is overridden; "b" still auto-sizes
        override = {"a": [3, 3, 1]}

        workflow.batch_phonopy_setup(
            self.tmp, 15.0, hpc.JobResources(12, "1-0", 1), override_map=override
        )

        by_struct = {opt.parent.name: disp for opt, disp, _e in self.setup_calls}
        self.assertEqual(by_struct["a"], (3, 3, 1))   # explicit override
        self.assertEqual(by_struct["b"], (2, 2, 2))   # auto-sized stub value
        # the overridden structure is never auto-sized
        self.assertNotIn(
            self.tmp / "a" / "1_structure_optimisation" / "POSCAR.Opt",
            {p for p, _t in self.autosize_calls},
        )

    def test_latest_reoptimisation_is_selected(self):
        # a base optimisation plus a reoptimisation (1A) -> 1A carried forward
        struct = self.tmp / "a"
        _make_opt(struct, "1")
        _make_opt(struct, "1A")

        workflow.batch_phonopy_setup(
            self.tmp, 15.0, hpc.JobResources(12, "1-0", 1)
        )

        self.assertEqual(len(self.setup_calls), 1)
        opt_path = self.setup_calls[0][0]
        self.assertEqual(opt_path.name, "1A_structure_optimisation")

    def test_gas_molecules_are_excluded(self):
        # a crystal structure plus a gas reference molecule; only the crystal
        # should be set up for phonons
        _make_opt(self.tmp / "a")
        _make_opt(self.tmp / "Gas_mols", "1")

        workflow.batch_phonopy_setup(
            self.tmp, 15.0, hpc.JobResources(12, "1-0", 1)
        )

        processed = {opt.parent for opt, _d, _e in self.setup_calls}
        self.assertEqual(processed, {self.tmp / "a"})

    def test_dry_run_flag_is_forwarded(self):
        _make_opt(self.tmp / "a")

        workflow.batch_phonopy_setup(
            self.tmp, 15.0, hpc.JobResources(12, "1-0", 1), dry_run=True
        )

        self.assertEqual([dry for _o, dry in self.submit_calls], [True])


class LoadSupercellOverridesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_parses_rows_and_skips_header_and_junk(self):
        csv_path = self.tmp / "supercells.csv"
        _write(
            csv_path,
            "structure,na,nb,nc\n"
            "MOF-5,1,1,1\n"
            "\n"                       # blank line -> skipped
            "quartz,3,3,2\n"
            "bad,x,2,2\n"              # non-integer -> skipped
            "short,2,2\n",            # too few columns -> skipped
        )

        overrides = workflow.load_supercell_overrides(csv_path)

        self.assertEqual(overrides, {"MOF-5": [1, 1, 1], "quartz": [3, 3, 2]})

    def test_headerless_file_loads(self):
        csv_path = self.tmp / "no_header.csv"
        _write(csv_path, "rutile,2,2,3\n")

        self.assertEqual(
            workflow.load_supercell_overrides(csv_path), {"rutile": [2, 2, 3]}
        )


class BatchForceConstantsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.force_sets_calls = []
        self.force_const_calls = []
        # phonopy_force_sets returns a truthy path when ready, None when not
        self.force_sets_ready = True
        self._patchers = [
            mock.patch.object(
                workflow.phonopy_process,
                "phonopy_force_sets",
                lambda opt_path: (
                    self.force_sets_calls.append(Path(opt_path))
                    or (Path(opt_path) if self.force_sets_ready else None)
                ),
            ),
            mock.patch.object(
                workflow.phonopy_process,
                "phonopy_force_constants",
                lambda opt_path: (
                    self.force_const_calls.append(Path(opt_path)) or Path(opt_path)
                ),
            ),
            mock.patch.object(workflow, "progress", lambda it, **k: it),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    def test_processes_structures_with_a_phonopy_folder(self):
        struct = self.tmp / "a"
        _make_opt(struct)
        (struct / "2_phonopy_calcs").mkdir()

        workflow.batch_force_constants(self.tmp)

        opt_path = Path(workflow.find_opt_final(struct))
        self.assertEqual(self.force_sets_calls, [opt_path])
        self.assertEqual(self.force_const_calls, [opt_path])

    def test_structure_without_phonopy_folder_is_skipped(self):
        # optimised but phonons never set up -> no force sets/constants attempted
        _make_opt(self.tmp / "a")

        workflow.batch_force_constants(self.tmp)

        self.assertEqual(self.force_sets_calls, [])
        self.assertEqual(self.force_const_calls, [])

    def test_incomplete_forces_skip_force_constants(self):
        # force runs not finished -> force_sets returns None -> force_constants
        # is not attempted for that structure
        struct = self.tmp / "a"
        _make_opt(struct)
        (struct / "2_phonopy_calcs").mkdir()
        self.force_sets_ready = False

        workflow.batch_force_constants(self.tmp)

        self.assertEqual(len(self.force_sets_calls), 1)
        self.assertEqual(self.force_const_calls, [])


class SupercellSizingTests(unittest.TestCase):
    """The auto-sizing math: ni = ceil(target / |ai|), never below 1."""

    def test_multipliers_from_lattice_lengths(self):
        # short axis needs a bigger multiplier, long axis a smaller one
        with mock.patch.object(
            vasp_parse, "get_lattice_lengths_from_poscar", lambda p: [4.0, 7.8, 16.2]
        ):
            disp = phonopy_process.supercell_for_target_length("POSCAR", 15.0)
        # ceil(15/4)=4, ceil(15/7.8)=2, ceil(15/16.2)=1
        self.assertEqual(disp, [4, 2, 1])

    def test_never_below_one(self):
        with mock.patch.object(
            vasp_parse, "get_lattice_lengths_from_poscar", lambda p: [20.0, 30.0, 40.0]
        ):
            disp = phonopy_process.supercell_for_target_length("POSCAR", 15.0)
        self.assertEqual(disp, [1, 1, 1])

    def test_unreadable_lattice_returns_none(self):
        def _boom(_p):
            raise OSError("no such file")

        with mock.patch.object(
            vasp_parse, "get_lattice_lengths_from_poscar", _boom
        ):
            self.assertIsNone(
                phonopy_process.supercell_for_target_length("POSCAR", 15.0)
            )

    @unittest.skipUnless(_numpy_available(), "numpy not installed")
    def test_lattice_lengths_from_real_poscar(self):
        # an orthorhombic cell with a scale factor of 2.0 -> lengths doubled
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        poscar = tmp / "POSCAR"
        _write(
            poscar,
            "cell\n"
            "2.0\n"
            "3.0 0.0 0.0\n"
            "0.0 4.0 0.0\n"
            "0.0 0.0 5.0\n"
            "Si\n1\nDirect\n0.0 0.0 0.0\n",
        )
        lengths = vasp_parse.get_lattice_lengths_from_poscar(poscar)
        self.assertEqual([round(x, 6) for x in lengths], [6.0, 8.0, 10.0])


if __name__ == "__main__":
    unittest.main()
