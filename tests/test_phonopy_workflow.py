"""Directory-structure tests for the high-throughput phonopy workflow.

These exercise the path/orchestration logic of the two batch phonopy stages
(``batch_phonopy_setup`` and ``batch_force_constants``) only -- the phonopy /
VASP steps they drive are mocked out, so the tests confirm *which* structures
get processed and *which* optimisation path is carried forward, without running
any phonopy command or submitting anything.

As with test_gas_workflow, heavy third-party libraries the modules import at load
time are replaced with lightweight stand-ins only when they are not installed.
"""

import contextlib
import io
import json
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
from gogophono.phonopy_calcs import CalcPOP  # noqa: E402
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


# a BORN file phonopy can read (as phonopy-vasp-born writes it, for MgO)
BORN_TEXT = (
    "# epsilon and Z* of atoms 1 2\n"
    "   3.10000000    0.00000000    0.00000000    0.00000000    3.10000000    0.00000000    0.00000000    0.00000000    3.10000000\n"
    "   1.96000000    0.00000000    0.00000000    0.00000000    1.96000000    0.00000000    0.00000000    0.00000000    1.96000000\n"
    "  -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000\n"
)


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


class NoOptimisationFolderTests(unittest.TestCase):
    """Without an optimisation, stage folders go INSIDE the working folder."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work = self.tmp / "STO"
        self.work.mkdir()
        (self.work / "POSCAR").write_text("poscar\n", encoding="utf-8")

    def test_the_stand_in_path_sits_inside_the_working_folder(self):
        opt = phonopy_process.working_folder_opt_path(self.work)
        self.assertEqual(phonopy_process._phon_folder(opt), self.work / "2_phonopy_calcs")

    def test_phonopy_setup_builds_the_phonon_folder_inside_it(self):
        # it used to land beside the working folder (tmp/2_phonopy_calcs)
        opt = phonopy_process.working_folder_opt_path(self.work)
        with mock.patch.object(
            phonopy_process, "get_file_path", return_value=self.work / "POSCAR"
        ), mock.patch.object(
            phonopy_process, "validate_file", return_value=True
        ), mock.patch.object(
            phonopy_process.vp, "create_potcar", return_value=True
        ), mock.patch.object(phonopy_process, "_run_displacements", return_value=None):
            phonopy_process.phonopy_setup([2, 2, 2], opt, False)
        self.assertTrue((self.work / "2_phonopy_calcs" / "POSCAR").is_file())
        self.assertFalse((self.tmp / "2_phonopy_calcs").exists())
        # the stand-in optimisation folder itself is never created
        self.assertFalse(opt.exists())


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

    def test_mesh_overrides_share_the_same_format(self):
        # the q-mesh override file uses the same name,i,j,k layout
        csv_path = self.tmp / "meshes.csv"
        _write(csv_path, "structure,qa,qb,qc\ntricky_phase,30,30,15\n")

        self.assertEqual(
            workflow.load_mesh_overrides(csv_path), {"tricky_phase": [30, 30, 15]}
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


class BatchStabilityCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # one structure per outcome: stable, mildly and badly unstable, no
        # forces yet, and one where phonopy fails
        self.results = {
            "stable": {"min_freq": -0.01, "n_imaginary": 0, "n_modes": 9,
                       "mesh": [4, 4, 4], "min_qpoint": [0.0, 0.0, 0.0]},
            "mild": {"min_freq": -0.2, "n_imaginary": 2, "n_modes": 9,
                     "mesh": [4, 4, 4], "min_qpoint": [0.0, 0.0, 0.0]},
            "bad": {"min_freq": -3.0, "n_imaginary": 6, "n_modes": 9,
                    "mesh": [4, 4, 4], "min_qpoint": [0.5, 0.5, 0.0]},
            "broken": None,
        }
        for name in [*self.results, "pending"]:
            _make_opt(self.tmp / name)
            if name != "pending":
                _write(self.tmp / name / "2_phonopy_calcs" / "FORCE_SETS")
        _write(self.tmp / "bad" / "2_phonopy_calcs" / "BORN", BORN_TEXT)

        patcher = mock.patch.object(
            phonopy_process,
            "harmonic_stability",
            lambda opt_path, mesh: self.results[Path(opt_path).parent.name],
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unstable_structures_come_first_softest_first(self):
        rows = workflow.batch_stability_check(self.tmp, (4, 4, 4))
        self.assertEqual(
            [(r["structure"], r["status"]) for r in rows],
            [
                ("bad", "unstable"),
                ("mild", "unstable"),
                ("broken", "failed"),
                ("stable", "stable"),
                ("pending", "not ready"),
            ],
        )
        bad = rows[0]
        self.assertEqual(bad["min_qpoint"], "0.5 0.5 0")
        self.assertEqual(bad["BORN"], "yes")
        self.assertEqual(bad["mesh"], "4x4x4")
        self.assertEqual(bad["assessment"], "soft mode")
        # a dip exactly at Gamma is an optical mode there, not acoustic noise
        self.assertEqual(rows[1]["assessment"], "Gamma optical")

    def test_the_key_explains_the_assessments_in_the_table(self):
        with mock.patch("builtins.print") as printed:
            workflow.batch_stability_check(self.tmp)
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        # the notes are wrapped to the terminal: compare them word for word
        text = " ".join(text.split())
        self.assertIn("automatic Gamma-centred mesh", text)
        self.assertIn(phonopy_process.STABILITY_NOTES["soft mode"], text)
        self.assertNotIn(phonopy_process.STABILITY_NOTES["interpolation?"], text)

    def test_the_table_is_written_to_csv(self):
        workflow.batch_stability_check(self.tmp, (4, 4, 4))
        lines = (self.tmp / workflow.STABILITY_CSV_NAME).read_text().splitlines()
        self.assertTrue(lines[0].startswith("structure,status,min_freq_THz"))
        self.assertTrue(lines[1].startswith("bad,unstable,-3.0,?,"))
        self.assertEqual(len(lines), 6)

    def test_nothing_optimised_returns_none(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertIsNone(workflow.batch_stability_check(empty))


class HarmonicStabilityTests(unittest.TestCase):
    def test_the_softest_modes_qpoint_is_reported(self):
        import numpy as np

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        opt = _make_opt(tmp / "a")
        _write(tmp / "a" / "2_phonopy_calcs" / "phonopy_disp.yaml")
        _write(tmp / "a" / "2_phonopy_calcs" / "FORCE_SETS")

        fake_ph = mock.MagicMock()
        fake_ph.primitive.cell = np.eye(3) * 4.0
        fake_ph.supercell.cell = np.diag([8.0, 4.0, 4.0])  # 2x1x1
        fake_ph.mesh.qpoints = np.array([[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]])
        fake_ph.mesh.frequencies = np.array(
            [[0.0, 0.0, 5.0], [0.5, 1.0, 5.5], [-1.5, 2.0, 6.0]]
        )
        fake_phonopy = types.ModuleType("phonopy")
        fake_phonopy.load = lambda *a, **k: fake_ph
        with mock.patch.dict(sys.modules, {"phonopy": fake_phonopy}):
            result = phonopy_process.harmonic_stability(opt, (4, 1, 1))

        fake_ph.run_mesh.assert_called_once_with([4, 1, 1], is_gamma_center=True)
        self.assertEqual(result["min_qpoint"], [0.5, 0.0, 0.0])
        self.assertEqual(result["n_imaginary"], 1)
        self.assertAlmostEqual(result["min_freq"], -1.5)
        self.assertAlmostEqual(result["gamma_min_freq"], 0.0)
        self.assertFalse(result["auto_mesh"])
        self.assertEqual(result["supercell_multiples"], [2, 1, 1])
        # q = 1/2 is one of the 2x1x1 supercell's exact points; 1/4 is not
        self.assertTrue(result["min_commensurate"])
        self.assertAlmostEqual(result["commensurate_min_freq"], -1.5)
        self.assertEqual(phonopy_process.assess_stability(result)[0], "soft mode")

    def test_no_mesh_picks_one_from_the_cell_and_supercell(self):
        import numpy as np

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        opt = _make_opt(tmp / "a")
        _write(tmp / "a" / "2_phonopy_calcs" / "phonopy_disp.yaml")
        _write(tmp / "a" / "2_phonopy_calcs" / "FORCE_SETS")

        fake_ph = mock.MagicMock()
        fake_ph.primitive.cell = np.eye(3) * 3.905
        fake_ph.supercell.cell = np.eye(3) * 3.905 * 3  # 3x3x3
        fake_ph.mesh.qpoints = np.zeros((1, 3))
        fake_ph.mesh.frequencies = np.zeros((1, 3))
        fake_phonopy = types.ModuleType("phonopy")
        fake_phonopy.load = lambda *a, **k: fake_ph
        with mock.patch.dict(sys.modules, {"phonopy": fake_phonopy}):
            result = phonopy_process.harmonic_stability(opt)

        # 60 A * (1/3.905) ~ 15.4 -> 15, already a multiple of 3
        self.assertEqual(result["mesh"], [15, 15, 15])
        self.assertTrue(result["auto_mesh"])
        self.assertNotIn("refined_from", result)

    def _run_two_pass(self, coarse, fine):
        """harmonic_stability with a fake phonopy whose grid depends on the mesh."""
        import numpy as np

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        opt = _make_opt(tmp / "a")
        _write(tmp / "a" / "2_phonopy_calcs" / "phonopy_disp.yaml")
        _write(tmp / "a" / "2_phonopy_calcs" / "FORCE_SETS")

        fake_ph = mock.MagicMock()
        fake_ph.primitive.cell = np.eye(3) * 4.0
        fake_ph.supercell.cell = np.eye(3) * 8.0  # 2x2x2
        grids = {4: coarse, 8: fine}

        def run_mesh(mesh, is_gamma_center):
            q, f = grids[mesh[0]]
            fake_ph.mesh.qpoints, fake_ph.mesh.frequencies = np.array(q), np.array(f)

        fake_ph.run_mesh.side_effect = run_mesh
        fake_phonopy = types.ModuleType("phonopy")
        fake_phonopy.load = lambda *a, **k: fake_ph
        with mock.patch.dict(sys.modules, {"phonopy": fake_phonopy}):
            result = phonopy_process.harmonic_stability(opt, (4, 4, 4))
        return fake_ph, result

    def test_a_borderline_result_is_resampled_at_double_density(self):
        # coarse: a shallow dip at an interpolated point (1/4 is not exact for
        # 2x2x2). fine: the pocket between grid points is deeper.
        fake_ph, result = self._run_two_pass(
            coarse=([[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0, 0]],
                    [[0.0, 3.0], [-0.4, 3.0], [1.0, 3.0]]),
            fine=([[0, 0, 0], [0.25, 0.25, 0.25], [0.375, 0.375, 0.375], [0.5, 0, 0]],
                  [[0.0, 3.0], [-0.4, 3.0], [-1.1, 3.0], [1.0, 3.0]]),
        )
        self.assertEqual(
            [c.args[0] for c in fake_ph.run_mesh.call_args_list], [[4, 4, 4], [8, 8, 8]]
        )
        self.assertEqual(result["mesh"], [8, 8, 8])
        self.assertAlmostEqual(result["min_freq"], -1.1)
        self.assertEqual(result["refined_from"]["mesh"], [4, 4, 4])
        self.assertEqual(result["refined_from"]["assessment"], "interpolation?")
        label, lines = phonopy_process.assess_stability(result)
        self.assertTrue(any("re-checked on a finer 8x8x8" in line for line in lines))
        self.assertTrue(any("-0.400 THz" in line and "-1.100 THz" in line
                            for line in lines))

    def test_extent_and_hidden_soft_mode_come_from_the_weighted_mesh(self):
        import numpy as np

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        opt = _make_opt(tmp / "a")
        _write(tmp / "a" / "2_phonopy_calcs" / "phonopy_disp.yaml")
        _write(tmp / "a" / "2_phonopy_calcs" / "FORCE_SETS")

        fake_ph = mock.MagicMock()
        fake_ph.primitive.cell = np.eye(3) * 4.0
        fake_ph.supercell.cell = np.eye(3) * 8.0  # 2x2x2
        # Gamma clean; a deeper noise dip at q = 1/8 (interpolated) on two bands;
        # a real but shallower mode at the exact zone-boundary point R
        fake_ph.mesh.qpoints = np.array(
            [[0, 0, 0], [0.125, 0, 0], [0.25, 0, 0], [0.5, 0.5, 0.5]]
        )
        fake_ph.mesh.frequencies = np.array(
            [[0.0, 0.0, 3.0], [-0.25, -0.1, 3.0], [1.0, 1.0, 3.0], [-0.15, 2.0, 3.0]]
        )
        fake_ph.mesh.weights = np.array([1, 6, 6, 1])
        fake_phonopy = types.ModuleType("phonopy")
        fake_phonopy.load = lambda *a, **k: fake_ph
        with mock.patch.dict(sys.modules, {"phonopy": fake_phonopy}):
            result = phonopy_process._sample_stability_mesh(
                fake_ph, [8, 8, 8], np.diag([2.0, 2.0, 2.0]), [2, 2, 2]
            )

        self.assertEqual(result["n_imaginary"], 3)
        self.assertEqual(result["n_bands"], 3)
        self.assertEqual(result["imaginary_bands"], 2)
        self.assertAlmostEqual(result["imaginary_zone_fraction"], 7 / 14)
        self.assertEqual(result["min_qpoint"], [0.125, 0.0, 0.0])
        self.assertAlmostEqual(result["exact_soft_freq"], -0.15)
        self.assertEqual(result["exact_soft_qpoint"], [0.5, 0.5, 0.5])
        self.assertEqual(phonopy_process.assess_stability(result)[0], "weak soft mode")

    def test_a_clear_soft_mode_is_not_resampled(self):
        fake_ph, result = self._run_two_pass(
            coarse=([[0, 0, 0], [0.5, 0.5, 0.5]], [[0.0, 3.0], [-2.8, 3.0]]),
            fine=None,
        )
        fake_ph.run_mesh.assert_called_once()
        self.assertNotIn("refined_from", result)
        self.assertEqual(phonopy_process.assess_stability(result)[0], "soft mode")


class StabilityMeshTests(unittest.TestCase):
    def test_diagonal_supercell_multiples_are_its_multipliers(self):
        import numpy as np

        prim = np.diag([4.0, 5.0, 6.0])
        smat = phonopy_process._supercell_in_primitive(prim, np.diag([8.0, 15.0, 6.0]))
        self.assertEqual(phonopy_process._commensurate_multiples(smat), [2, 3, 1])

    def test_conventional_supercell_of_an_fcc_primitive_cell(self):
        import numpy as np

        # fcc primitive vectors; a 2x2x2 conventional supercell is not diagonal
        # in that basis, and its exact q-points need multiples of 4 per axis
        a = 4.0
        prim = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        smat = phonopy_process._supercell_in_primitive(prim, np.eye(3) * 2 * a)
        self.assertEqual(phonopy_process._commensurate_multiples(smat), [4, 4, 4])

    def test_mesh_is_a_multiple_of_the_supercell_and_at_least_two_of_them(self):
        import numpy as np

        # 4 A cell, 2x2x2: ~15 -> 16. 20 A cell, 1x1x1: ~3 -> 3. 20 A, 4x: -> 8
        self.assertEqual(
            phonopy_process.auto_stability_mesh(np.eye(3) * 4.0, [2, 2, 2]), [16] * 3
        )
        self.assertEqual(
            phonopy_process.auto_stability_mesh(np.diag([20.0, 20.0, 20.0]), [1, 1, 4]),
            [3, 3, 8],
        )


class AssessStabilityTests(unittest.TestCase):
    BASE = {"n_imaginary": 3, "n_modes": 300, "mesh": [16, 16, 16]}

    def _label(self, **kw):
        return phonopy_process.assess_stability({**self.BASE, **kw})[0]

    def test_stable(self):
        self.assertEqual(
            phonopy_process.assess_stability(
                {**self.BASE, "n_imaginary": 0, "min_freq": -0.01,
                 "min_qpoint": [0, 0, 0]}
            ),
            ("stable", []),
        )

    def test_imaginary_at_gamma_itself_is_an_optical_instability(self):
        self.assertEqual(
            self._label(min_freq=-1.2, min_qpoint=[0, 0, 0], gamma_min_freq=-1.2),
            "Gamma optical",
        )

    def test_shallow_dip_beside_gamma_is_probably_noise(self):
        self.assertEqual(
            self._label(min_freq=-0.12, min_qpoint=[0.0625, 0, 0],
                        gamma_min_freq=0.0, min_commensurate=False),
            "noise near Gamma?",
        )

    def test_deep_dip_beside_gamma_is_acoustic(self):
        self.assertEqual(
            self._label(min_freq=-1.0, min_qpoint=[0.0625, 0, 0], gamma_min_freq=0.0),
            "acoustic near Gamma",
        )

    # a shallow noise dip near Gamma that is deeper than a real zone-boundary mode
    NOISE_HIDING_R = {
        "min_freq": -0.25, "min_qpoint": [0.0625, 0, 0], "gamma_min_freq": 0.0,
        "min_commensurate": False, "exact_soft_freq": -0.15,
        "exact_soft_qpoint": [0.5, 0.5, 0.5],
    }

    def test_a_soft_mode_hidden_behind_noise_sets_the_label(self):
        result = {**self.BASE, **self.NOISE_HIDING_R}
        label, lines = phonopy_process.assess_stability(result)
        self.assertEqual(label, "weak soft mode")
        self.assertIn("-0.150 THz at q = (0.5, 0.5, 0.5)", lines[0])
        self.assertTrue(any("'noise near Gamma?'" in line for line in lines))
        # and Follow soft modes targets it, not the noise
        self.assertEqual(
            phonopy_process._soft_mode_q(result, label), [0.5, 0.5, 0.5]
        )

    def test_a_soft_mode_hidden_behind_an_interpolated_minimum(self):
        label, lines = phonopy_process.assess_stability(
            {**self.BASE, "min_freq": -1.5, "min_qpoint": [0.25, 0.25, 0.25],
             "gamma_min_freq": 0.0, "min_commensurate": False,
             "commensurate_min_freq": -1.0, "exact_soft_freq": -1.0,
             "exact_soft_qpoint": [0.5, 0.5, 0.5]}
        )
        self.assertEqual(label, "soft mode")
        self.assertTrue(any("'interpolation?'" in line for line in lines))

    def test_a_second_soft_mode_is_mentioned_beside_a_gamma_instability(self):
        result = {**self.BASE, "min_freq": -1.2, "min_qpoint": [0, 0, 0],
                  "gamma_min_freq": -1.2, "exact_soft_freq": -0.6,
                  "exact_soft_qpoint": [0.5, 0.5, 0.5]}
        label, lines = phonopy_process.assess_stability(result)
        self.assertEqual(label, "Gamma optical")
        self.assertTrue(any(line.startswith("Also:") and "(0.5, 0.5, 0.5)" in line
                            for line in lines))
        self.assertEqual(phonopy_process._soft_mode_q(result, label), [0.0, 0.0, 0.0])

    def test_the_headline_soft_mode_is_not_reported_twice(self):
        result = {**self.BASE, "min_freq": -2.8, "min_qpoint": [0.5, 0.5, 0.5],
                  "gamma_min_freq": 0.0, "min_commensurate": True,
                  "exact_soft_freq": -2.8, "exact_soft_qpoint": [0.5, 0.5, 0.5]}
        self.assertIsNone(phonopy_process.masked_soft_mode(result))
        _, lines = phonopy_process.assess_stability(result)
        self.assertFalse(any(line.startswith("Also:") for line in lines))

    def test_stable_exact_points_and_near_gamma_points_are_not_masked_modes(self):
        noise = {**self.BASE, **self.NOISE_HIDING_R}
        self.assertIsNone(
            phonopy_process.masked_soft_mode({**noise, "exact_soft_freq": 0.2})
        )
        self.assertIsNone(
            phonopy_process.masked_soft_mode(
                {**noise, "exact_soft_qpoint": [0.125, 0, 0]}
            )
        )
        self.assertEqual(
            phonopy_process.assess_stability(
                {**noise, "exact_soft_freq": 0.2}
            )[0],
            "noise near Gamma?",
        )

    def test_extent_is_bands_and_zone_share_not_a_raw_count(self):
        text = phonopy_process.describe_imaginary_extent(
            {"n_imaginary": 30, "n_bands": 15, "imaginary_bands": 2,
             "imaginary_zone_fraction": 0.123}
        )
        self.assertEqual(
            text, "up to 2 of 15 band(s) imaginary, over 12% of the Brillouin zone"
        )
        self.assertIn(
            "<1%",
            phonopy_process.describe_imaginary_extent(
                {"n_bands": 15, "imaginary_bands": 1,
                 "imaginary_zone_fraction": 1 / 4096}
            ),
        )
        # an old record without the counts says what its number counts
        self.assertEqual(
            phonopy_process.describe_imaginary_extent({"n_imaginary": 30}),
            "30 imaginary (q-point, band) values on the mesh",
        )

    def test_zone_boundary_soft_mode_and_the_cell_it_needs(self):
        label, lines = phonopy_process.assess_stability(
            {**self.BASE, "min_freq": -2.8, "min_qpoint": [0.5, 0.5, 0.5],
             "gamma_min_freq": 0.0, "min_commensurate": True}
        )
        self.assertEqual(label, "soft mode")
        self.assertTrue(any("2x2x2 primitive cells" in line for line in lines))

    def test_shallow_soft_mode_is_weak(self):
        self.assertEqual(
            self._label(min_freq=-0.2, min_qpoint=[0.5, 0, 0], gamma_min_freq=0.0,
                        min_commensurate=True),
            "weak soft mode",
        )

    def test_imaginary_only_between_exact_points_is_interpolation(self):
        label, lines = phonopy_process.assess_stability(
            {**self.BASE, "min_freq": -0.8, "min_qpoint": [0.375, 0, 0],
             "gamma_min_freq": 0.0, "min_commensurate": False,
             "commensurate_min_freq": 0.1}
        )
        self.assertEqual(label, "interpolation?")
        self.assertTrue(any("larger supercell" in line for line in lines))

    def test_a_mesh_that_skips_exact_points_is_flagged_not_trusted(self):
        # cubic SrTiO3 on 15x15x15 with a 2x2x2 supercell: R = (1/2,1/2,1/2) is
        # skipped, so the minimum lands beside it and every *sampled* exact point
        # (only Gamma) is stable - which must not read as "artefact"
        label, lines = phonopy_process.assess_stability(
            {**self.BASE, "min_freq": -2.66, "min_qpoint": [0.4667] * 3,
             "gamma_min_freq": 0.0, "min_commensurate": False,
             "commensurate_min_freq": 0.0, "mesh": [15, 15, 15],
             "supercell_multiples": [2, 2, 2], "mesh_has_exact_points": False}
        )
        self.assertEqual(label, "interpolation?")
        self.assertTrue(any("not a multiple of 2x2x2" in line for line in lines))
        self.assertFalse(any("Every exactly computed" in line for line in lines))

    def test_noise_that_stays_shallow_when_refined_says_so(self):
        label, lines = phonopy_process.assess_stability(
            {**self.BASE, "min_freq": -0.15, "min_qpoint": [0.03125, 0, 0],
             "gamma_min_freq": 0.0, "mesh": [32, 32, 32],
             "refined_from": {"mesh": [16, 16, 16], "min_freq": -0.1,
                              "min_qpoint": [0.0625, 0, 0],
                              "assessment": "noise near Gamma?"}}
        )
        self.assertEqual(label, "noise near Gamma?")
        self.assertIn("consistent with numerical noise", lines[-1])

    def test_an_unmoved_minimum_is_reported_as_robust(self):
        _, lines = phonopy_process.assess_stability(
            {**self.BASE, "min_freq": -0.2, "min_qpoint": [0.5, 0, 0],
             "gamma_min_freq": 0.0, "min_commensurate": True, "mesh": [16, 16, 16],
             "refined_from": {"mesh": [8, 8, 8], "min_freq": -0.2,
                              "min_qpoint": [0.5, 0, 0],
                              "assessment": "weak soft mode"}}
        )
        self.assertIn("did not move", lines[-1])

    def test_a_result_without_a_qpoint_still_gets_a_verdict(self):
        self.assertEqual(self._label(min_freq=-2.8), "unstable")

    def test_every_label_has_a_note(self):
        for result in [
            {"min_freq": -1.2, "min_qpoint": [0, 0, 0]},
            {"min_freq": -0.1, "min_qpoint": [0.05, 0, 0]},
            {"min_freq": -1.0, "min_qpoint": [0.05, 0, 0]},
            {"min_freq": -2.0, "min_qpoint": [0.5, 0, 0]},
            {"min_freq": -0.1, "min_qpoint": [0.5, 0, 0]},
            {"min_freq": -2.0, "min_qpoint": [0.4, 0, 0], "min_commensurate": False},
            {"min_freq": -2.0},
        ]:
            label = self._label(**result)
            self.assertIn(label, phonopy_process.STABILITY_NOTES)


class BatchPhonopyAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        # record every post-processing call as (task, opt_path, extra args); the
        # ANALYSIS_TASKS lambdas look the functions up on the module at call
        # time, so patching the module attributes intercepts them
        self.calls = []
        self.fail_tasks = set()  # tasks that should report failure (return None)

        def _stub(task):
            def _record(opt_path, *args):
                self.calls.append((task, Path(opt_path), args))
                return None if task in self.fail_tasks else Path(opt_path)

            return _record

        self._patchers = [
            mock.patch.object(
                workflow.phonopy_process, "phonopy_band_plot", _stub("band")
            ),
            mock.patch.object(
                workflow.phonopy_process, "phonopy_dos_plot", _stub("dos")
            ),
            mock.patch.object(
                workflow.phonopy_process, "phonopy_pdos_plot", _stub("pdos")
            ),
            mock.patch.object(
                workflow.phonopy_process,
                "phonopy_band_dos_plot",
                _stub("band_dos"),
            ),
            mock.patch.object(
                workflow.phonopy_process,
                "phonopy_thermal_properties",
                _stub("thermal"),
            ),
            mock.patch.object(
                workflow.phonopy_process, "phonopy_irreps", _stub("irreps")
            ),
            mock.patch.object(
                workflow.phonopy_process, "phonopy_pop_frequency", _stub("pop")
            ),
            mock.patch.object(workflow, "progress", lambda it, **k: it),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    def _make_phonon_ready(self, name):
        """Optimised structure whose phonopy folder holds FORCE_SETS."""
        struct = self.tmp / name
        _make_opt(struct)
        _write(struct / "2_phonopy_calcs" / "FORCE_SETS")
        return struct

    def test_runs_each_task_for_each_ready_structure(self):
        self._make_phonon_ready("a")
        self._make_phonon_ready("b")

        workflow.batch_phonopy_analysis(self.tmp, ["band", "dos"], (10, 10, 10))

        ran = {(task, opt.parent.name) for task, opt, _a in self.calls}
        self.assertEqual(
            ran,
            {("band", "a"), ("dos", "a"), ("band", "b"), ("dos", "b")},
        )
        # the mesh is forwarded to the mesh-based task
        dos_args = [a for task, _o, a in self.calls if task == "dos"]
        self.assertTrue(all(args == ((10, 10, 10),) for args in dos_args))

    def test_scalar_mesh_density_is_forwarded(self):
        # a single density length (phonopy sizes the mesh per structure) must
        # pass through unchanged rather than being treated as a 3-tuple
        self._make_phonon_ready("a")

        workflow.batch_phonopy_analysis(self.tmp, ["dos"], 100.0)

        (task, _opt, args), = self.calls
        self.assertEqual(task, "dos")
        self.assertEqual(args, (100.0,))

    def test_mesh_override_wins_per_structure(self):
        # only "a" is overridden; "b" keeps the shared density length
        self._make_phonon_ready("a")
        self._make_phonon_ready("b")

        workflow.batch_phonopy_analysis(
            self.tmp, ["dos"], 100.0, mesh_overrides={"a": [30, 30, 15]}
        )

        by_struct = {opt.parent.name: args for _t, opt, args in self.calls}
        self.assertEqual(by_struct["a"], ((30, 30, 15),))  # explicit override
        self.assertEqual(by_struct["b"], (100.0,))         # shared density

    def test_structure_without_force_sets_is_skipped(self):
        # optimised + phonopy folder, but no FORCE_SETS yet
        struct = self.tmp / "a"
        _make_opt(struct)
        (struct / "2_phonopy_calcs").mkdir()

        workflow.batch_phonopy_analysis(self.tmp, ["band"])

        self.assertEqual(self.calls, [])

    def test_projected_flag_reaches_band_dos(self):
        self._make_phonon_ready("a")

        workflow.batch_phonopy_analysis(
            self.tmp, ["band_dos"], (20, 20, 20), projected=True
        )

        (task, _opt, args), = self.calls
        self.assertEqual(task, "band_dos")
        self.assertEqual(args, ((20, 20, 20), True))

    def test_one_failed_task_does_not_block_the_rest(self):
        self._make_phonon_ready("a")
        self.fail_tasks = {"band"}

        workflow.batch_phonopy_analysis(self.tmp, ["band", "dos"])

        # dos still ran for the structure even though band failed
        self.assertEqual([task for task, _o, _a in self.calls], ["band", "dos"])

    def test_unknown_task_is_rejected_up_front(self):
        self._make_phonon_ready("a")

        workflow.batch_phonopy_analysis(self.tmp, ["band", "nonsense"])

        self.assertEqual(self.calls, [])

    def test_pop_only_runs_where_born_exists(self):
        # 'a' has been through the BORN steps, 'b' has not
        struct_a = self._make_phonon_ready("a")
        _write(struct_a / "2_phonopy_calcs" / "BORN", BORN_TEXT)
        self._make_phonon_ready("b")

        workflow.batch_phonopy_analysis(self.tmp, ["band", "pop"])

        ran = {(task, opt.parent.name) for task, opt, _a in self.calls}
        # the missing BORN drops pop for 'b' only - its band plot still runs
        self.assertEqual(ran, {("band", "a"), ("pop", "a"), ("band", "b")})


class MeshArgsTests(unittest.TestCase):
    """--mesh argument building: explicit 3-mesh vs per-structure density length."""

    def test_explicit_mesh(self):
        self.assertEqual(
            phonopy_process._mesh_args((20, 20, 20)),
            ["--mesh", "20", "20", "20"],
        )

    def test_scalar_density_length(self):
        # one number -> phonopy sizes n_i ~ l*|b_i| per structure
        self.assertEqual(phonopy_process._mesh_args(100.0), ["--mesh", "100.0"])
        self.assertEqual(phonopy_process._mesh_args(100), ["--mesh", "100"])


class PhonopyCommandTests(unittest.TestCase):
    """The post-processing command follows the installed phonopy: plain
    'phonopy' on v4 (phonopy-load is a deprecated alias there), phonopy-load
    before it."""

    def setUp(self):
        saved = phonopy_process._NAC_FLAG_SUPPORTED
        self.addCleanup(setattr, phonopy_process, "_NAC_FLAG_SUPPORTED", saved)
        phonopy_process._NAC_FLAG_SUPPORTED = None
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "BORN").write_text(BORN_TEXT)

    def _run(self, which, side_effect=None):
        calls = []

        def run(cmd, **kwargs):
            calls.append(list(cmd))
            if side_effect:
                side_effect(cmd)
            return mock.Mock(stdout="ok")

        with mock.patch.object(
            phonopy_process.shutil, "which", return_value=which
        ), mock.patch.object(phonopy_process.sp, "run", side_effect=run):
            out = phonopy_process._run_phonopy_load(self.tmp, ["--writefc"], "x")
        return out, calls

    def test_v4_uses_plain_phonopy_without_nac_flag(self):
        out, calls = self._run(which="/usr/bin/phonopy-init")
        self.assertEqual(out, "ok")
        self.assertEqual(calls, [["phonopy", "phonopy_disp.yaml", "--writefc"]])

    def test_v3_uses_phonopy_load_with_nac_flag(self):
        _, calls = self._run(which=None)
        self.assertEqual(
            calls, [["phonopy-load", "phonopy_disp.yaml", "--nac", "--writefc"]]
        )

    def test_a_rejected_nac_flag_moves_to_the_v4_command(self):
        def reject(cmd):
            if "--nac" in cmd:
                raise phonopy_process.sp.CalledProcessError(
                    2, cmd, output="", stderr="'--nac' was removed"
                )

        out, calls = self._run(which=None, side_effect=reject)
        self.assertEqual(out, "ok")
        self.assertEqual(calls[-1], ["phonopy", "phonopy_disp.yaml", "--writefc"])

    def test_a_missing_phonopy_load_falls_back_to_phonopy(self):
        def missing(cmd):
            if cmd[0] == "phonopy-load":
                raise FileNotFoundError(cmd[0])

        out, calls = self._run(which=None, side_effect=missing)
        self.assertEqual(out, "ok")
        self.assertEqual([c[0] for c in calls], ["phonopy-load", "phonopy"])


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


def _write_eigenval(path, kpoint_bands, spin_polarised=False):
    """An EIGENVAL file. ``kpoint_bands`` is one list of (energy, occ) per k-point.

    For a spin-polarised run each band line carries both spins' energies and then
    both spins' occupancies; here the two channels are given the same values, so
    the gap is unchanged and only the column layout differs.
    """
    lines = [
        "   2    2    1    2" if spin_polarised else "   2    2    1    1",
        " 0.1E+02  0.1E-09  0.1E-09  0.1E-09  0.5E-15",
        "  1.0E-004",
        "  CAR",
        " test system",
        f"    8    {len(kpoint_bands)}    {len(kpoint_bands[0])}",
    ]
    for bands in kpoint_bands:
        lines.append("")
        lines.append(" 0.0000 0.0000 0.0000  1.0000")
        for index, (energy, occ) in enumerate(bands, start=1):
            if spin_polarised:
                lines.append(f"{index:5d} {energy:12.6f} {energy:12.6f}"
                             f" {occ:9.6f} {occ:9.6f}")
            else:
                lines.append(f"{index:5d} {energy:12.6f} {occ:9.6f}")
    return _write(path, "\n".join(lines) + "\n")


class BandGapTests(unittest.TestCase):
    """Band gap from EIGENVAL occupancies: insulator, metal, and both spin layouts."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_gap_from_occupied_and_empty_bands(self):
        # VBM 1.0 at the second k-point, CBM 3.5 at the first -> an indirect gap
        _write_eigenval(
            self.tmp / "EIGENVAL",
            [
                [(-2.0, 1.0), (0.5, 1.0), (3.5, 0.0), (5.0, 0.0)],
                [(-1.8, 1.0), (1.0, 1.0), (4.0, 0.0), (5.2, 0.0)],
            ],
        )

        gap, vbm, cbm = vasp_parse.get_band_gap(self.tmp / "EIGENVAL")

        self.assertAlmostEqual(vbm, 1.0)
        self.assertAlmostEqual(cbm, 3.5)
        self.assertAlmostEqual(gap, 2.5)

    def test_spin_polarised_columns(self):
        _write_eigenval(
            self.tmp / "EIGENVAL",
            [[(-2.0, 1.0), (0.0, 1.0), (2.0, 0.0)]],
            spin_polarised=True,
        )

        gap, vbm, cbm = vasp_parse.get_band_gap(self.tmp / "EIGENVAL")

        self.assertAlmostEqual(gap, 2.0)
        self.assertAlmostEqual(vbm, 0.0)
        self.assertAlmostEqual(cbm, 2.0)

    def test_partially_occupied_bands_give_a_zero_gap(self):
        # a smeared band straddling the Fermi level: at the first k-point it is
        # still (mostly) filled at 0.10 eV, at the second it has emptied by
        # 0.05 eV, so the highest occupied state sits *above* the lowest empty
        # one. That inversion is what metallic looks like, and the gap clamps to 0
        _write_eigenval(
            self.tmp / "EIGENVAL",
            [
                [(-2.0, 1.0), (0.10, 0.60), (0.30, 0.05)],
                [(-1.9, 1.0), (0.05, 0.45), (0.25, 0.02)],
            ],
        )

        gap, vbm, cbm = vasp_parse.get_band_gap(self.tmp / "EIGENVAL")

        self.assertEqual(gap, 0.0)
        self.assertGreater(vbm, cbm)

    def test_occupancies_normalised_to_two(self):
        # VASP writes occupancies of 2.0 for a filled band in some runs; the
        # threshold is relative to the largest one, so the gap is unaffected
        _write_eigenval(
            self.tmp / "EIGENVAL", [[(-2.0, 2.0), (0.0, 2.0), (2.0, 0.0)]]
        )

        gap, _vbm, _cbm = vasp_parse.get_band_gap(self.tmp / "EIGENVAL")

        self.assertAlmostEqual(gap, 2.0)

    def test_missing_file(self):
        self.assertIsNone(vasp_parse.get_band_gap(self.tmp / "EIGENVAL"))

    def test_found_in_the_last_relaxation_subfolder(self):
        # a relaxation leaves its runs in Opt-XXX folders; the last is converged
        _write_eigenval(
            self.tmp / "Opt-001" / "EIGENVAL", [[(-2.0, 1.0), (5.0, 0.0)]]
        )
        _write_eigenval(
            self.tmp / "Opt-002" / "EIGENVAL", [[(-2.0, 1.0), (1.0, 0.0)]]
        )

        gap, _vbm, _cbm = vasp_parse.get_band_gap_from_dir(self.tmp)

        self.assertAlmostEqual(gap, 3.0)


class BornSubmitTests(unittest.TestCase):
    """The INCAR/KPOINTS the DFPT dielectric + Born-charge run is given.

    Two things set this run apart from every other one in the workflow: VASP's
    linear-response solver rejects band parallelisation, and it runs on the unit
    cell rather than the displaced supercells.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        struct = self.tmp / "a"
        self.opt_dir = _make_opt(struct)
        self.phon = struct / "2_phonopy_calcs"
        self.born_dir = self.phon / "born_calc"

        # the shared phonon INCAR as the templates leave it: the NCORE the
        # force-calc submission set, and the tags the method switch replaces
        _write(
            self.phon / "INCAR",
            "ENCUT=520\nNCORE=4\nNPAR=2\nLREAL=Auto\nLEPSILON=.FALSE.\n"
            "LCALCEPS=.FALSE.\nIBRION=-1\nNSW=0\n",
        )
        _write(self.phon / "POSCAR")
        _write(self.phon / "POTCAR")
        # the phonopy folder's mesh is the optimisation's, divided down for the
        # supercell; the optimisation keeps the undivided unit-cell mesh
        _write(self.phon / "KPOINTS", "supercell mesh (4 4 4 / 2 2 2)\n")
        _write(self.opt_dir / "KPOINTS", "unit-cell mesh (4 4 4)\n")

        # the job-script template and the queue are out of scope here
        templates = self.tmp / "templates" / "python_jobs"
        _write(templates / "run_phon_born.py")
        self._patchers = [
            mock.patch.object(
                phonopy_process, "files", lambda pkg: self.tmp
            ),
            mock.patch.object(
                phonopy_process.hpc,
                "resolve_resources_for_poscar",
                lambda resources, poscar: resources,
            ),
            mock.patch.object(
                phonopy_process.hpc, "write_job_script", lambda *a, **k: "#!/bin/bash\n"
            ),
        ]
        for p in self._patchers:
            p.start()
            self.addCleanup(p.stop)

    def _submit(self, method="lepsilon"):
        phonopy_process.phonopy_born_submit(
            self.opt_dir, hpc.JobResources(12, "1-0", 1), dry_run=True, method=method
        )

    def test_ncore_and_npar_are_stripped(self):
        self._submit()

        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        # VASP turns NCORE into NPAR internally, and its linear-response routines
        # abort unless NPAR equals the node count - so neither tag may be written
        self.assertNotIn("NCORE", incar)
        self.assertNotIn("NPAR", incar)
        # the DFPT settings are still applied
        self.assertEqual(incar["LEPSILON"], ".TRUE.")
        self.assertEqual(incar["LREAL"], ".FALSE.")

    def test_kpoints_come_from_the_optimisation_not_the_supercell(self):
        self._submit()

        # the run is on the unit cell, so the supercell-divided mesh would
        # under-sample it
        self.assertEqual(
            (self.born_dir / "KPOINTS").read_text(),
            (self.opt_dir / "KPOINTS").read_text(),
        )

    def test_finite_field_method_switches_the_tags(self):
        self._submit(method="lcalceps")

        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        # VASP refuses both routes at once, so the unused one is forced off
        self.assertEqual(incar["LCALCEPS"], ".TRUE.")
        self.assertEqual(incar["LEPSILON"], ".FALSE.")

    def test_dfpt_moves_the_ions_too(self):
        # IBRION=8 adds the ionic dielectric contribution AMSET's
        # static_dielectric needs; an IBRION=-1 run only gives epsilon_inf
        self._submit()
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(str(incar["IBRION"]), "8")
        self.assertEqual(str(incar["NSW"]), "1")
        # ISIF=3: DFPT has no strain perturbation, so this strains nothing - it
        # only adds the internal-strain tensor for the ionic piezo term
        self.assertEqual(str(incar["ISIF"]), "3")
        self.assertNotIn("POTIM", incar)

    def test_finite_field_uses_finite_differences_for_the_ions(self):
        self._submit(method="lcalceps")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(str(incar["IBRION"]), "6")
        self.assertEqual(str(incar["NFREE"]), "2")
        self.assertEqual(float(incar["POTIM"]), 0.015)
        # ISIF>=3 under finite differences would add strained cells (an
        # elastic run), so the cell stays fixed here
        self.assertEqual(str(incar["ISIF"]), "2")

    def test_vdw_corrections_rule_out_dfpt_for_the_ions(self):
        # VASP does not support IBRION 7/8 with IVDW (the molecular template)
        _write(
            self.phon / "INCAR",
            "ENCUT=520\nIVDW=11\nLEPSILON=.FALSE.\nLCALCEPS=.FALSE.\n"
            "IBRION=-1\nNSW=0\nISIF=2\n",
        )
        self._submit()
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["LEPSILON"], ".TRUE.")
        self.assertEqual(str(incar["IBRION"]), "6")

    def test_hybrids_rule_out_dfpt_for_the_ions(self):
        self.assertEqual(
            phonopy_process.born_ibrion("lepsilon", {"LHFCALC": ".TRUE."})[0], 6
        )
        self.assertEqual(
            phonopy_process.born_ibrion("lepsilon", {"LHFCALC": ".FALSE."})[0], 8
        )

    def test_unknown_method_is_refused(self):
        self._submit(method="nonsense")

        self.assertFalse(self.born_dir.exists())

    def test_template_without_method_tags_gets_them_added(self):
        # a user's template copy predating LCALCEPS (or one that dropped
        # LEPSILON) must still yield a dielectric run, not a plain static calc
        _write(self.phon / "INCAR", "ENCUT=520\nIBRION=-1\nNSW=0\n")

        self._submit(method="lcalceps")

        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["LCALCEPS"], ".TRUE.")
        self.assertEqual(incar["LEPSILON"], ".FALSE.")
        self.assertEqual(incar["LREAL"], ".FALSE.")
        # and the run is prepared for the queue as normal
        self.assertTrue((self.born_dir / "phonopy_born_VASP.sub").exists())

    def _with_gap(self, gap):
        patcher = mock.patch.object(
            phonopy_process.vp,
            "get_band_gap_from_dir",
            lambda path: None if gap is None else (gap, 0.0, gap),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_auto_picks_dfpt_for_a_semilocal_functional(self):
        self._submit(method="auto")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["LEPSILON"], ".TRUE.")
        self.assertEqual(incar["LCALCEPS"], ".FALSE.")

    def test_auto_picks_finite_field_for_a_hybrid(self):
        # VASP's DFPT does not support hybrid functionals
        _write(
            self.phon / "INCAR",
            "ENCUT=520\nLHFCALC=.TRUE.\nLEPSILON=.FALSE.\nLCALCEPS=.FALSE.\n"
            "IBRION=-1\nNSW=0\n",
        )
        self._submit(method="auto")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["LCALCEPS"], ".TRUE.")
        self.assertEqual(incar["LEPSILON"], ".FALSE.")

    def test_auto_picks_finite_field_for_a_metagga(self):
        # VASP's DFPT is limited to LDA/GGA
        _write(
            self.phon / "INCAR",
            "ENCUT=520\nMETAGGA=R2SCAN\nLEPSILON=.FALSE.\nLCALCEPS=.FALSE.\n"
            "IBRION=-1\nNSW=0\n",
        )
        self._submit(method="auto")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["LCALCEPS"], ".TRUE.")
        self.assertEqual(str(incar["IBRION"]), "6")

    def test_metagga_none_is_still_gga(self):
        self.assertEqual(
            phonopy_process.born_auto_method({"METAGGA": "NONE"})[0], "lepsilon"
        )

    def test_auto_does_not_switch_method_for_a_small_gap(self):
        # finite field is more fragile (Zener breakdown) at small gaps, not less
        self._with_gap(0.3)
        self._submit(method="auto")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["LEPSILON"], ".TRUE.")

    def test_small_gap_densifies_the_kmesh_keeping_the_scheme(self):
        _write(self.opt_dir / "KPOINTS", "Auto\n0\nGamma\n8 8 5\n0 0 0\n")
        self._with_gap(0.3)
        self._submit()
        lines = (self.born_dir / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[2], "Gamma")
        self.assertEqual(lines[3].split(), ["12", "12", "9"])
        # re-submitting starts again from the optimisation mesh, not compounding
        self._submit()
        lines = (self.born_dir / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[3].split(), ["12", "12", "9"])

    def test_wide_gap_keeps_the_optimisation_kmesh(self):
        _write(self.opt_dir / "KPOINTS", "Auto\n0\nGamma\n8 8 5\n0 0 0\n")
        self._with_gap(4.9)
        self._submit()
        lines = (self.born_dir / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[3].split(), ["8", "8", "5"])

    def _real_poscar(self, a=5.4):
        _write(
            self.phon / "POSCAR",
            f"Si\n1.0\n{a} 0 0\n0 {a} 0\n0 0 {a}\nSi\n1\nDirect\n0 0 0\n",
        )

    def test_finite_field_gamma_centres_the_mesh(self):
        # PEAD needs Gamma in the mesh; an even Monkhorst-Pack mesh misses it
        _write(self.opt_dir / "KPOINTS", "Auto\n0\nMonkhorst-Pack\n8 8 8\n0 0 0\n")
        self._real_poscar()
        self._with_gap(4.0)
        self._submit(method="lcalceps")
        lines = (self.born_dir / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[2], "Gamma")
        self.assertEqual(lines[3].split(), ["8", "8", "8"])

    def test_dfpt_gamma_centres_a_monkhorst_pack_mesh(self):
        # an even MP mesh breaks fcc/hex symmetry (VASP's "not commensurate"
        # warning, seen for MgO); the subdivisions are kept
        _write(self.opt_dir / "KPOINTS", "Auto\n0\nMonkhorst-Pack\n8 8 8\n0 0 0\n")
        self._with_gap(4.0)
        self._submit(method="lepsilon")
        lines = (self.born_dir / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[2], "Gamma")
        self.assertEqual(lines[3].split(), ["8", "8", "8"])

    def test_finite_field_is_sized_below_the_zener_limit(self):
        # E < E_gap / (10 |a| N) = 1.0 / (10 * 5.4 * 8) = 0.00231 eV/A, below
        # VASP's 0.01 default, so a smaller field is written
        _write(self.opt_dir / "KPOINTS", "Auto\n0\nGamma\n8 8 8\n0 0 0\n")
        self._real_poscar()
        self._with_gap(1.0)
        self._submit(method="lcalceps")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertEqual(incar["EFIELD_PEAD"], [0.0023, 0.0023, 0.0023])

    def test_wide_gap_keeps_vasps_default_field(self):
        # 20 / (10 * 5.4 * 2) = 0.185 eV/A - the default 0.01 is already safe
        _write(self.opt_dir / "KPOINTS", "Auto\n0\nGamma\n2 2 2\n0 0 0\n")
        self._real_poscar()
        self._with_gap(20.0)
        self._submit(method="lcalceps")
        incar = vasp_parse.parse_incar(self.born_dir / "INCAR")
        self.assertNotIn("EFIELD_PEAD", incar)

    def test_finite_field_sets_ediff_but_dfpt_keeps_the_template_value(self):
        # PEAD converges to EDIFF/100: the template's 1E-08 would ask for 1E-10
        _write(
            self.phon / "INCAR",
            "ENCUT=520\nEDIFF=1E-08\nLEPSILON=.FALSE.\nLCALCEPS=.FALSE.\n"
            "IBRION=-1\nNSW=0\n",
        )
        self._submit(method="lcalceps")
        self.assertAlmostEqual(
            float(vasp_parse.parse_incar(self.born_dir / "INCAR")["EDIFF"]), 1e-6
        )
        self._submit(method="lepsilon")
        self.assertAlmostEqual(
            float(vasp_parse.parse_incar(self.born_dir / "INCAR")["EDIFF"]), 1e-8
        )

    def test_safe_efield_uses_the_worst_axis(self):
        # the longest |a_i| * N_i sets the limit
        limit = phonopy_process.safe_efield_pead(1.0, [4.0, 4.0, 10.0], [8, 8, 4])
        self.assertAlmostEqual(limit, 1.0 / (10 * 40.0))

    def test_densify_kmesh_keeps_parity_and_vacuum_axes(self):
        self.assertEqual(phonopy_process.densify_kmesh([8, 8, 8]), [12, 12, 12])
        # odd stays odd (Gamma-containing), even stays even, 1 stays 1
        self.assertEqual(phonopy_process.densify_kmesh([3, 6, 1]), [5, 10, 1])

    def test_kpoints_fall_back_to_the_phonopy_folder(self):
        # no optimisation to inherit from (the manual-POSCAR path)
        (self.opt_dir / "KPOINTS").unlink()

        self._submit()

        self.assertEqual(
            (self.born_dir / "KPOINTS").read_text(),
            (self.phon / "KPOINTS").read_text(),
        )


class BornGenerateTests(unittest.TestCase):
    """phonopy-vasp-born only takes a NUMERIC primitive matrix ('--pa=auto'
    crashes it), so the one phonopy recorded for the displacements is passed."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        struct = self.tmp / "a"
        self.opt_dir = _make_opt(struct)
        self.phon = struct / "2_phonopy_calcs"
        _write(self.phon / "born_calc" / "vasprun.xml")
        _write(self.phon / "born_calc" / "OUTCAR")

    def _generate(self):
        with mock.patch.object(
            phonopy_process.vp, "check_complete", return_value=0
        ), mock.patch.object(
            phonopy_process.sp, "run", return_value=mock.Mock(stdout=BORN_TEXT)
        ) as run:
            phonopy_process.phonopy_born_generate(self.opt_dir)
        return run.call_args[0][0]

    @unittest.skipIf(isinstance(sys.modules.get("yaml"), mock.MagicMock), "no PyYAML")
    def test_the_recorded_primitive_matrix_is_passed(self):
        _write(
            self.phon / "phonopy_disp.yaml",
            "primitive_matrix:\n- [ 0.0, 0.5, 0.5 ]\n- [ 0.5, 0.0, 0.5 ]\n"
            "- [ 0.5, 0.5, 0.0 ]\n",
        )
        args = self._generate()
        self.assertIn("--pa=0 0.5 0.5 0.5 0 0.5 0.5 0.5 0", args)
        self.assertNotIn("--pa=auto", args)

    def test_no_recorded_matrix_leaves_phonopys_default(self):
        args = self._generate()
        self.assertFalse(any(a.startswith("--pa") for a in args))

    def _generate_from(self, stdout):
        out = io.StringIO()
        with mock.patch.object(
            phonopy_process.vp, "check_complete", return_value=0
        ), mock.patch.object(
            phonopy_process.sp, "run",
            return_value=mock.Mock(stdout=stdout, stderr=""),
        ), contextlib.redirect_stdout(out):
            result = phonopy_process.phonopy_born_generate(self.opt_dir)
        return result, out.getvalue()

    def test_phonopys_notes_on_stdout_stay_out_of_the_born_file(self):
        # phonopy prints this when VASP wrote vaspout.h5 beside vasprun.xml;
        # saved into BORN it pushed the dielectric tensor to line 3
        hint = 'Hint: "vaspout.h5" found alongside "vasprun.xml"; you can read from it instead.\n'
        result, _ = self._generate_from(hint + BORN_TEXT)
        self.assertEqual(result, self.phon / "BORN")
        self.assertEqual((self.phon / "BORN").read_text(), BORN_TEXT)
        self.assertTrue(phonopy_process.born_ok(self.phon / "BORN"))

    def test_output_with_no_born_block_leaves_the_old_born_alone(self):
        _write(self.phon / "BORN", BORN_TEXT)
        result, printed = self._generate_from("# Symmetry broken\n")
        self.assertIsNone(result)
        self.assertIn("break the crystal's symmetry", printed)
        self.assertEqual((self.phon / "BORN").read_text(), BORN_TEXT)


class BornFileCheckTests(unittest.TestCase):
    """A BORN file counts only once phonopy could read it."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.born = self.tmp / "BORN"

    def test_readable_missing_and_broken(self):
        self.assertEqual(phonopy_process.born_problem(self.born), "not found")
        self.assertFalse(phonopy_process.born_unreadable(self.born))
        self.born.write_text(BORN_TEXT)
        self.assertIsNone(phonopy_process.born_problem(self.born))
        self.born.write_text('Hint: "vaspout.h5" found\n' + BORN_TEXT)
        self.assertIn("line 2", phonopy_process.born_problem(self.born))
        self.assertTrue(phonopy_process.born_unreadable(self.born))
        self.assertFalse(phonopy_process.born_ok(self.born))

    def test_phonopy_is_not_run_on_a_broken_born(self):
        self.born.write_text("rubbish\n")
        out = io.StringIO()
        with mock.patch.object(phonopy_process.sp, "run") as run, \
                contextlib.redirect_stdout(out):
            result = phonopy_process._run_phonopy_load(
                self.tmp, ["--mesh", "1", "1", "1"], "write mesh.yaml"
            )
        self.assertIsNone(result)
        run.assert_not_called()
        self.assertIn("BORN file", out.getvalue())
        self.assertIn("unreadable", out.getvalue())

    def test_the_progress_report_does_not_call_a_broken_born_done(self):
        from gogophono.workflow import status_report

        struct = self.tmp / "MgO"
        _make_opt(struct)
        phon = struct / "2_phonopy_calcs"
        _write(phon / "phonopy_disp.yaml")
        _write(phon / "BORN", '"Hint" line\n' + BORN_TEXT)
        status = status_report.phonopy_status(struct)
        self.assertFalse(status["born_file"])
        self.assertTrue(status["born_file_bad"])
        self.assertIn("UNREADABLE", status["born_file_text"])
        self.assertTrue(status["failed"])


@unittest.skipUnless(_numpy_available(), "numpy not installed")
class PopFrequencyTests(unittest.TestCase):
    """The POP frequency: mode filtering, both weightings, and the phonopy call.

    phonopy-spectroscopy reads the modes and Born charges, and is not a hard
    dependency, so it is stood in for here with a two-atom toy system whose modes
    all carry the same dipole. That makes the expected averages exact: with equal
    IR intensities the IR weighting is a plain mean of the optical frequencies,
    and the AMSET weighting (w ~ |V| / sqrt(f)) reduces to weights of 1/sqrt(f).
    """

    # one imaginary mode, two acoustic, three optical - only the optical count
    FREQS = [-0.4, 0.0, 0.0, 5.0, 10.0, 20.0]
    OPTICAL = [5.0, 10.0, 20.0]

    def setUp(self):
        import numpy as np

        # every mode: the two atoms move oppositely along z, so each has the same
        # (non-zero) dipole once contracted with the Born charges below
        evecs = np.zeros((len(self.FREQS), 2, 3))
        evecs[:, 0] = [0.0, 0.0, 1.0 / np.sqrt(2.0)]
        evecs[:, 1] = [0.0, 0.0, -1.0 / np.sqrt(2.0)]
        masses = [1.0, 4.0]
        born = np.array([np.eye(3) * 2.0, np.eye(3) * -2.0])

        spectroscopy = types.ModuleType("spectroscopy")
        interfaces = types.ModuleType("spectroscopy.interfaces")
        phonopy_interface = types.ModuleType(
            "spectroscopy.interfaces.phonopy_interface"
        )
        ir_module = types.ModuleType("spectroscopy.ir")
        utilities = types.ModuleType("spectroscopy.utilities")

        phonopy_interface.read_mesh_yaml = lambda path: (
            (self.FREQS, evecs),
            "structure",
            masses,
        )
        phonopy_interface.read_born = lambda structure, path: born
        utilities.eigenvectors_to_eigendisplacements = lambda evs, ms: np.array(
            [[v / np.sqrt(m) for v, m in zip(ev, ms)] for ev in evs]
        )
        # IR intensity = |sum_k Z*_k . x_k|^2, as in phonopy-spectroscopy
        ir_module.calculate_ir_intensity = lambda edisp, becs: float(
            np.sum(
                np.abs(np.sum([np.dot(z, x) for z, x in zip(becs, edisp)], axis=0))
                ** 2
            )
        )

        fakes = {
            "spectroscopy": spectroscopy,
            "spectroscopy.interfaces": interfaces,
            "spectroscopy.interfaces.phonopy_interface": phonopy_interface,
            "spectroscopy.ir": ir_module,
            "spectroscopy.utilities": utilities,
        }
        patcher = mock.patch.dict(sys.modules, fakes)
        patcher.start()
        self.addCleanup(patcher.stop)
        # keep a real clone set up on this machine from replacing the fakes
        from gogophono.tools import spectroscopy_lib

        activate = mock.patch.object(spectroscopy_lib, "activate", return_value=True)
        activate.start()
        self.addCleanup(activate.stop)

        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _make_phonon_ready(self, born=True):
        """A structure with FORCE_SETS (and optionally BORN); returns its opt path."""
        struct = self.tmp / "a"
        opt_dir = _make_opt(struct)
        phon = struct / "2_phonopy_calcs"
        _write(phon / "phonopy_disp.yaml")
        _write(phon / "FORCE_SETS")
        if born:
            _write(phon / "BORN", BORN_TEXT)
        return opt_dir, phon

    def test_weightings_skip_acoustic_and_imaginary_modes(self):
        import numpy as np

        results = CalcPOP.calculate_pop_frequencies("mesh.yaml", "BORN")

        freqs = np.array(self.OPTICAL)
        amset_weights = 1.0 / np.sqrt(freqs)
        self.assertAlmostEqual(
            results["amset"], np.sum(freqs * amset_weights) / np.sum(amset_weights)
        )
        # equal IR intensities -> the IR-weighted average is the plain mean
        self.assertAlmostEqual(results["ir"], np.mean(freqs))
        # every mode has the same dipole, so the quadrature's small error is a
        # common factor and the Lebedev value equals the exact one
        if CalcPOP.lebedev_quadrature() is not None:
            self.assertAlmostEqual(results["amset_lebedev"], results["amset"])

    def test_lebedev_matches_the_exact_spherical_average(self):
        import numpy as np

        quad = CalcPOP.lebedev_quadrature()
        if quad is None:
            self.skipTest("pymatgen's quad_data.json not found")
        points, weights = quad
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=6)
        # <|q . V|> over a sphere of radius r is r|V|/2; the grid gets within
        # a fraction of a percent of it in any direction
        for dipole in ([0.0, 0.0, 3.0], [1.0, -2.0, 0.5], [0.3, 0.3, 0.3]):
            dipole = np.array(dipole)
            exact = CalcPOP.QUAD_RADIUS * np.linalg.norm(dipole) / 2.0
            ratio = CalcPOP._lebedev_average(dipole, quad) / exact
            self.assertLess(abs(ratio - 1.0), 2.5e-3)

    def test_lebedev_value_is_none_without_pymatgen_data(self):
        with mock.patch.object(CalcPOP, "lebedev_quadrature", return_value=None):
            results = CalcPOP.calculate_pop_frequencies("mesh.yaml", "BORN")
        self.assertIsNone(results["amset_lebedev"])
        self.assertIsNotNone(results["amset"])

    def test_missing_born_is_reported_without_running_phonopy(self):
        opt_dir, _phon = self._make_phonon_ready(born=False)

        with mock.patch.object(phonopy_process, "_run_phonopy_load") as run:
            self.assertIsNone(phonopy_process.phonopy_pop_frequency(opt_dir))

        run.assert_not_called()

    def test_gamma_only_mesh_and_summary_file(self):
        opt_dir, phon = self._make_phonon_ready()

        def _fake_load(folder, args, action):
            # phonopy would write mesh.yaml; the stub above supplies its contents
            _write(phon / "mesh.yaml")
            return "ok"

        with mock.patch.object(
            phonopy_process, "_run_phonopy_load", side_effect=_fake_load
        ) as run:
            pop_path = phonopy_process.phonopy_pop_frequency(opt_dir)

        # only Gamma is needed, and the eigenvectors must be written out
        self.assertEqual(run.call_args[0][1], ["--mesh", "1", "1", "1", "--eigvecs"])
        # the summary is an analysis product, so it lands in the structure's
        # analysis folder rather than in the calculation folder, grouped under
        # the stage that produced it
        self.assertEqual(
            pop_path, phon.parent / "analysis" / "phonons" / "pop_frequency.yaml"
        )
        # mesh.yaml is an intermediate phonopy rewrites on every mesh run, so it
        # stays in the calculation folder rather than being copied into analysis
        self.assertTrue((phon / "mesh.yaml").exists())
        self.assertFalse(
            (phon.parent / "analysis" / "phonons" / "mesh.yaml").exists()
        )

        text = pop_path.read_text()
        # AMSET's weighting is the headline value, under the key its settings use
        self.assertIn("pop_frequency: 10.0000", text)
        self.assertIn("pop_frequency_ir_weighted: 11.6667", text)
        # AMSET's own quadrature alongside, for comparison only
        self.assertIn("pop_frequency_amset_lebedev:", text)
        # the AMSET settings still pick up the exact value, not the comparison
        from gogophono.tensors import electrical

        self.assertAlmostEqual(electrical._read_pop_frequency(opt_dir), 10.0)


def _phonopy_available():
    try:
        import phonopy  # noqa: F401
        import spglib  # noqa: F401

        return _numpy_available()
    except Exception:
        return False


@unittest.skipUnless(_phonopy_available(), "phonopy/spglib not installed")
class SoftModeDistortionTests(unittest.TestCase):
    """soft_mode_distortion on a two-atom cubic cell (CsCl-like, a = 4 A)."""

    def _fake_ph(self, freqs, eigvecs):
        import numpy as np
        from phonopy.structure.atoms import PhonopyAtoms

        unit = PhonopyAtoms(
            symbols=["Cs", "Cl"], cell=np.eye(3) * 4.0,
            scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
        )
        ph = mock.MagicMock()
        ph.unitcell = unit
        ph.primitive = unit
        ph.qpoints.frequencies = np.array([freqs])
        ph.qpoints.eigenvectors = np.array([eigvecs])
        return ph

    def test_a_degenerate_polar_mode_is_followed_along_one_axis(self):
        import numpy as np

        # three degenerate Gamma optical modes (Cs and Cl moving apart along x,
        # y, z), handed back by the "eigensolver" as an arbitrary rotated mix -
        # taken as is, that mix is a triclinic-looking polarisation
        ex, ey, ez = (np.zeros(6) for _ in range(3))
        for e, axis in ((ex, 0), (ey, 1), (ez, 2)):
            e[axis], e[3 + axis] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        rotation, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
        optical = np.column_stack([ex, ey, ez]) @ rotation
        eigvecs = np.zeros((6, 6), dtype=complex)
        eigvecs[:, :3] = optical
        eigvecs[:, 3:] = np.eye(6)[:, :3]  # filler for the "acoustic" bands
        freqs = [-1.5, -1.5, -1.5, 0.0, 0.0, 0.0]
        ph = self._fake_ph(freqs, eigvecs)

        atoms, info = phonopy_process.soft_mode_distortion(ph, [0, 0, 0], amplitude=0.1)

        self.assertEqual(info["degeneracy"], 3)
        self.assertEqual(info["repeat"], [1, 1, 1])
        self.assertEqual(info["space_group"], "P4mm")
        moves = np.asarray(atoms.positions) - np.array([[0, 0, 0], [2, 2, 2]])
        self.assertAlmostEqual(np.linalg.norm(moves, axis=1).max(), 0.1)

    def test_a_zone_boundary_mode_doubles_the_cell(self):
        import numpy as np

        # Cs moving along y, alternating sign between neighbouring cells along x
        eigvecs = np.zeros((6, 6), dtype=complex)
        eigvecs[1, 0] = 1.0
        eigvecs[:, 1:] = np.eye(6)[:, 1:]
        freqs = [-2.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        ph = self._fake_ph(freqs, eigvecs)

        atoms, info = phonopy_process.soft_mode_distortion(ph, [0.5, 0, 0])

        self.assertEqual(info["repeat"], [2, 1, 1])
        self.assertEqual(info["degeneracy"], 1)
        symbols = list(atoms.symbols)
        cs = np.asarray(atoms.positions)[[i for i, s in enumerate(symbols) if s == "Cs"]]
        dy = sorted(cs[:, 1] - np.rint(cs[:, 1] / 4.0) * 4.0)
        self.assertAlmostEqual(dy[0], -phonopy_process.SOFT_MODE_AMPLITUDE)
        self.assertAlmostEqual(dy[1], phonopy_process.SOFT_MODE_AMPLITUDE)


class FollowSoftModeTests(unittest.TestCase):
    SOFT = {"min_freq": -2.8, "n_imaginary": 30, "n_modes": 900, "mesh": [16] * 3,
            "min_qpoint": [0.5, 0.5, 0.5], "gamma_min_freq": 0.0,
            "min_commensurate": True}
    NOISE = {"min_freq": -0.1, "n_imaginary": 3, "n_modes": 900, "mesh": [16] * 3,
             "min_qpoint": [0.0625, 0, 0], "gamma_min_freq": 0.0,
             "min_commensurate": False}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.opt = _make_opt(self.tmp / "STO")
        _write(self.tmp / "STO" / "2_phonopy_calcs" / "FORCE_SETS")

    def _distortion(self):
        atoms = mock.MagicMock()
        atoms.symbols = ["Sr"] * 8
        info = {"frequency": -2.8, "degeneracy": 3, "repeat": [2, 2, 2],
                "space_group": "I4/mcm"}
        return atoms, info

    def _follow(self, stability):
        written = []
        fake_vasp = types.ModuleType("phonopy.interface.vasp")
        fake_vasp.write_vasp = lambda path, atoms: (
            written.append(path), Path(path).write_text("POSCAR")
        )
        with mock.patch.dict(sys.modules, {
            "phonopy": types.ModuleType("phonopy"),
            "phonopy.interface": types.ModuleType("phonopy.interface"),
            "phonopy.interface.vasp": fake_vasp,
        }), mock.patch.object(phonopy_process, "_load_harmonic"), \
                mock.patch.object(phonopy_process, "soft_mode_distortion",
                                  return_value=self._distortion()) as distort:
            result = phonopy_process.follow_soft_mode(self.opt, stability=stability)
        return result, written, distort

    def test_a_soft_mode_becomes_a_new_structure_folder_beside_the_original(self):
        import json

        poscar, written, distort = self._follow(self.SOFT)

        self.assertEqual(poscar, self.tmp / "STO_soft_q0.5_0.5_0.5" / "POSCAR")
        self.assertTrue(poscar.exists())
        self.assertEqual(distort.call_args.args[1], [0.5, 0.5, 0.5])
        record = json.loads(
            (poscar.parent / phonopy_process.SOFT_MODE_RECORD).read_text()
        )
        self.assertEqual(record["space_group"], "I4/mcm")
        self.assertEqual(record["cell_repeat"], [2, 2, 2])
        # one POSCAR in its own folder: the next convergence pass picks it up
        self.assertIn(poscar, workflow.starting_poscars(self.tmp))

    def test_an_existing_folder_is_never_overwritten(self):
        target = _write(self.tmp / "STO_soft_q0.5_0.5_0.5" / "POSCAR", "mine")
        poscar, written, distort = self._follow(self.SOFT)
        self.assertEqual(poscar, target)
        self.assertEqual(target.read_text(), "mine")
        distort.assert_not_called()

    def test_noise_is_not_followed(self):
        poscar, written, distort = self._follow(self.NOISE)
        self.assertIsNone(poscar)
        distort.assert_not_called()
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["STO"])

    def test_a_gamma_optical_mode_is_followed_at_gamma(self):
        gamma = {**self.SOFT, "min_qpoint": [0.0, 0.0, 0.0], "min_freq": -2.3,
                 "gamma_min_freq": -2.3}
        poscar, _, distort = self._follow(gamma)
        self.assertEqual(poscar.parent.name, "STO_soft_Gamma")
        self.assertEqual(distort.call_args.args[1], [0.0, 0.0, 0.0])


class BatchFollowSoftModesTests(unittest.TestCase):
    def test_only_real_soft_modes_are_followed(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        results = {
            "STO": FollowSoftModeTests.SOFT,
            "noisy": FollowSoftModeTests.NOISE,
            "Si": {"min_freq": 0.0, "n_imaginary": 0, "n_modes": 9,
                   "mesh": [21] * 3, "min_qpoint": [0, 0, 0]},
        }
        for name in [*results, "pending"]:
            _make_opt(tmp / name)
            if name != "pending":
                _write(tmp / name / "2_phonopy_calcs" / "FORCE_SETS")

        followed = []

        def follow(opt_path, stability, amplitude, supersede, inherit_convergence):
            self.assertTrue(inherit_convergence)  # the default
            followed.append((Path(opt_path).parent.name, supersede))
            return _write(tmp / "STO_soft_q0.5_0.5_0.5" / "POSCAR")

        with mock.patch.object(
            phonopy_process, "harmonic_stability",
            lambda opt_path: results[Path(opt_path).parent.name],
        ), mock.patch.object(phonopy_process, "follow_soft_mode", follow):
            rows = workflow.batch_follow_soft_modes(tmp)

        self.assertEqual(followed, [("STO", True)])
        by_name = {r["structure"]: r for r in rows}
        self.assertEqual(set(by_name), {"STO", "noisy"})
        self.assertTrue(by_name["STO"]["outcome"].startswith("->"))
        self.assertIn("not followed", by_name["noisy"]["outcome"])

    def test_a_superseded_structure_is_not_followed_again(self):
        from gogophono.tools import supersede

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        _make_opt(tmp / "STO")
        _write(tmp / "STO" / "2_phonopy_calcs" / "FORCE_SETS")
        supersede.mark_superseded(tmp / "STO", tmp / "STO_soft_Gamma", "test")

        with mock.patch.object(phonopy_process, "harmonic_stability") as check:
            self.assertIsNone(workflow.batch_follow_soft_modes(tmp))
        check.assert_not_called()


def _cubic_poscar(a, n_cells=1):
    """A cubic perovskite POSCAR, ``n_cells`` repeats per axis (positions are
    placeholders - only the lattice and the species line matter here)."""
    count = n_cells ** 3
    lines = [
        "STO", "1.0",
        f"{a * n_cells} 0 0", f"0 {a * n_cells} 0", f"0 0 {a * n_cells}",
        "Sr Ti O", f"{count} {count} {3 * count}", "Direct",
    ]
    lines += ["0 0 0"] * (5 * count)
    return "\n".join(lines) + "\n"


class InheritConvergenceTests(unittest.TestCase):
    """A soft-mode distortion reuses its parent's ENCUT and k-point spacing."""

    def setUp(self):
        from gogophono.convergence import inherit
        from gogophono.tools import vasp_parse as vp

        self.inherit, self.vp = inherit, vp
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # the parent ran its optimisation at ENCUT 520, 8x8x8
        opt = self.tmp / "STO" / "1_structure_optimisation"
        _write(opt / "POSCAR.Opt", _cubic_poscar(3.905))
        _write(opt / "INCAR", "ENCUT = 520\nISIF = 3\n")
        _write(opt / "POTCAR", "Sr Ti O potcar")
        vp.write_k_points(opt / "KPOINTS", [8, 8, 8], "KPOINTS")
        # its R-point distortion: 2x2x2, relaxed a touch smaller than 2a
        self.new = self.tmp / "STO_soft_q0.5_0.5_0.5"
        _write(self.new / "POSCAR", _cubic_poscar(3.9, n_cells=2))
        # write_incar needs the user's templates/config; keep the test hermetic
        patcher = mock.patch.object(
            vp, "write_incar",
            lambda path, cutoff, name, stage, *a, **k: path.with_name(name).write_text(
                f"ENCUT={cutoff}\n"
            ),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_kmesh_keeps_the_spacing_not_the_mesh(self):
        scale = self.inherit.scale_kmesh
        self.assertEqual(scale([8, 8, 8], [1 / 3.905] * 3, [1 / 7.81] * 3), [4, 4, 4])
        # relaxed a fraction of a percent smaller: no extra k-point
        self.assertEqual(scale([8, 8, 8], [1 / 3.905] * 3, [1 / 7.80] * 3), [4, 4, 4])
        # doubled along c only
        self.assertEqual(
            scale([8, 8, 8], [1 / 3.905] * 3, [1 / 3.905, 1 / 3.905, 1 / 7.81]),
            [8, 8, 4],
        )
        # the parent's finest axis sets the spacing for every new axis
        self.assertEqual(scale([8, 8, 5], [0.25, 0.25, 0.125], [0.25] * 3), [10, 10, 10])

    def test_writes_a_convergence_folder_ready_for_optimisation(self):
        from gogophono.io_menu.file_validation import validate_conv_dir
        from gogophono.workflow import status_report

        with mock.patch("builtins.print"):
            record = self.inherit.inherit_convergence(self.tmp / "STO", self.new)
        conv = self.new / "0_convergence_test"
        self.assertEqual(record["kpoints"], [4, 4, 4])
        self.assertEqual(record["parent_kpoints"], [8, 8, 8])
        self.assertEqual(self.vp.parse_k_points(conv / "KPOINTS_CONV"), [4, 4, 4])
        self.assertEqual((conv / "POTCAR").read_text(), "Sr Ti O potcar")
        self.assertTrue(validate_conv_dir(conv))
        # batch optimisation finds it; batch convergence leaves it alone
        self.assertIn(
            conv / self.inherit.INHERITED_MARKER,
            workflow.find_files(self.tmp, "converge_ready"),
        )
        self.assertNotIn(self.new / "POSCAR", workflow.starting_poscars(self.tmp))
        # the progress report counts it as done, but says it was inherited
        text, done, total = status_report.convergence_status(conv)
        self.assertTrue(text.startswith("INHERITED from STO"))
        self.assertIn("8x8x8 -> 4x4x4", text)
        self.assertEqual((done, total), (0, 0))
        self.assertEqual(
            status_report.processing_status(conv), "DONE - k-points 4x4x4, ENCUT 520 eV"
        )

    def test_batch_optimisation_uses_the_inherited_values(self):
        with mock.patch("builtins.print"):
            self.inherit.inherit_convergence(self.tmp / "STO", self.new)
        with mock.patch.object(workflow.opt_process, "opt_setup") as setup, \
                mock.patch("builtins.print"):
            workflow.batch_optimise_calc(self.tmp, False, None, None)
        setup.assert_called_once()
        conv_dir, values = setup.call_args.args[:2]
        self.assertEqual(Path(conv_dir), self.new / "0_convergence_test")
        self.assertEqual(values, [4, 4, 4, 520])

    def test_an_existing_convergence_folder_is_left_alone(self):
        _write(self.new / "0_convergence_test" / "INCAR", "user's own")
        with mock.patch("builtins.print"):
            self.assertIsNone(
                self.inherit.inherit_convergence(self.tmp / "STO", self.new)
            )
        self.assertFalse(
            (self.new / "0_convergence_test" / "KPOINTS_CONV").exists()
        )

    def test_nothing_to_inherit_leaves_the_usual_convergence_test(self):
        orphan = self.tmp / "orphan"
        orphan.mkdir()
        with mock.patch("builtins.print"):
            self.assertIsNone(self.inherit.inherit_convergence(orphan, self.new))
        self.assertFalse((self.new / "0_convergence_test").exists())
        self.assertIn(self.new / "POSCAR", workflow.starting_poscars(self.tmp))

    def test_different_species_need_a_new_potcar_and_a_failure_cleans_up(self):
        _write(
            self.new / "POSCAR",
            _cubic_poscar(3.9, n_cells=2).replace("Sr Ti O", "Ba Ti O"),
        )
        with mock.patch.object(self.vp, "create_potcar", return_value=False) as make, \
                mock.patch("builtins.print"):
            self.assertIsNone(
                self.inherit.inherit_convergence(self.tmp / "STO", self.new)
            )
        make.assert_called_once()
        self.assertFalse((self.new / "0_convergence_test").exists())

    def test_follow_soft_mode_inherits_unless_told_not_to(self):
        stub = mock.patch.object(
            phonopy_process, "_write_soft_mode_structure",
            return_value=self.new / "POSCAR",
        )
        opt = self.tmp / "STO" / "1_structure_optimisation"
        with stub, mock.patch("builtins.print"):
            phonopy_process.follow_soft_mode(opt, stability={}, inherit_convergence=False)
        self.assertFalse((self.new / "0_convergence_test").exists())
        with stub, mock.patch("builtins.print"):
            phonopy_process.follow_soft_mode(opt, stability={})
        self.assertTrue(
            (self.new / "0_convergence_test" / self.inherit.INHERITED_MARKER).is_file()
        )


STO_POSCAR = """STO
1.0
3.905 0 0
0 3.905 0
0 0 3.905
Sr Ti O
1 1 3
Direct
0 0 0
0.5 0.5 0.5
0.5 0.5 0
0.5 0 0.5
0 0.5 0.5
"""


class OptimisationResubmitTests(unittest.TestCase):
    """Re-running batch optimisation (e.g. after adding a soft-mode structure)
    sets up only the new structures; reoptimisation can still be repeated."""

    def setUp(self):
        from gogophono.optimisation import opt_process
        from gogophono.tools import vasp_parse as vp

        self.opt_process, self.vp = opt_process, vp
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _converged(self, name):
        conv = self.tmp / name / "0_convergence_test"
        _write(conv / "full_convergence_data.csv", "x\n1\n")
        _write(conv / "INCAR_CONV", "ENCUT=500\n")
        self.vp.write_k_points(conv / "KPOINTS_CONV", [6, 6, 6], "KPOINTS_CONV")
        return self.tmp / name / "1_structure_optimisation"

    def test_optimisation_state(self):
        state = self.opt_process.optimisation_state
        opt = self.tmp / "a" / "1_structure_optimisation"
        self.assertEqual(state(opt), "none")
        _write(opt / "optimise_python_VASP.sub")
        self.assertEqual(state(opt), "unknown")  # older run, no record
        self.opt_process._record_opt_submission(opt, False)
        self.assertEqual(state(opt), "prepared")
        self.opt_process._record_opt_submission(opt, True)
        self.assertEqual(state(opt), "submitted")
        (opt / self.opt_process.OPT_SUBMIT_RECORD).unlink()
        (opt / "Opt-001").mkdir()
        self.assertEqual(state(opt), "submitted")  # running or stopped
        _write(opt / "POSCAR.Opt", STO_POSCAR)
        self.assertEqual(state(opt), "complete")

    def test_only_new_or_never_submitted_structures_are_set_up(self):
        _write(self._converged("done") / "POSCAR.Opt", STO_POSCAR)
        (self._converged("running") / "Opt-001").mkdir(parents=True)
        queued = self._converged("queued")
        queued.mkdir()
        self.opt_process._record_opt_submission(queued, True)
        refused = self._converged("refused")
        refused.mkdir()
        self.opt_process._record_opt_submission(refused, False)
        self._converged("new")

        with mock.patch.object(self.opt_process, "opt_setup") as setup, \
                mock.patch("builtins.print") as printed:
            workflow.batch_optimise_calc(self.tmp, False, None, None)
        set_up = sorted(Path(c.args[0]).parent.name for c in setup.call_args_list)
        self.assertEqual(set_up, ["new", "refused"])
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("Already optimised (left alone): done", text)
        self.assertIn("left alone): queued, running", text)

    def test_reoptimisation_can_be_repeated(self):
        opt = self.tmp / "STO" / "1_structure_optimisation"
        _write(opt / "POSCAR.Opt", STO_POSCAR)
        _write(opt / "INCAR", "ENCUT = 500\nIVDW = 11\n")
        _write(opt / "KPOINTS", "k")
        _write(opt / "POTCAR", "p")
        hpc = self.opt_process.hpc
        with mock.patch.object(hpc, "submit_job", return_value=True) as submit, \
                mock.patch.object(hpc, "write_job_script", return_value="#!"), \
                mock.patch.object(
                    hpc, "resolve_resources_for_poscar", side_effect=lambda r, p: r
                ), mock.patch("builtins.print"):
            resources = hpc.JobResources(4, "1-0", 1)
            workflow.batch_reopt_calc(self.tmp, ["IVDW"], [12], resources)
            stage_a = self.tmp / "STO" / "1A_structure_optimisation"
            self.assertEqual(self.opt_process.optimisation_state(stage_a), "submitted")
            # 1A still running: refused, and no half-built 1B left to block later
            workflow.batch_reopt_calc(self.tmp, ["IVDW"], [13], resources)
            self.assertFalse((self.tmp / "STO" / "1B_structure_optimisation").exists())
            # 1A finishes; reoptimising again builds on it
            _write(stage_a / "POSCAR.Opt", STO_POSCAR)
            workflow.batch_reopt_calc(self.tmp, ["IVDW"], [13], resources)
        self.assertEqual(submit.call_count, 2)
        for label, ivdw in (("1A", 12), ("1B", 13)):
            folder = self.tmp / "STO" / f"{label}_structure_optimisation"
            self.assertEqual(self.vp.parse_incar(folder / "INCAR")["IVDW"], ivdw)
        # and a batch optimisation re-run touches none of it
        _write(self.tmp / "STO" / "0_convergence_test" / "full_convergence_data.csv", "x")
        _write(self.tmp / "STO" / "0_convergence_test" / "INCAR_CONV", "ENCUT=500\n")
        _write(self.tmp / "STO" / "0_convergence_test" / "KPOINTS_CONV", "a\n0\nG\n6 6 6\n")
        with mock.patch.object(self.opt_process, "opt_setup") as setup, \
                mock.patch("builtins.print"):
            workflow.batch_optimise_calc(self.tmp, False, None, None)
        setup.assert_not_called()


class BatchRerunTests(unittest.TestCase):
    """Re-running a batch stage (e.g. after adding a soft-mode structure) only
    sets up the structures that still need it."""

    def setUp(self):
        from gogophono.tools import submission

        self.submission = submission
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _struct(self, name):
        _write(self.tmp / name / "1_structure_optimisation" / "POSCAR.Opt", STO_POSCAR)
        phon = self.tmp / name / "2_phonopy_calcs"
        phon.mkdir(parents=True, exist_ok=True)
        return phon

    def test_job_state(self):
        state = self.submission.job_state
        folder = self.tmp / "f"
        self.assertEqual(state(folder, "*.sub"), "none")
        script = _write(folder / "job.sub")
        self.assertEqual(state(folder, "*.sub"), "unknown")  # pre-record run
        self.submission.record_submission(script, False, dry_run=True)
        self.assertEqual(state(folder, "*.sub"), "prepared")
        self.submission.record_submission(script, True)
        self.assertEqual(state(folder, "*.sub"), "submitted")
        self.assertEqual(state(self.tmp / "g", "*.sub", has_output=True), "submitted")
        self.assertEqual(state(folder, "*.sub", done=True), "complete")

    def test_submit_or_dry_records_the_outcome(self):
        script = _write(self.tmp / "job.sub")
        with mock.patch("builtins.print"):
            phonopy_process._submit_or_dry(script, dry_run=True)
        self.assertEqual(self.submission.job_state(self.tmp, "*.sub"), "prepared")
        with mock.patch.object(phonopy_process.hpc, "submit_job", return_value=False):
            phonopy_process._submit_or_dry(script, dry_run=False)
        self.assertEqual(self.submission.job_state(self.tmp, "*.sub"), "prepared")
        with mock.patch.object(phonopy_process.hpc, "submit_job", return_value=True):
            phonopy_process._submit_or_dry(script, dry_run=False)
        self.assertEqual(self.submission.job_state(self.tmp, "*.sub"), "submitted")

    def test_phonopy_setup_runs_only_new_or_never_queued_structures(self):
        done = self._struct("done")
        _write(done / "FORCE_SETS")
        _write(done / "POSCAR", STO_POSCAR)  # same geometry as POSCAR.Opt
        (self._struct("running") / "disp-001").mkdir()
        queued = _write(self._struct("queued") / "phonopy_forces_VASP.sub")
        self.submission.record_submission(queued, True)
        dry = _write(self._struct("dry") / "phonopy_forces_VASP.sub")
        self.submission.record_submission(dry, False, dry_run=True)
        self._struct("new")
        old = self._struct("reoptimised")
        _write(old / "FORCE_SETS")
        _write(old / "POSCAR", STO_POSCAR.replace("3.905", "3.800"))

        calls = []
        with mock.patch.object(
            phonopy_process, "supercell_for_target_length", return_value=[2, 2, 2]
        ), mock.patch.object(
            phonopy_process, "phonopy_setup",
            lambda disp, opt, exists, *a, **k: calls.append(Path(opt).parent.name),
        ), mock.patch.object(phonopy_process, "phonopy_forces_submit"), \
                mock.patch.object(workflow, "progress", lambda it, **k: it), \
                mock.patch("builtins.print") as printed:
            workflow.batch_phonopy_setup(self.tmp, 15.0, None)
        self.assertEqual(sorted(calls), ["dry", "new"])
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("Phonons already computed (left alone): done, reoptimised", text)
        self.assertIn("left alone): queued, running", text)
        # finished phonons of an older geometry are flagged, not redone
        self.assertIn("reoptimised  (latest: 1_structure_optimisation)", text)
        self.assertNotIn("done  (latest", text)

    def test_force_constants_are_rebuilt_only_from_newer_forces(self):
        import os

        current = self._struct("current")
        for name in ("phonopy_disp.yaml", "disp-001/vasprun.xml"):
            _write(current / name)
        for name in ("FORCE_SETS", "force_constants.hdf5"):
            _write(current / name)
        stale = self._struct("stale")
        for name in ("phonopy_disp.yaml", "FORCE_SETS", "force_constants.hdf5"):
            _write(stale / name)
        late = _write(stale / "disp-002" / "vasprun.xml")  # a rerun finished since
        os.utime(late, (late.stat().st_mtime + 60,) * 2)

        with mock.patch.object(phonopy_process, "phonopy_force_sets") as fs, \
                mock.patch.object(phonopy_process, "phonopy_force_constants"), \
                mock.patch("builtins.print"):
            workflow.batch_force_constants(self.tmp)
        self.assertEqual(
            [Path(c.args[0]).parent.name for c in fs.call_args_list], ["stale"]
        )

    def test_born_submission_and_generation_skip_finished_ones(self):
        import os

        built = self._struct("built")
        _write(built / "born_calc" / "vasprun.xml")
        born = _write(built / "BORN", BORN_TEXT)
        os.utime(born, (born.stat().st_mtime + 60,) * 2)
        _write(self._struct("running") / "born_calc" / "OUTCAR")
        self._struct("new")

        with mock.patch.object(phonopy_process, "report_band_gap"), \
                mock.patch.object(phonopy_process, "phonopy_born_submit") as submit, \
                mock.patch("builtins.print"):
            workflow.batch_born_submit(self.tmp, None)
        self.assertEqual(
            [Path(c.args[0]).parent.name for c in submit.call_args_list], ["new"]
        )

        with mock.patch.object(phonopy_process, "phonopy_born_generate") as gen, \
                mock.patch.object(
                    phonopy_process, "born_status", return_value=("present", 2.0)
                ), mock.patch("builtins.print"):
            workflow.batch_born_generate(self.tmp)
        gen.assert_not_called()  # 'built' is current; 'running' has no vasprun

    def test_qha_stages_skip_structures_already_submitted(self):
        for name in ("old", "new"):
            self._struct(name)
        vol = self.tmp / "old" / "qha_calcs" / "vol_01_m4"
        self.submission.record_submission(_write(vol / "qha_vol_VASP.sub"), True)
        self.submission.record_submission(
            _write(vol / "phonon" / "qha_forces_VASP.sub"), True
        )
        with mock.patch.object(phonopy_process, "phonopy_qha_setup") as setup, \
                mock.patch.object(phonopy_process, "phonopy_qha_phonons") as phon, \
                mock.patch.object(
                    phonopy_process, "supercell_for_target_length",
                    return_value=[2, 2, 2],
                ), mock.patch("builtins.print"):
            workflow.batch_qha_setup(self.tmp, [-4, 0, 4], False, None)
            workflow.batch_qha_phonons(self.tmp, 15.0, None)
        for call_list in (setup.call_args_list, phon.call_args_list):
            self.assertEqual([Path(c.args[0]).parent.name for c in call_list], ["new"])


class SupersededStructureTests(unittest.TestCase):
    """A followed structure is replaced by its distortion in the batch stages."""

    def setUp(self):
        from gogophono.tools import supersede

        self.supersede = supersede
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for name in ("STO", "STO_soft_Gamma", "MgO"):
            _make_opt(self.tmp / name)

    def test_batch_stages_skip_a_superseded_structure_and_say_so(self):
        self.supersede.mark_superseded(
            self.tmp / "STO", self.tmp / "STO_soft_Gamma", "soft mode followed"
        )
        with mock.patch("builtins.print") as printed:
            dirs = workflow._optimised_structure_dirs(self.tmp)
        self.assertEqual([d.name for d in dirs], ["MgO", "STO_soft_Gamma"])
        self.assertIn("STO -> STO_soft_Gamma", printed.call_args.args[0])
        # cleanup / summary style callers can still see it
        self.assertEqual(
            len(workflow._optimised_structure_dirs(self.tmp, include_superseded=True)),
            3,
        )

    def test_every_later_batch_stage_skips_it(self):
        # the batch stages after optimisation all find structures through
        # _optimised_structure_dirs; spot-check two of them end to end
        self.supersede.mark_superseded(
            self.tmp / "STO", self.tmp / "STO_soft_Gamma", "soft mode followed"
        )
        for name in ("STO", "STO_soft_Gamma"):
            _write(self.tmp / name / "2_phonopy_calcs" / "FORCE_SETS")
        seen = []
        with mock.patch.object(
            phonopy_process, "harmonic_stability",
            lambda opt_path, mesh=None: seen.append(Path(opt_path).parent.name),
        ):
            workflow.batch_stability_check(self.tmp)
        self.assertEqual(seen, ["STO_soft_Gamma"])

        with mock.patch.object(phonopy_process, "phonopy_force_sets") as fs, \
                mock.patch.object(phonopy_process, "phonopy_force_constants"):
            fs.return_value = None
            workflow.batch_force_constants(self.tmp)
        self.assertNotIn(
            "STO", [Path(c.args[0]).parent.name for c in fs.call_args_list]
        )

    def test_list_shows_the_chain_and_restore_brings_it_back(self):
        self.supersede.mark_superseded(
            self.tmp / "STO", self.tmp / "STO_soft_Gamma", "soft mode followed"
        )
        _make_opt(self.tmp / "STO_soft_Gamma_soft_q0.5_0_0")
        self.supersede.mark_superseded(
            self.tmp / "STO_soft_Gamma", self.tmp / "STO_soft_Gamma_soft_q0.5_0_0",
            "soft mode followed",
        )
        with mock.patch("builtins.print") as printed:
            marked = workflow.batch_superseded(self.tmp)
        self.assertEqual(len(marked), 2)
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("STO -> STO_soft_Gamma -> STO_soft_Gamma_soft_q0.5_0_0", text)

        with mock.patch("builtins.print"):
            left = workflow.batch_superseded(self.tmp, restore=["STO"])
        self.assertEqual([d.name for d in left], ["STO_soft_Gamma"])
        self.assertIsNone(self.supersede.superseded_by(self.tmp / "STO"))
        self.assertIn(
            "STO", [d.name for d in workflow._optimised_structure_dirs(self.tmp)]
        )

    def _origin(self, child, parent):
        _write(
            child / phonopy_process.SOFT_MODE_RECORD,
            json.dumps({"parent_structure": str(parent)}),
        )

    def test_a_restored_structure_can_be_excluded_again(self):
        self._origin(self.tmp / "STO_soft_Gamma", self.tmp / "STO")
        self.supersede.mark_superseded(
            self.tmp / "STO", self.tmp / "STO_soft_Gamma", "soft mode followed"
        )
        with mock.patch("builtins.print"):
            workflow.batch_superseded(self.tmp, restore=["STO"])
        self.assertEqual(
            workflow.soft_mode_replacements(self.tmp),
            [(self.tmp / "STO", self.tmp / "STO_soft_Gamma")],
        )
        # listed as excludable
        with mock.patch("builtins.print") as printed:
            workflow.batch_superseded(self.tmp)
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("can be excluded again", text)
        self.assertIn("STO   (distortion: STO_soft_Gamma)", text)

        with mock.patch("builtins.print"):
            marked = workflow.batch_superseded(self.tmp, exclude=["STO"])
        self.assertEqual([d.name for d in marked], ["STO"])
        self.assertEqual(
            self.supersede.superseded_by(self.tmp / "STO")["superseded_by"],
            "STO_soft_Gamma",
        )
        self.assertEqual(workflow.soft_mode_replacements(self.tmp), [])
        self.assertNotIn(
            "STO",
            [d.name for d in workflow._optimised_structure_dirs(self.tmp)],
        )

    def test_replacements_found_from_a_single_structure_folder(self):
        # recorded with a path relative to some other working directory
        self._origin(self.tmp / "STO_soft_Gamma", "elsewhere/STO")
        self.assertEqual(
            workflow.soft_mode_replacements(self.tmp / "STO"),
            [(self.tmp / "STO", self.tmp / "STO_soft_Gamma")],
        )
        # but a neighbour's distortion is not this structure's
        self.assertEqual(workflow.soft_mode_replacements(self.tmp / "MgO"), [])

    def test_follow_soft_mode_can_mark_the_original(self):
        stub = mock.patch.object(
            phonopy_process, "_write_soft_mode_structure",
            return_value=self.tmp / "STO_soft_Gamma" / "POSCAR",
        )
        with stub:
            phonopy_process.follow_soft_mode(
                self.tmp / "STO" / "1_structure_optimisation", stability={},
            )
        self.assertIsNone(self.supersede.superseded_by(self.tmp / "STO"))
        with stub:
            phonopy_process.follow_soft_mode(
                self.tmp / "STO" / "1_structure_optimisation", stability={},
                supersede=True,
            )
        record = self.supersede.superseded_by(self.tmp / "STO")
        self.assertEqual(record["superseded_by"], "STO_soft_Gamma")

    def test_a_batch_where_everything_is_superseded_explains_why(self):
        # run on the original's own folder, as for a single structure: its
        # replacement sits beside it, outside, and is not optimised yet
        root = self.tmp / "single"
        _make_opt(root / "STO")
        _write(root / "STO_soft_Gamma" / "POSCAR")
        self.supersede.mark_superseded(
            root / "STO", root / "STO_soft_Gamma", "soft mode followed"
        )
        with mock.patch("builtins.print") as printed:
            dirs = workflow._optimised_structure_dirs(root / "STO")
        self.assertEqual(dirs, [])
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("every optimised structure here has been superseded", text)
        self.assertIn("STO -> STO_soft_Gamma (outside", text)
        self.assertIn("not optimised yet", text)
        self.assertIn(f"Point the batch steps at {root.resolve()}", text)

    def test_no_note_while_something_is_left_to_run(self):
        self.supersede.mark_superseded(
            self.tmp / "STO", self.tmp / "STO_soft_Gamma", "soft mode followed"
        )
        with mock.patch("builtins.print") as printed:
            workflow._optimised_structure_dirs(self.tmp)
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertNotIn("every optimised structure here", text)

    def test_the_progress_report_flags_unstable_and_superseded(self):
        import json
        import os
        from gogophono.workflow import status_report

        def record(name, **result):
            phon = self.tmp / name / "2_phonopy_calcs"
            (self.tmp / name / "0_convergence_test").mkdir(exist_ok=True)
            _write(phon / "FORCE_SETS")
            phonopy_process._write_stability_record(
                phon, {"n_modes": 9, "mesh": [16] * 3, **result}
            )

        record("STO", n_imaginary=30, min_freq=-2.33, min_qpoint=[0, 0, 0],
               gamma_min_freq=-2.33)
        record("MgO", n_imaginary=0, min_freq=0.0, min_qpoint=[0, 0, 0])
        record("STO_soft_Gamma", n_imaginary=3, min_freq=-0.8,
               min_qpoint=[0.5, 0.5, 0.5], gamma_min_freq=0.0, min_commensurate=True)
        self.supersede.mark_superseded(
            self.tmp / "STO", self.tmp / "STO_soft_Gamma", "soft mode followed"
        )
        # STO_soft_Gamma's forces were recomputed after its check
        forces = self.tmp / "STO_soft_Gamma" / "2_phonopy_calcs" / "FORCE_SETS"
        stamp = json.loads(
            (forces.parent / phonopy_process.PHONON_STABILITY_RECORD).read_text()
        )["force_sets_mtime"]
        os.utime(forces, (stamp + 60, stamp + 60))

        with mock.patch("builtins.print") as printed:
            status_report.report_progress(self.tmp)
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)

        self.assertIn("STO  [!] UNSTABLE -> superseded by STO_soft_Gamma", text)
        self.assertIn(
            "UNSTABLE - Gamma optical: 30 imaginary (q-point, band) values on the "
            "mesh, min -2.330 THz",
            text,
        )
        self.assertIn("MgO\n", text)  # stable: no flag on its header line
        self.assertIn("done     3 Phonons          FORCE_SETS done; stability: stable", text)
        self.assertIn("STO_soft_Gamma  [?] stability check out of date", text)
        self.assertIn("OUT OF DATE", text)
        self.assertIn("Next: nothing - superseded (the batch options skip it)", text)
        # the superseded structure is not counted in the summary or its to-do list
        self.assertIn("Summary over 2 structure(s) (1 superseded left out):", text)
        self.assertIn("submit BORN / dielectric runs              MgO, STO_soft_Gamma", text)
        self.assertIn("Stability: 1/3 unstable", text)
        self.assertNotIn("not yet replaced", text)

    def test_a_structure_never_checked_says_so(self):
        from gogophono.workflow import status_report

        _write(self.tmp / "MgO" / "2_phonopy_calcs" / "FORCE_SETS")
        status = status_report.stability_status(self.tmp / "MgO")
        self.assertIn("not checked", status["text"])
        self.assertFalse(status["unstable"])

    def test_every_stability_check_leaves_a_record(self):
        phon = self.tmp / "MgO" / "2_phonopy_calcs"
        _write(phon / "FORCE_SETS")
        result = {"n_imaginary": 0, "min_freq": 0.0, "n_modes": 9,
                  "mesh": [4] * 3, "min_qpoint": [0, 0, 0]}
        with mock.patch.object(
            phonopy_process, "_compute_harmonic_stability", return_value=result
        ):
            phonopy_process.harmonic_stability(self.tmp / "MgO" / "1_structure_optimisation")
        record = phonopy_process.read_stability_record(phon)
        self.assertEqual(record["assessment"], "stable")
        self.assertFalse(record["stale"])

    def test_an_unreadable_marker_still_excludes(self):
        _write(self.tmp / "STO" / self.supersede.SUPERSEDED_MARKER, "{not json")
        self.assertEqual(self.supersede.superseded_by(self.tmp / "STO")["superseded_by"], "?")


if __name__ == "__main__":
    unittest.main()
