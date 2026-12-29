"""Tests for the anharmonic (phono3py) stage's inheritance from the phonopy stage.

The point of this stage is that it does NOT recompute the harmonic data: it takes
the structure, VASP inputs and second-order force constants out of
2_phonopy_calcs. These tests exercise exactly that hand-over -- which supercell is
declared to phono3py, which mesh the fc3 supercell gets, and when an inherited
fc2 is refused -- with every phono3py / VASP call mocked out, so nothing is run
or submitted.

As with the other test modules, heavy third-party libraries the modules import at
load time are replaced with lightweight stand-ins only when they are not installed.
"""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


# a BORN file phonopy can read (as phonopy-vasp-born writes it, for MgO)
BORN_TEXT = (
    "# epsilon and Z* of atoms 1 2\n"
    "   3.10000000    0.00000000    0.00000000    0.00000000    3.10000000    0.00000000    0.00000000    0.00000000    3.10000000\n"
    "   1.96000000    0.00000000    0.00000000    0.00000000    1.96000000    0.00000000    0.00000000    0.00000000    1.96000000\n"
    "  -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000\n"
)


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

from gogophono.phono3py_calcs import phono3py_process as p3  # noqa: E402

# The supercell readers parse real yaml. PyYAML is a declared dependency but is
# not always installed in a bare checkout, where the stub above stands in for it -
# so the tests that actually read a disp yaml are skipped rather than asserting on
# whatever a MagicMock hands back.
HAVE_YAML = not isinstance(sys.modules.get("yaml"), mock.MagicMock)


def _write_disp_yaml(path, matrix, phonon_matrix=None):
    """Write the minimal phonopy/phono3py disp yaml the dim readers look at."""
    lines = ["supercell_matrix:"]
    lines += [f"- [ {r[0]}, {r[1]}, {r[2]} ]" for r in matrix]
    if phonon_matrix is not None:
        lines.append("phonon_supercell_matrix:")
        lines += [f"- [ {r[0]}, {r[1]}, {r[2]} ]" for r in phonon_matrix]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _diag(n):
    return [[n[0], 0, 0], [0, n[1], 0], [0, 0, n[2]]]


class DiagonalDimTests(unittest.TestCase):
    """_diagonal_dim only accepts supercells that have a --dim shorthand."""

    def test_diagonal_matrix_gives_multipliers(self):
        self.assertEqual(p3._diagonal_dim(_diag([2, 2, 3])), [2, 2, 3])

    def test_off_diagonal_matrix_is_rejected(self):
        # a non-diagonal phonopy supercell has no "na nb nc" equivalent, so it
        # must be reported rather than silently flattened into one
        self.assertIsNone(p3._diagonal_dim([[2, 1, 0], [0, 2, 0], [0, 0, 2]]))

    def test_malformed_matrix_is_rejected(self):
        self.assertIsNone(p3._diagonal_dim(None))
        self.assertIsNone(p3._diagonal_dim([[1, 0, 0], [0, 1, 0]]))
        self.assertIsNone(p3._diagonal_dim(_diag([2, 0, 2])))


class StageLayoutTests(unittest.TestCase):
    """The two stage folders sit alongside the optimisation, not inside it."""

    def test_phon3_folder_is_a_sibling_of_the_optimisation(self):
        opt = Path("root") / "1_structure_optimisation"
        self.assertEqual(
            p3._phon3_folder(opt), Path("root") / p3.PHON3PY_DIR_NAME
        )


class InheritanceFixture(unittest.TestCase):
    """A structure folder with a completed harmonic run to inherit from."""

    HARMONIC_DIM = [3, 3, 3]
    HARMONIC_KPOINTS = [2, 2, 2]  # already divided down by HARMONIC_DIM

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.opt = self.tmp / "1_structure_optimisation"
        self.opt.mkdir()
        self.phon = self.tmp / p3.PHON_DIR_NAME
        self.phon.mkdir()
        (self.phon / "POSCAR").write_text("poscar\n", encoding="utf-8")
        (self.phon / "POTCAR").write_text("potcar\n", encoding="utf-8")
        (self.phon / "INCAR").write_text(" ENCUT = 700\n", encoding="utf-8")
        (self.phon / "KPOINTS").write_text(
            "auto\n0\nGamma\n"
            + " ".join(str(k) for k in self.HARMONIC_KPOINTS)
            + "\n0 0 0\n",
            encoding="utf-8",
        )
        _write_disp_yaml(
            self.phon / "phonopy_disp.yaml", _diag(self.HARMONIC_DIM)
        )
        self.phon3 = self.tmp / p3.PHON3PY_DIR_NAME


@unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
class HarmonicDimTests(InheritanceFixture):
    def test_dim_is_read_from_the_phonopy_run(self):
        self.assertEqual(p3.harmonic_dim(self.opt), self.HARMONIC_DIM)

    def test_missing_harmonic_run_reads_as_no_dim(self):
        shutil.rmtree(self.phon)
        self.assertIsNone(p3.harmonic_dim(self.opt))


class SetupTests(InheritanceFixture):
    """phono3py_setup declares the harmonic supercell it inherits fc2 from."""

    def _run_setup(self, disp_values, harmonic=None, **kwargs):
        """Run the setup with phono3py and the INCAR/KPOINTS writers mocked.

        Returns (phono3py argument list, write_k_points mock). ``harmonic`` pins
        what the yaml readers report, so these run without PyYAML installed.
        """
        if harmonic is None:
            harmonic = self.HARMONIC_DIM
        with mock.patch.object(p3, "_run_phono3py_setup") as run, mock.patch.object(
            p3, "_supercell_dim", return_value=harmonic
        ), mock.patch.object(p3, "harmonic_dim", return_value=harmonic
        ), mock.patch.object(p3.vp, "write_incar"), mock.patch.object(
            p3.vp, "write_k_points"
        ) as write_k:
            run.return_value = mock.Mock(stdout="")
            # the displacement files phono3py would have written
            def _fake_run(cwd, args, action):
                (Path(cwd) / "POSCAR-00001").write_text("x", encoding="utf-8")
                return mock.Mock(stdout="")

            run.side_effect = _fake_run
            p3.phono3py_setup(disp_values, self.opt, **kwargs)
            self.assertTrue(run.called, "phono3py was never invoked")
            return run.call_args[0][1], write_k

    def test_the_harmonic_supercell_is_inherited_by_default(self):
        # an fc3 supercell is normally at or below the harmonic one, so the
        # harmonic one is the default rather than something to re-enter
        args, _ = self._run_setup(None)
        self.assertIn("--dim=3 3 3", args)
        # both orders share the supercell, so --dim-fc2 is not needed at all
        self.assertFalse([a for a in args if a.startswith("--dim-fc2")])

    def test_an_explicit_supercell_overrules_the_default(self):
        args, _ = self._run_setup([2, 2, 2])
        self.assertIn("--dim=2 2 2", args)

    def test_inheriting_needs_a_readable_harmonic_supercell(self):
        with mock.patch.object(p3, "_run_phono3py_setup") as run, mock.patch.object(
            p3, "harmonic_dim", return_value=None
        ):
            p3.phono3py_setup(None, self.opt)
        run.assert_not_called()

    def test_a_supercell_larger_than_the_harmonic_one_is_flagged(self):
        # allowed, since the user may mean it - but it inverts the usual relation
        with mock.patch.object(sys.stdout, "write") as out:
            self._run_setup([4, 4, 4])
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertIn("larger than the harmonic", printed)

    def test_no_warning_when_the_supercell_is_smaller(self):
        with mock.patch.object(sys.stdout, "write") as out:
            self._run_setup([2, 2, 2])
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertNotIn("larger than the harmonic", printed)

    def test_dim_fc2_matches_the_harmonic_run(self):
        # this is the inheritance: fc2 is only transferable if phono3py is told
        # the supercell the phonopy run actually used
        args, _ = self._run_setup([2, 2, 2])
        self.assertIn("--dim=2 2 2", args)
        self.assertIn("--dim-fc2=3 3 3", args)

    def test_dim_fc2_is_omitted_when_the_supercells_match(self):
        # same size for both orders: phono3py uses the one supercell, and the
        # inherited fc2 still matches it
        args, _ = self._run_setup([3, 3, 3])
        self.assertIn("--dim=3 3 3", args)
        self.assertFalse([a for a in args if a.startswith("--dim-fc2")])

    def test_explicit_fc2_dim_overrides_the_harmonic_run(self):
        args, _ = self._run_setup([2, 2, 2], fc2_dim=[4, 4, 4])
        self.assertIn("--dim-fc2=4 4 4", args)

    def test_cutoff_pair_distance_is_passed_through(self):
        args, _ = self._run_setup([2, 2, 2], cutoff_pair_distance=5.0)
        self.assertIn("--cutoff-pair-distance=5.0", args)
        args, _ = self._run_setup([2, 2, 2])
        self.assertFalse([a for a in args if a.startswith("--cutoff-pair")])

    def test_kpoints_are_rescaled_from_the_unit_cell_mesh(self):
        # no optimisation KPOINTS: the harmonic KPOINTS was the unit-cell mesh
        # divided by 3 3 3, so a 2 2 2 fc3 supercell needs (2*3)/2 = 3
        _, write_k = self._run_setup([2, 2, 2])
        self.assertTrue(write_k.called)
        self.assertEqual(write_k.call_args[0][1], [3, 3, 3])

    def test_kpoints_come_from_the_optimisation_when_it_has_them(self):
        # the converged unit-cell mesh itself, not the lossy round trip through
        # the harmonic one: 9 / 3 truncated to 3, times 3 would give 9 back
        # here, but 7 / 3 -> 2 -> 6 would not; 7 / 2 must give 3 directly
        (self.opt / "KPOINTS").write_text(
            "auto\n0\nGamma\n7 7 7\n0 0 0\n", encoding="utf-8"
        )
        with mock.patch.object(p3.vp, "parse_k_points", return_value=[7, 7, 7]) as parse:
            _, write_k = self._run_setup([2, 2, 2])
        self.assertEqual(parse.call_args[0][0], self.opt / "KPOINTS")
        self.assertEqual(write_k.call_args[0][1], [3, 3, 3])

    def test_structure_and_potential_are_copied_across(self):
        self._run_setup([2, 2, 2])
        self.assertEqual(
            (self.phon3 / "POSCAR").read_text(encoding="utf-8"), "poscar\n"
        )
        self.assertEqual(
            (self.phon3 / "POTCAR").read_text(encoding="utf-8"), "potcar\n"
        )

    def test_missing_harmonic_folder_aborts(self):
        shutil.rmtree(self.phon)
        with mock.patch.object(p3, "_run_phono3py_setup") as run:
            p3.phono3py_setup([2, 2, 2], self.opt)
        run.assert_not_called()
        self.assertFalse(self.phon3.exists())

    def test_invalid_supercell_aborts(self):
        with mock.patch.object(p3, "_run_phono3py_setup") as run:
            p3.phono3py_setup([2, 0, 2], self.opt)
        run.assert_not_called()


class InheritFc2Tests(InheritanceFixture):
    """The fc2 hand-over is refused unless it is for the expected supercell."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        (self.phon / p3.PHONOPY_FC_HDF5).write_text("fc2-data", encoding="utf-8")

    def _write_phon3_yaml(self, fc3_dim, fc2_dim=None):
        _write_disp_yaml(
            self.phon3 / "phono3py_disp.yaml",
            _diag(fc3_dim),
            _diag(fc2_dim) if fc2_dim else None,
        )

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_matching_supercell_is_copied_in(self):
        self._write_phon3_yaml([2, 2, 2], self.HARMONIC_DIM)
        result = p3.phono3py_inherit_fc2(self.opt)
        self.assertEqual(result, self.phon3 / "fc2.hdf5")
        self.assertEqual(
            (self.phon3 / "fc2.hdf5").read_text(encoding="utf-8"), "fc2-data"
        )

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_mismatched_supercell_is_refused(self):
        # the setup declared a different --dim-fc2 than the phonopy run used, so
        # phonopy's force constants are the wrong shape for it
        self._write_phon3_yaml([2, 2, 2], [4, 4, 4])
        self.assertIsNone(p3.phono3py_inherit_fc2(self.opt))
        self.assertFalse((self.phon3 / "fc2.hdf5").exists())

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_single_supercell_setup_matches_on_the_fc3_dim(self):
        # no --dim-fc2 was declared, so fc2 is expected on the fc3 supercell
        self._write_phon3_yaml(self.HARMONIC_DIM)
        self.assertIsNotNone(p3.phono3py_inherit_fc2(self.opt))

    def test_missing_harmonic_force_constants_are_reported(self):
        (self.phon / p3.PHONOPY_FC_HDF5).unlink()
        self.assertIsNone(p3.phono3py_inherit_fc2(self.opt))

    def test_missing_phono3py_folder_is_reported(self):
        shutil.rmtree(self.phon3)
        self.assertIsNone(p3.phono3py_inherit_fc2(self.opt))


class ForceConstantsTests(InheritanceFixture):
    """fc3 is only built once both FORCES_FC3 and the inherited fc2 are there."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()

    def test_missing_force_sets_aborts(self):
        (self.phon3 / "fc2.hdf5").write_text("fc2", encoding="utf-8")
        with mock.patch.object(p3, "_run_phono3py_fc") as run:
            self.assertIsNone(p3.phono3py_force_constants(self.opt))
        run.assert_not_called()

    def test_missing_inherited_fc2_aborts(self):
        # without the hand-over phono3py would look for a harmonic displacement
        # set this workflow never computes, so stop with the inheritance step
        # named rather than letting it fail deep inside phono3py
        (self.phon3 / "FORCES_FC3").write_text("forces", encoding="utf-8")
        with mock.patch.object(p3, "_run_phono3py_fc") as run:
            self.assertIsNone(p3.phono3py_force_constants(self.opt))
        run.assert_not_called()

    def test_both_present_writes_fc3(self):
        (self.phon3 / "FORCES_FC3").write_text("forces", encoding="utf-8")
        (self.phon3 / "fc2.hdf5").write_text("fc2", encoding="utf-8")

        def _fake_run(cwd, action):
            (Path(cwd) / "fc3.hdf5").write_text("fc3", encoding="utf-8")
            return mock.Mock(stdout="")

        with mock.patch.object(p3, "_run_phono3py_fc", side_effect=_fake_run) as run:
            result = p3.phono3py_force_constants(self.opt)
        self.assertEqual(result, (self.phon3 / "fc3.hdf5", self.phon3 / "fc2.hdf5"))
        run.assert_called_once()

    def test_a_stale_fc3_is_moved_aside_not_reread(self):
        # phono3py-load would READ an existing fc3.hdf5 instead of rebuilding it
        # from the current FORCES_FC3
        (self.phon3 / "FORCES_FC3").write_text("forces", encoding="utf-8")
        (self.phon3 / "fc2.hdf5").write_text("fc2", encoding="utf-8")
        (self.phon3 / "fc3.hdf5").write_text("old", encoding="utf-8")
        seen = []

        def _fake_run(cwd, action):
            seen.append((Path(cwd) / "fc3.hdf5").exists())
            (Path(cwd) / "fc3.hdf5").write_text("new", encoding="utf-8")
            return mock.Mock(stdout="")

        with mock.patch.object(p3, "_run_phono3py_fc", side_effect=_fake_run):
            p3.phono3py_force_constants(self.opt)
        self.assertEqual(seen, [False])
        self.assertEqual((self.phon3 / "fc3.hdf5.bak").read_text(encoding="utf-8"), "old")


class ForceSetsTests(InheritanceFixture):
    """FORCES_FC3 collection resolves displacement paths and counts them."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        _write_disp_yaml(self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]))

    def _add_displacement(self, index, with_result=True):
        (self.phon3 / f"POSCAR-{index:05d}").write_text("x", encoding="utf-8")
        if with_result:
            run_dir = self.phon3 / f"disp-{index:05d}"
            run_dir.mkdir()
            (run_dir / "vasprun.xml").write_text("<xml/>", encoding="utf-8")

    def test_no_results_aborts(self):
        self._add_displacement(1, with_result=False)
        with mock.patch.object(p3, "_run_phono3py_setup") as run:
            self.assertIsNone(p3.phono3py_force_sets(self.opt))
        run.assert_not_called()

    def test_vasprun_paths_are_absolute(self):
        # phono3py runs with cwd inside the stage folder, so a relative path
        # still carrying the folder name would be resolved into it twice
        self._add_displacement(1)
        self._add_displacement(2)

        def _fake_run(cwd, args, action):
            (Path(cwd) / "FORCES_FC3").write_text("forces", encoding="utf-8")
            return mock.Mock(stdout="")

        with mock.patch.object(
            p3, "_run_phono3py_setup", side_effect=_fake_run
        ) as run:
            result = p3.phono3py_force_sets(self.opt)
        self.assertEqual(result, self.phon3 / "FORCES_FC3")
        args = run.call_args[0][1]
        self.assertEqual(args[0], "--cf3")
        self.assertEqual(len(args), 3)
        for path in args[1:]:
            self.assertTrue(Path(path).is_absolute())

    def test_missing_disp_yaml_aborts(self):
        (self.phon3 / "phono3py_disp.yaml").unlink()
        self._add_displacement(1)
        with mock.patch.object(p3, "_run_phono3py_setup") as run:
            self.assertIsNone(p3.phono3py_force_sets(self.opt))
        run.assert_not_called()


class ForcesSubmitTests(InheritanceFixture):
    """The force submission is a throttled job array over the pair displacements."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        for name in ("INCAR", "POTCAR", "KPOINTS"):
            (self.phon3 / name).write_text("x\n", encoding="utf-8")
        for i in (1, 2, 3):
            (self.phon3 / f"POSCAR-{i:05d}").write_text("x", encoding="utf-8")

    def _submit(self, dry_run=False):
        with mock.patch.object(p3.vp, "incar_change"), mock.patch.object(
            p3.vp, "parse_incar", return_value={}
        ), mock.patch.object(
            p3.hpc, "resolve_resources_for_poscar", side_effect=lambda r, p: r
        ), mock.patch.object(
            p3.hpc, "compute_ncore", return_value=4
        ), mock.patch.object(
            p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
        ) as write, mock.patch.object(
            p3.shutil, "copy"
        ), mock.patch(  # the shared array helper (phonopy stage) submits
            "gogophono.phonopy_calcs.phonopy_process._submit_or_dry"
        ) as submit:
            p3.phono3py_forces_submit(self.opt, dry_run=dry_run)
        return write, submit

    def test_array_is_sized_and_throttled(self):
        write, submit = self._submit()
        self.assertEqual(write.call_args.kwargs["array_size"], 3)
        self.assertEqual(
            write.call_args.kwargs["array_throttle"], p3.PHON3_ARRAY_MAX_CONCURRENT
        )
        submit.assert_called_once()
        self.assertIs(submit.call_args[0][1], False)

    def test_dry_run_is_passed_through(self):
        _, submit = self._submit(dry_run=True)
        self.assertIs(submit.call_args[0][1], True)

    def _record(self):
        return json.loads(
            (self.phon3 / p3.FORCES_SUBMIT_RECORD).read_text(encoding="utf-8")
        )

    def test_a_real_submission_is_recorded(self):
        self._submit()
        self.assertTrue(self._record()["submitted"])
        self.assertEqual(p3.forces_submission_state(self.phon3), "none")  # no yaml
        (self.phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")
        self.assertEqual(p3.forces_submission_state(self.phon3), "submitted")

    def test_a_dry_run_is_recorded_as_not_submitted(self):
        self._submit(dry_run=True)
        self.assertFalse(self._record()["submitted"])
        (self.phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")
        self.assertEqual(p3.forces_submission_state(self.phon3), "prepared")

    def test_a_refused_submission_is_recorded_as_not_submitted(self):
        with mock.patch.object(p3.vp, "incar_change"), mock.patch.object(
            p3.vp, "parse_incar", return_value={}
        ), mock.patch.object(
            p3.hpc, "resolve_resources_for_poscar", side_effect=lambda r, p: r
        ), mock.patch.object(p3.hpc, "compute_ncore", return_value=4), mock.patch.object(
            p3.hpc, "max_array_size", return_value=1000
        ), mock.patch.object(
            p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
        ), mock.patch.object(p3.shutil, "copy"), mock.patch.object(
            p3.hpc, "submit_job", return_value=False
        ):
            ok = p3.phono3py_forces_submit(self.opt)
        self.assertFalse(ok)
        self.assertFalse(self._record()["submitted"])

    def test_missing_vasp_inputs_abort(self):
        (self.phon3 / "POTCAR").unlink()
        with mock.patch.object(p3.hpc, "write_job_script") as write:
            p3.phono3py_forces_submit(self.opt)
        write.assert_not_called()

    def test_no_displacements_aborts(self):
        for p in self.phon3.glob("POSCAR-*"):
            p.unlink()
        with mock.patch.object(p3.hpc, "write_job_script") as write:
            p3.phono3py_forces_submit(self.opt)
        write.assert_not_called()


class Fc2GenerationTests(InheritanceFixture):
    """fc2 is built from the harmonic FORCE_SETS when it was never written out."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        _write_disp_yaml(
            self.phon3 / "phono3py_disp.yaml",
            _diag([2, 2, 2]),
            _diag(self.HARMONIC_DIM),
        )
        # the harmonic stage stopped at FORCE_SETS - no force_constants.hdf5
        (self.phon / "FORCE_SETS").write_text("forces", encoding="utf-8")

    def _write_fc(self, *a, **k):
        (self.phon / p3.PHONOPY_FC_HDF5).write_text("built-fc2", encoding="utf-8")
        return self.phon / p3.PHONOPY_FC_HDF5

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_missing_force_constants_are_built_then_copied(self):
        with mock.patch.object(
            p3, "_generate_harmonic_fc2", side_effect=self._write_fc
        ) as gen:
            result = p3.phono3py_inherit_fc2(self.opt)
        gen.assert_called_once()
        # built for the harmonic supercell, which is what --dim-fc2 declared
        self.assertEqual(gen.call_args[0][1], self.HARMONIC_DIM)
        self.assertEqual(result, self.phon3 / "fc2.hdf5")
        self.assertEqual(
            (self.phon3 / "fc2.hdf5").read_text(encoding="utf-8"), "built-fc2"
        )

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_existing_force_constants_are_not_rebuilt(self):
        (self.phon / p3.PHONOPY_FC_HDF5).write_text("existing", encoding="utf-8")
        with mock.patch.object(p3, "_generate_harmonic_fc2") as gen:
            result = p3.phono3py_inherit_fc2(self.opt)
        gen.assert_not_called()
        self.assertEqual(
            (self.phon3 / "fc2.hdf5").read_text(encoding="utf-8"), "existing"
        )
        self.assertIsNotNone(result)

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_a_supercell_mismatch_is_caught_before_anything_is_built(self):
        # generating force constants the setup cannot use would be wasted work
        _write_disp_yaml(
            self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]), _diag([4, 4, 4])
        )
        with mock.patch.object(p3, "_generate_harmonic_fc2") as gen:
            self.assertIsNone(p3.phono3py_inherit_fc2(self.opt))
        gen.assert_not_called()

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_missing_force_sets_stop_the_build(self):
        (self.phon / "FORCE_SETS").unlink()
        with mock.patch.object(p3, "_generate_harmonic_fc2") as gen:
            self.assertIsNone(p3.phono3py_inherit_fc2(self.opt))
        gen.assert_not_called()

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_a_failed_build_is_reported(self):
        with mock.patch.object(p3, "_generate_harmonic_fc2", return_value=None):
            self.assertIsNone(p3.phono3py_inherit_fc2(self.opt))
        self.assertFalse((self.phon3 / "fc2.hdf5").exists())


class Fc2GenerationCommandTests(InheritanceFixture):
    """The generator covers both phonopy generations, as phonopy split --dim off."""

    def test_the_load_form_is_tried_first(self):
        def _load(folder, args, action):
            (folder / p3.PHONOPY_FC_HDF5).write_text("x", encoding="utf-8")
            return "ok"

        with mock.patch.object(
            p3, "_run_phonopy_load", side_effect=_load
        ) as load, mock.patch.object(p3.sp, "run") as run:
            result = p3._generate_harmonic_fc2(self.phon, self.HARMONIC_DIM)
        self.assertEqual(result, self.phon / p3.PHONOPY_FC_HDF5)
        self.assertEqual(load.call_args[0][1], ["--writefc", "--hdf5"])
        run.assert_not_called()

    def test_the_v3_form_is_the_fallback(self):
        # phonopy v4 moved --dim onto phonopy-init, so this form only lands on v3
        def _run(cmd, **kwargs):
            (self.phon / p3.PHONOPY_FC_HDF5).write_text("x", encoding="utf-8")
            return mock.Mock(stdout="")

        with mock.patch.object(
            p3, "_run_phonopy_load", return_value=None
        ), mock.patch.object(p3.sp, "run", side_effect=_run) as run:
            result = p3._generate_harmonic_fc2(self.phon, self.HARMONIC_DIM)
        self.assertEqual(result, self.phon / p3.PHONOPY_FC_HDF5)
        cmd = run.call_args[0][0]
        self.assertEqual(cmd[0], "phonopy")
        self.assertIn("--dim=3 3 3", cmd)
        for flag in ("-c", "POSCAR", "--writefc", "--hdf5", "--pa=auto"):
            self.assertIn(flag, cmd)

    def test_the_fallback_is_skipped_without_a_known_supercell(self):
        # the v3 form has to state --dim, so there is nothing to fall back to
        with mock.patch.object(
            p3, "_run_phonopy_load", return_value=None
        ), mock.patch.object(p3.sp, "run") as run:
            self.assertIsNone(p3._generate_harmonic_fc2(self.phon, None))
        run.assert_not_called()

    def test_a_missing_phonopy_is_reported(self):
        with mock.patch.object(
            p3, "_run_phonopy_load", return_value=None
        ), mock.patch.object(p3.sp, "run", side_effect=FileNotFoundError):
            self.assertIsNone(
                p3._generate_harmonic_fc2(self.phon, self.HARMONIC_DIM)
            )



class VersionDispatchTests(unittest.TestCase):
    """The v3 / v4 CLI split is handled the way the harmonic stage handles it.

    phono3py v4 moved the setup operations onto a 'phono3py-init' entry point and
    dropped '--sym-fc' (symmetrisation became the default), so both forms have to
    work without the user being asked which version their cluster module has.
    """

    def setUp(self):
        # the '--sym-fc' support flag is cached across calls; each test decides
        # what it should be seeded to
        self._saved = p3._SYM_FC_FLAG_SUPPORTED
        self.addCleanup(setattr, p3, "_SYM_FC_FLAG_SUPPORTED", self._saved)
        p3._SYM_FC_FLAG_SUPPORTED = None

    def test_setup_prefers_the_v4_entry_point(self):
        with mock.patch.object(p3.sp, "run") as run:
            p3._run_phono3py_setup("cwd", ["-d"], "do a thing")
        self.assertEqual(run.call_args[0][0][0], "phono3py-init")

    def test_setup_falls_back_to_v3(self):
        # no 'phono3py-init' installed: the same operation lives on 'phono3py'
        calls = []

        def _run(cmd, **kwargs):
            calls.append(cmd[0])
            if cmd[0] == "phono3py-init":
                raise FileNotFoundError
            return mock.Mock(stdout="")

        with mock.patch.object(p3.sp, "run", side_effect=_run):
            result = p3._run_phono3py_setup("cwd", ["-d"], "do a thing")
        self.assertIsNotNone(result)
        self.assertEqual(calls, ["phono3py-init", "phono3py"])

    def test_setup_reports_when_neither_entry_point_exists(self):
        with mock.patch.object(p3.sp, "run", side_effect=FileNotFoundError):
            self.assertIsNone(p3._run_phono3py_setup("cwd", ["-d"], "do a thing"))

    # --- fc build: phono3py-load first, the older explicit form as fallback --

    @staticmethod
    def _no_load(record=None, legacy=None):
        """An sp.run stand-in for an install without phono3py-load.

        ``legacy`` handles the 'phono3py' calls (default: succeed).
        """

        def _run(cmd, **kwargs):
            if record is not None:
                record.append(list(cmd))
            if cmd[0] == "phono3py-load":
                raise FileNotFoundError
            if legacy is not None:
                return legacy(cmd)
            return mock.Mock(stdout="")

        return _run

    def test_fc_build_prefers_phono3py_load(self):
        # phono3py-load reads the inherited fc2.hdf5 itself and symmetrises by
        # default, so nothing else is needed once it writes fc3.hdf5
        with tempfile.TemporaryDirectory() as tmp:

            def _run(cmd, **kwargs):
                (Path(tmp) / "fc3.hdf5").write_text("x", encoding="utf-8")
                return mock.Mock(stdout="")

            with mock.patch.object(p3, "_phono3py_is_v4", return_value=False), \
                    mock.patch.object(p3.sp, "run", side_effect=_run) as run:
                self.assertIsNotNone(p3._run_phono3py_fc(tmp, "write fc3.hdf5"))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args[0][0], ["phono3py-load", "phono3py_disp.yaml"])

    def test_fc_build_on_v4_uses_plain_phono3py(self):
        # v4 keeps phono3py-load only as a deprecated alias of 'phono3py'
        with tempfile.TemporaryDirectory() as tmp:

            def _run(cmd, **kwargs):
                (Path(tmp) / "fc3.hdf5").write_text("x", encoding="utf-8")
                return mock.Mock(stdout="")

            with mock.patch.object(p3, "_phono3py_is_v4", return_value=True), \
                    mock.patch.object(p3.sp, "run", side_effect=_run) as run:
                self.assertIsNotNone(p3._run_phono3py_fc(tmp, "write fc3.hdf5"))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args[0][0], ["phono3py", "phono3py_disp.yaml"])

    def test_without_phono3py_load_the_inherited_fc2_is_read(self):
        # the plain 'phono3py' command rebuilds fc2 unless told to read it
        calls = []
        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(p3.sp, "run", side_effect=self._no_load(calls)):
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        self.assertEqual(calls[-1][:3], ["phono3py", "phono3py_disp.yaml", "--fc2"])

    def test_a_load_run_without_fc3_falls_back(self):
        calls = []

        def _run(cmd, **kwargs):
            calls.append(cmd[0])
            return mock.Mock(stdout="")

        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(p3.sp, "run", side_effect=_run):
                p3._run_phono3py_fc("no-such-dir", "write fc3.hdf5")
        self.assertEqual(calls, ["phono3py-load", "phono3py"])

    def test_v3_gets_the_sym_fc_flag(self):
        # no 'phono3py-init' on PATH means v3, which needs the flag
        calls = []
        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(p3.sp, "run", side_effect=self._no_load(calls)):
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        self.assertIn("--sym-fc", calls[-1])

    def test_v4_omits_the_sym_fc_flag(self):
        # v4 runs only the load form, which takes neither '--sym-fc' nor '--fc2'
        calls = []

        def _run(cmd, **kwargs):
            calls.append(list(cmd))
            return mock.Mock(stdout="", stderr="")

        with mock.patch.object(p3.shutil, "which", return_value="/usr/bin/x"):
            with mock.patch.object(p3.sp, "run", side_effect=_run):
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        self.assertEqual(calls, [["phono3py", "phono3py_disp.yaml"]])

    def test_an_error_after_a_complete_fc3_is_a_success(self):
        # phono3py writes phono3py.yaml AFTER fc3.hdf5; a failure there (seen on
        # a read-only phono3py.yaml) must not throw the force constants away
        def _run(cmd, **kwargs):
            raise p3.sp.CalledProcessError(
                1, cmd, output='fc3 was written into "fc3.hdf5".\n',
                stderr="OSError: [Errno 30] Read-only file system: 'phono3py.yaml'",
            )

        for v4 in (True, False):
            with self.subTest(v4=v4), \
                    mock.patch.object(p3, "_phono3py_is_v4", return_value=v4), \
                    mock.patch.object(p3, "_fc3_complete", return_value=True), \
                    mock.patch.object(p3.sp, "run", side_effect=_run) as run, \
                    mock.patch("builtins.print") as out:
                result = p3._run_phono3py_fc("cwd", "write fc3.hdf5")
                self.assertIsNotNone(result)
                self.assertEqual(run.call_count, 1)
                printed = " ".join(str(c.args[0]) for c in out.call_args_list)
                self.assertIn("Read-only file system", printed)

    def test_a_truncated_fc3_after_an_error_is_a_failure(self):
        def _run(cmd, **kwargs):
            raise p3.sp.CalledProcessError(1, cmd, output="", stderr="killed")

        with mock.patch.object(p3, "_phono3py_is_v4", return_value=True), \
                mock.patch.object(p3, "_fc3_complete", return_value=False), \
                mock.patch.object(p3.sp, "run", side_effect=_run):
            self.assertIsNone(p3._run_phono3py_fc("cwd", "write fc3.hdf5"))

    def test_v4_never_falls_back_to_the_fc2_form(self):
        # v4's plain 'phono3py' is the load form and rejects '--fc2'
        calls = []

        def _fail(cmd, **kwargs):
            calls.append(list(cmd))
            raise p3.sp.CalledProcessError(1, cmd, output="", stderr="boom")

        def _no_fc3(cmd, **kwargs):
            calls.append(list(cmd))
            return mock.Mock(stdout="", stderr="")

        for run in (_fail, _no_fc3):
            calls.clear()
            with self.subTest(run=run.__name__), \
                    mock.patch.object(p3, "_phono3py_is_v4", return_value=True), \
                    mock.patch.object(p3.sp, "run", side_effect=run):
                self.assertIsNone(p3._run_phono3py_fc("no-such-dir", "write fc3.hdf5"))
            self.assertEqual(calls, [["phono3py", "phono3py_disp.yaml"]])

    def test_a_rejected_sym_fc_is_retried_without_it(self):
        # a v4 phono3py reached through a wrong seed guess: it rejects the flag,
        # and the retry (and every later call) must drop it rather than fail
        calls = []

        def _legacy(cmd):
            if "--sym-fc" in cmd:
                raise p3.sp.CalledProcessError(
                    2, cmd, output="", stderr="unrecognized arguments: --sym-fc"
                )
            return mock.Mock(stdout="")

        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(
                p3.sp, "run", side_effect=self._no_load(calls, _legacy)
            ):
                result = p3._run_phono3py_fc("cwd", "write fc3.hdf5")
                self.assertIsNotNone(result)
                # the correction sticks, so the next call goes straight through
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        legacy = [c for c in calls if c[0] == "phono3py"]
        self.assertEqual(len(legacy), 3)
        self.assertIn("--sym-fc", legacy[0])
        self.assertNotIn("--sym-fc", legacy[1])
        self.assertNotIn("--sym-fc", legacy[2])

    def test_an_unrelated_failure_is_not_retried(self):
        # a real phono3py error must be reported once, not masked by a retry
        calls = []

        def _legacy(cmd):
            raise p3.sp.CalledProcessError(
                1, cmd, output="", stderr="displacement count mismatch"
            )

        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(
                p3.sp, "run", side_effect=self._no_load(calls, _legacy)
            ):
                self.assertIsNone(p3._run_phono3py_fc("cwd", "write fc3.hdf5"))
        self.assertEqual(len([c for c in calls if c[0] == "phono3py"]), 1)





def _importable(name):
    try:
        __import__(name)
    except Exception:
        return False
    return not isinstance(sys.modules.get(name), mock.MagicMock)


HAVE_ANALYSIS = all(_importable(m) for m in ("h5py", "numpy", "pandas", "matplotlib"))


class KappaNamingTests(unittest.TestCase):
    """The kappa file name is how a sweep keeps its meshes apart."""

    def test_filename_matches_phono3py_convention(self):
        # phono3py builds the suffix as '-m%d%d%d'
        self.assertEqual(p3._kappa_filename([11, 11, 11]), "kappa-m111111.hdf5")
        self.assertEqual(p3._kappa_filename([7, 7, 7]), "kappa-m777.hdf5")
        self.assertEqual(p3._kappa_filename([9, 9, 11]), "kappa-m9911.hdf5")


class TransportArgsTests(unittest.TestCase):
    """Each transport treatment maps to the flags its phono3py version wants."""

    def test_rta_and_lbte(self):
        self.assertEqual(p3._transport_args("rta"), ["--br"])
        self.assertEqual(p3._transport_args("lbte"), ["--lbte"])

    def test_wigner_on_v3_uses_the_removed_flag(self):
        with mock.patch.object(p3, "_phono3py_is_v4", return_value=False):
            self.assertEqual(p3._transport_args("wigner"), ["--br", "--wigner"])

    def test_wigner_on_v4_uses_the_plugin_transport_type(self):
        # v4 removed --wigner; the solver is the separate phono3py-wte plugin
        with mock.patch.object(p3, "_phono3py_is_v4", return_value=True):
            self.assertEqual(p3._transport_args("wigner"), ["--br", "--tt", "wte"])

    def test_an_unknown_mode_is_refused(self):
        self.assertIsNone(p3._transport_args("nonsense"))


class KappaSubmitTests(InheritanceFixture):
    """A sweep is a job array over meshes, all reading the same force constants."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        _write_disp_yaml(self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]))
        for name in ("fc2.hdf5", "fc3.hdf5"):
            (self.phon3 / name).write_text("x", encoding="utf-8")

    def _submit(self, meshes, mode="rta", dry_run=False):
        with mock.patch.object(
            p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
        ) as write, mock.patch.object(p3.shutil, "copy"), mock.patch.object(
            p3, "_submit_or_dry"
        ) as submit:
            p3.phono3py_kappa_submit(
                self.opt, meshes, dry_run=dry_run, mode=mode
            )
        return write, submit

    def _config(self, mode="rta"):
        with open(self.phon3 / p3._kappa_config_name(mode)) as handle:
            return json.load(handle)

    def test_the_array_has_one_task_per_mesh(self):
        write, submit = self._submit([[7, 7, 7], [9, 9, 9], [11, 11, 11]])
        self.assertEqual(write.call_args.kwargs["array_size"], 3)
        self.assertEqual(
            write.call_args.kwargs["array_throttle"], p3.KAPPA_ARRAY_MAX_CONCURRENT
        )
        submit.assert_called_once()

    def test_the_job_config_carries_the_meshes_and_mode(self):
        with mock.patch.object(p3, "_phono3py_is_v4", return_value=False):
            self._submit([[7, 7, 7], [9, 9, 9]])
        config = self._config()
        self.assertEqual(config["meshes"], [[7, 7, 7], [9, 9, 9]])
        self.assertEqual(config["mode_args"], ["--br"])
        # phono3py-load reads fc2/fc3.hdf5 and BORN by itself
        self.assertEqual(config["primary"], ["phono3py-load", "phono3py_disp.yaml"])

    def test_v4_runs_plain_phono3py_with_no_fallback(self):
        # v4: 'phono3py' does what phono3py-load did, and rejects the setup
        # flags (-c, --dim) and '--nac' the explicit fallback would need
        with mock.patch.object(p3, "_phono3py_is_v4", return_value=True):
            self._submit([[7, 7, 7]])
        config = self._config()
        self.assertEqual(config["primary"], ["phono3py", "phono3py_disp.yaml"])
        self.assertIsNone(config.get("fallback"))

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_the_v3_fallback_states_the_supercell(self):
        # an install without phono3py-load needs -c and --dim
        with mock.patch.object(p3, "_phono3py_is_v4", return_value=False):
            self._submit([[7, 7, 7]])
        fallback = self._config()["fallback"]
        self.assertIn("--dim=2 2 2", fallback)
        self.assertIn("-c", fallback)
        self.assertIn("POSCAR", fallback)

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_the_v3_fallback_reads_the_stored_force_constants(self):
        # without --fc2 --fc3 the plain command rebuilds both in every task
        with mock.patch.object(p3, "_phono3py_is_v4", return_value=False):
            self._submit([[7, 7, 7]])
        fallback = self._config()["fallback"]
        self.assertIn("--fc2", fallback)
        self.assertIn("--fc3", fallback)
        self.assertNotIn("--nac", fallback)
        self.assertFalse([a for a in fallback if a.startswith("--dim-fc2")])

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_the_v3_fallback_applies_nac_when_born_is_present(self):
        # the plain command never applies NAC unasked
        (self.phon3 / "BORN").write_text(BORN_TEXT, encoding="utf-8")
        self._submit([[7, 7, 7]])
        self.assertIn("--nac", self._config()["fallback"])

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_the_v3_fallback_declares_a_separate_fc2_supercell(self):
        _write_disp_yaml(
            self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]), _diag([3, 3, 3])
        )
        self._submit([[7, 7, 7]])
        self.assertIn("--dim-fc2=3 3 3", self._config()["fallback"])

    def test_lbte_mode_is_passed_through(self):
        self._submit([[7, 7, 7]], mode="lbte")
        self.assertEqual(self._config("lbte")["mode_args"], ["--lbte"])

    def test_dry_run_is_passed_through(self):
        _, submit = self._submit([[7, 7, 7]], dry_run=True)
        self.assertIs(submit.call_args[0][1], True)

    def test_missing_force_constants_abort(self):
        # every mesh reads these, so without them the array would fail per task
        (self.phon3 / "fc3.hdf5").unlink()
        write, _ = self._submit([[7, 7, 7]])
        write.assert_not_called()

    def test_an_invalid_mesh_aborts(self):
        write, _ = self._submit([[7, 0, 7]])
        write.assert_not_called()

    def test_no_meshes_aborts(self):
        write, _ = self._submit([])
        write.assert_not_called()


@unittest.skipUnless(HAVE_ANALYSIS, "h5py/numpy/pandas/matplotlib not installed")
class KappaCollectTests(InheritanceFixture):
    """The convergence table is read back from real kappa hdf5 files."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()

    def _write_kappa(self, mesh, kappa_300, extras=None):
        """A kappa file shaped like phono3py's, at 200/300/400 K."""
        import h5py
        import numpy as np

        temps = np.array([200.0, 300.0, 400.0])
        # six components (xx, yy, zz, yz, xz, xy); the off-diagonals stay zero
        kappa = np.zeros((3, 6))
        for i, scale in enumerate((1.5, 1.0, 0.75)):
            kappa[i, :3] = np.array(kappa_300) * scale
        path = self.phon3 / p3._kappa_filename(mesh)
        with h5py.File(path, "w") as f:
            f.create_dataset("temperature", data=temps)
            f.create_dataset("kappa", data=kappa)
            f.create_dataset("mesh", data=np.array(mesh))
            for key, value in (extras or {}).items():
                f.create_dataset(key, data=value)
        return path

    def test_meshes_are_ordered_by_q_point_count(self):
        import pandas as pd

        # written coarsest-last so alphabetical order would get it wrong
        self._write_kappa([11, 11, 11], [10.0, 10.0, 10.0])
        self._write_kappa([7, 7, 7], [12.0, 12.0, 12.0])
        self._write_kappa([9, 9, 9], [10.5, 10.5, 10.5])
        csv = p3.phono3py_kappa_collect(self.opt, temperature=300.0)
        self.assertIsNotNone(csv)
        df = pd.read_csv(csv)
        self.assertEqual(list(df["mesh"]), ["7x7x7", "9x9x9", "11x11x11"])
        self.assertEqual(list(df["q_points"]), [343, 729, 1331])

    def test_the_change_column_compares_with_the_coarser_mesh(self):
        import math

        import pandas as pd

        self._write_kappa([7, 7, 7], [10.0, 10.0, 10.0])
        self._write_kappa([9, 9, 9], [11.0, 11.0, 11.0])
        csv = p3.phono3py_kappa_collect(self.opt, temperature=300.0)
        df = pd.read_csv(csv)
        # the coarsest mesh has nothing to compare against
        self.assertTrue(math.isnan(df["change_pct"].iloc[0]))
        self.assertAlmostEqual(df["change_pct"].iloc[1], 10.0, places=6)

    def test_kappa_is_read_at_the_requested_temperature(self):
        import pandas as pd

        self._write_kappa([7, 7, 7], [10.0, 10.0, 10.0])
        csv = p3.phono3py_kappa_collect(self.opt, temperature=400.0)
        df = pd.read_csv(csv)
        self.assertEqual(df["temperature_K"].iloc[0], 400.0)
        # the 400 K row was scaled to 0.75 of the 300 K value
        self.assertAlmostEqual(df["kappa_avg"].iloc[0], 7.5, places=6)

    def test_anisotropic_components_are_kept_and_averaged(self):
        import pandas as pd

        self._write_kappa([7, 7, 7], [3.0, 6.0, 9.0])
        csv = p3.phono3py_kappa_collect(self.opt, temperature=300.0)
        df = pd.read_csv(csv)
        self.assertAlmostEqual(df["kappa_xx"].iloc[0], 3.0, places=6)
        self.assertAlmostEqual(df["kappa_zz"].iloc[0], 9.0, places=6)
        # trace/3
        self.assertAlmostEqual(df["kappa_avg"].iloc[0], 6.0, places=6)

    def test_wigner_coherence_terms_are_picked_up(self):
        import numpy as np
        import pandas as pd

        # a Wigner run adds its own kappa_* tensors; they are collected as found
        extra = np.zeros((3, 6))
        extra[:, :3] = 2.0
        self._write_kappa([7, 7, 7], [10.0, 10.0, 10.0], extras={"kappa_C": extra})
        csv = p3.phono3py_kappa_collect(self.opt, temperature=300.0)
        df = pd.read_csv(csv)
        self.assertIn("kappa_C_avg", df.columns)
        self.assertAlmostEqual(df["kappa_C_avg"].iloc[0], 2.0, places=6)

    def test_the_figure_is_written_alongside_the_csv(self):
        self._write_kappa([7, 7, 7], [10.0, 10.0, 10.0])
        csv = p3.phono3py_kappa_collect(self.opt, temperature=300.0)
        self.assertTrue(csv.exists())
        self.assertTrue((csv.parent / "kappa_convergence.pdf").exists())
        # results land in the shared analysis folder, not the calculation one
        self.assertEqual(csv.parent.name, "lattice_thermal")
        self.assertEqual(csv.parent.parent.name, "analysis")

    def test_no_kappa_files_is_reported(self):
        self.assertIsNone(p3.phono3py_kappa_collect(self.opt))

    def test_an_unreadable_file_is_skipped_not_fatal(self):
        import pandas as pd

        self._write_kappa([7, 7, 7], [10.0, 10.0, 10.0])
        (self.phon3 / "kappa-m999.hdf5").write_text("not hdf5", encoding="utf-8")
        csv = p3.phono3py_kappa_collect(self.opt, temperature=300.0)
        self.assertIsNotNone(csv)
        self.assertEqual(len(pd.read_csv(csv)), 1)


class KaccumTests(InheritanceFixture):
    """kaccum runs against a chosen kappa file and its output is kept verbatim."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        (self.phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")

    def test_the_densest_mesh_is_used_by_default(self):
        for mesh in ([7, 7, 7], [11, 11, 11]):
            (self.phon3 / p3._kappa_filename(mesh)).write_text("x", encoding="utf-8")
        with mock.patch.object(
            p3.sp, "run", return_value=mock.Mock(stdout="# data\n")
        ) as run:
            out = p3.phono3py_kaccum(self.opt)
        self.assertIn("kappa-m111111.hdf5", run.call_args[0][0])
        self.assertIsNotNone(out)
        self.assertEqual(out.read_text(encoding="utf-8"), "# data\n")

    def test_the_mfp_flag_is_passed_and_named(self):
        (self.phon3 / p3._kappa_filename([7, 7, 7])).write_text("x", encoding="utf-8")
        with mock.patch.object(
            p3.sp, "run", return_value=mock.Mock(stdout="x")
        ) as run:
            out = p3.phono3py_kaccum(self.opt, versus_mfp=True)
        self.assertIn("--mfp", run.call_args[0][0])
        self.assertIn("mfp", out.name)

    def test_a_named_mesh_without_a_kappa_file_is_reported(self):
        with mock.patch.object(p3.sp, "run") as run:
            self.assertIsNone(p3.phono3py_kaccum(self.opt, mesh=[7, 7, 7]))
        run.assert_not_called()

    def test_no_kappa_files_is_reported(self):
        with mock.patch.object(p3.sp, "run") as run:
            self.assertIsNone(p3.phono3py_kaccum(self.opt))
        run.assert_not_called()



class BornInheritanceTests(InheritanceFixture):
    """BORN has to reach the phono3py folder, since NAC turns on by its presence."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()

    def _gap(self, value):
        """Patch the band gap reader; None means no readable EIGENVAL."""
        return mock.patch.object(
            p3.vp,
            "get_band_gap_from_dir",
            return_value=None if value is None else (value, 0.0, value),
        )

    def test_born_is_copied_when_the_harmonic_stage_has_one(self):
        (self.phon / "BORN").write_text(BORN_TEXT, encoding="utf-8")
        with self._gap(2.5):
            result = p3.phono3py_inherit_born(self.opt)
        self.assertEqual(result, self.phon3 / "BORN")
        self.assertEqual(
            (self.phon3 / "BORN").read_text(encoding="utf-8"), BORN_TEXT
        )

    def test_a_gapped_material_without_born_is_warned_about(self):
        # nothing fails without BORN - phono3py just drops NAC - so the warning
        # is the only thing standing between the user and a quietly wrong kappa
        with self._gap(2.5), mock.patch.object(sys.stdout, "write") as out:
            self.assertIsNone(p3.phono3py_inherit_born(self.opt))
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertIn("WARNING", printed)
        self.assertIn("without the non-analytical term", printed.lower())

    def test_a_metal_without_born_is_not_warned_about(self):
        # Born charges are not defined for a metal, so a missing BORN is correct
        with self._gap(0.0), mock.patch.object(sys.stdout, "write") as out:
            self.assertIsNone(p3.phono3py_inherit_born(self.opt))
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertNotIn("WARNING", printed)
        self.assertIn("metal", printed)

    def test_an_unreadable_gap_is_reported_without_alarm(self):
        with self._gap(None), mock.patch.object(sys.stdout, "write") as out:
            self.assertIsNone(p3.phono3py_inherit_born(self.opt))
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertIn("could not be read", printed)
        self.assertNotIn("WARNING", printed)

    def test_a_missing_phono3py_folder_is_reported(self):
        shutil.rmtree(self.phon3)
        (self.phon / "BORN").write_text(BORN_TEXT, encoding="utf-8")
        self.assertIsNone(p3.phono3py_inherit_born(self.opt))

    def test_setup_carries_born_across(self):
        (self.phon / "BORN").write_text(BORN_TEXT, encoding="utf-8")

        def _fake_run(cwd, args, action):
            (Path(cwd) / "POSCAR-00001").write_text("x", encoding="utf-8")
            return mock.Mock(stdout="")

        with mock.patch.object(
            p3, "_run_phono3py_setup", side_effect=_fake_run
        ), mock.patch.object(
            p3, "_supercell_dim", return_value=self.HARMONIC_DIM
        ), mock.patch.object(
            p3, "harmonic_dim", return_value=self.HARMONIC_DIM
        ), mock.patch.object(p3.vp, "write_incar"), mock.patch.object(
            p3.vp, "write_k_points"
        ):
            p3.phono3py_setup([2, 2, 2], self.opt)
        self.assertEqual(
            (self.phon3 / "BORN").read_text(encoding="utf-8"), BORN_TEXT
        )

    def test_kappa_submit_refreshes_born_before_submitting(self):
        # the BORN file is often produced after the displacements were set up, so
        # the submission is the last chance to pick it up
        _write_disp_yaml(self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]))
        for name in ("fc2.hdf5", "fc3.hdf5"):
            (self.phon3 / name).write_text("x", encoding="utf-8")
        (self.phon / "BORN").write_text(BORN_TEXT, encoding="utf-8")
        self.assertFalse((self.phon3 / "BORN").exists())

        # the BORN copy is the thing under test, so shutil.copy has to stay real
        # for it - but the job template is fetched through importlib_resources,
        # which is stubbed when it is not installed, so that source will not
        # exist. Copy what is really there and skip what is not.
        real_copy = shutil.copy

        def _copy_if_real(src, dst):
            return real_copy(src, dst) if os.path.exists(src) else dst

        with mock.patch.object(
            p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
        ), mock.patch.object(
            p3.shutil, "copy", side_effect=_copy_if_real
        ), mock.patch.object(p3, "_submit_or_dry"), self._gap(2.5):
            p3.phono3py_kappa_submit(self.opt, [[7, 7, 7]])
        self.assertEqual(
            (self.phon3 / "BORN").read_text(encoding="utf-8"), BORN_TEXT
        )

    def test_a_second_array_gets_its_own_config_while_the_first_is_pending(self):
        _write_disp_yaml(self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]))
        for name in ("fc2.hdf5", "fc3.hdf5"):
            (self.phon3 / name).write_text("x", encoding="utf-8")
        (self.phon3 / "BORN").write_text(BORN_TEXT, encoding="utf-8")

        def submit(meshes):
            with mock.patch.object(
                p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
            ), mock.patch.object(p3.shutil, "copy"), mock.patch.object(
                p3, "_submit_or_dry", return_value=True
            ), self._gap(2.5):
                self.assertTrue(p3.phono3py_kappa_submit(self.opt, meshes))

        submit([[7, 7, 7]])
        submit([[9, 9, 9]])  # 7^3 still pending: must not rewrite its config
        first = json.loads((self.phon3 / "kappa_job_rta.json").read_text())
        second = json.loads((self.phon3 / "kappa_job_rta_2.json").read_text())
        self.assertEqual(first["meshes"], [[7, 7, 7]])
        self.assertEqual(second["meshes"], [[9, 9, 9]])
        self.assertEqual(
            p3._submitted_kappa_meshes(self.phon3, "rta"), [[7, 7, 7], [9, 9, 9]]
        )
        # once both have results, the original name is reused
        for mesh in ([7, 7, 7], [9, 9, 9]):
            (self.phon3 / p3._kappa_filename(mesh)).write_text("x")
        submit([[11, 11, 11]])
        self.assertEqual(
            json.loads((self.phon3 / "kappa_job_rta.json").read_text())["meshes"],
            [[11, 11, 11]],
        )



# ---------------------------------------------------------------------------
# Transport treatments keep their own files and job configs
# ---------------------------------------------------------------------------


class KappaModeSeparationTests(InheritanceFixture):
    """RTA, LBTE and Wigner runs at the same mesh must not collide."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()

    def test_non_rta_treatments_get_their_own_file_name(self):
        # phono3py appends '-o NAME' as '.NAME' before the extension
        self.assertEqual(
            p3._kappa_filename([11, 11, 11], "lbte"), "kappa-m111111.lbte.hdf5"
        )
        self.assertEqual(
            p3._kappa_filename([11, 11, 11], "wigner"), "kappa-m111111.wigner.hdf5"
        )
        # RTA keeps phono3py's plain name, so existing sweeps are still found
        self.assertEqual(p3._kappa_filename([11, 11, 11], "rta"), "kappa-m111111.hdf5")

    def test_each_treatment_only_sees_its_own_files(self):
        for name in ("kappa-m777.hdf5", "kappa-m999.hdf5", "kappa-m777.lbte.hdf5"):
            (self.phon3 / name).write_text("x", encoding="utf-8")
        rta = [p.name for p in p3._kappa_files(self.phon3, "rta")]
        lbte = [p.name for p in p3._kappa_files(self.phon3, "lbte")]
        self.assertEqual(rta, ["kappa-m777.hdf5", "kappa-m999.hdf5"])
        self.assertEqual(lbte, ["kappa-m777.lbte.hdf5"])

    def test_each_treatment_has_its_own_job_config(self):
        # one shared config would be rewritten under a still-queued array
        self.assertNotEqual(p3._kappa_config_name("rta"), p3._kappa_config_name("lbte"))


class MeshOfKappaFileTests(unittest.TestCase):
    def test_even_names_are_split_into_three(self):
        self.assertEqual(
            p3._mesh_of_kappa_file(Path("kappa-m121212.hdf5")), [12, 12, 12]
        )
        self.assertEqual(p3._mesh_of_kappa_file(Path("kappa-m777.lbte.hdf5")), [7, 7, 7])

    def test_an_ambiguous_name_is_not_guessed(self):
        # 9x9x11 runs together as 9911 - it could equally be 9x91x1
        self.assertIsNone(p3._mesh_of_kappa_file(Path("kappa-m9911.hdf5")))


class KaccumDensestMeshTests(InheritanceFixture):
    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        (self.phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")

    def test_densest_is_judged_by_q_points_not_name_length(self):
        # 11, 13 and 15 all give six-digit names; length alone picked the first
        for mesh in ([11, 11, 11], [15, 15, 15], [13, 13, 13]):
            (self.phon3 / p3._kappa_filename(mesh)).write_text("x", encoding="utf-8")
        with mock.patch.object(
            p3.sp, "run", return_value=mock.Mock(stdout="x")
        ) as run:
            p3.phono3py_kaccum(self.opt)
        self.assertIn("kappa-m151515.hdf5", run.call_args[0][0])


# ---------------------------------------------------------------------------
# Converged-mesh selection
# ---------------------------------------------------------------------------

# kappa_L at 300 K from the cubic SrTiO3 reference run, meshes 4, 8, 12 ... 28
STO_300K = [4.986, 4.388, 4.679, 4.219, 5.245, 5.218, 5.033, 5.359]


class SelectConvergedMeshTests(unittest.TestCase):
    def test_the_reference_run_selects_20x20x20(self):
        # index 4 is 20x20x20: within 5% of 24, 26 and 28
        self.assertEqual(p3.select_converged_mesh(STO_300K, 5.0), 4)

    def test_agreement_with_only_the_next_mesh_is_not_enough(self):
        # 8 and 12 agree to 6.6%, but 12 is 10% off the densest - a
        # successive-change rule at 7% would have stopped at 12
        self.assertEqual(p3.select_converged_mesh(STO_300K, 7.0), 4)

    def test_a_tighter_tolerance_can_leave_it_unconverged(self):
        self.assertIsNone(p3.select_converged_mesh(STO_300K, 1.0))

    def test_the_densest_mesh_is_never_selected_on_its_own(self):
        self.assertIsNone(p3.select_converged_mesh([5.0], 5.0))
        self.assertEqual(p3.select_converged_mesh([5.0, 5.01], 5.0), 0)

    def test_an_unreadable_point_blocks_convergence_past_it(self):
        self.assertIsNone(p3.select_converged_mesh([5.0, None, 5.0], 5.0))

    def test_several_temperatures_are_tested_together(self):
        # at 300 K index 2 passes; at 200 K index 1 passes. Taking the larger
        # per-temperature answer (2) is wrong: at 200 K, 10.5 is 7.6% off the
        # densest 9.7. The first index passing at BOTH is 3.
        at_300 = [5.0, 6.0, 5.0, 5.1, 5.0]
        at_200 = [12.0, 10.0, 10.5, 9.8, 9.7]
        self.assertEqual(p3.select_converged_mesh(at_300, 5.0), 2)
        self.assertEqual(p3.select_converged_mesh(at_200, 5.0), 1)
        self.assertEqual(p3.select_converged_mesh_all([at_300, at_200], 5.0), 3)


@unittest.skipUnless(HAVE_ANALYSIS, "h5py/numpy/pandas/matplotlib not installed")
class KappaSelectionAndExportTests(InheritanceFixture):
    """collect picks and records a mesh; export writes kappa(T) at that mesh."""

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()

    def _write_kappa(self, mesh, kappa_by_temp, mode="rta"):
        import h5py
        import numpy as np

        temps = np.array(sorted(kappa_by_temp), dtype=float)
        kappa = np.zeros((len(temps), 6))
        for i, temp in enumerate(temps):
            kappa[i, :3] = kappa_by_temp[temp]
        with h5py.File(self.phon3 / p3._kappa_filename(mesh, mode), "w") as f:
            f.create_dataset("temperature", data=temps)
            f.create_dataset("kappa", data=kappa)
            f.create_dataset("mesh", data=np.array(mesh))

    def _sweep(self, values_300, values_200=None):
        for i, k300 in enumerate(values_300):
            n = 4 * (i + 1)
            temps = {300.0: k300}
            temps[200.0] = values_200[i] if values_200 else 1.5 * k300
            self._write_kappa([n, n, n], temps)

    def test_the_selection_is_recorded(self):
        self._sweep(STO_300K)
        p3.phono3py_kappa_collect(self.opt, 300.0)
        selection = p3.read_kappa_selection(self.opt)
        self.assertEqual(selection["mesh"], [20, 20, 20])
        self.assertTrue(selection["converged"])

    def test_the_selected_row_is_flagged_in_the_table(self):
        import pandas as pd

        self._sweep(STO_300K)
        csv = p3.phono3py_kappa_collect(self.opt, 300.0)
        df = pd.read_csv(csv)
        self.assertEqual(list(df.loc[df["selected"], "mesh"]), ["20x20x20"])

    def test_the_strictest_temperature_decides(self):
        # converged by 4x4x4 at 300 K, but 200 K keeps drifting until 16x16x16
        self._sweep([5.0, 5.0, 5.0, 5.0, 5.0], [9.0, 8.0, 7.0, 6.2, 6.2])
        p3.phono3py_kappa_collect(self.opt, 300.0, check_temperatures=[200.0, 300.0])
        self.assertEqual(p3.read_kappa_selection(self.opt)["mesh"], [16, 16, 16])

    def test_an_unconverged_sweep_records_the_densest_mesh_as_such(self):
        self._sweep([3.0, 4.0, 5.0])
        p3.phono3py_kappa_collect(self.opt, 300.0)
        selection = p3.read_kappa_selection(self.opt)
        self.assertEqual(selection["mesh"], [12, 12, 12])
        self.assertFalse(selection["converged"])

    def test_every_mesh_gets_a_kappa_vs_temperature_csv(self):
        self._sweep([5.0, 5.0])
        csv = p3.phono3py_kappa_collect(self.opt, 300.0)
        by_mesh = sorted(p.name for p in (csv.parent / "kappa_by_mesh").glob("*.csv"))
        self.assertEqual(by_mesh, ["kappa-m444.csv", "kappa-m888.csv"])

    def test_export_writes_kappa_against_temperature_at_the_selected_mesh(self):
        import pandas as pd

        self._sweep(STO_300K)
        p3.phono3py_kappa_collect(self.opt, 300.0)
        csv = p3.phono3py_kappa_export(self.opt)
        df = pd.read_csv(csv)
        self.assertEqual(list(df.columns), p3.KAPPA_T_COLUMNS)
        self.assertEqual(list(df["T [K]"]), [200.0, 300.0])
        row = df[df["T [K]"] == 300.0].iloc[0]
        self.assertAlmostEqual(row["k_iso [W/m.K]"], 5.245, places=6)

    def test_export_without_a_selection_is_refused(self):
        self._sweep([5.0, 5.0])
        self.assertIsNone(p3.phono3py_kappa_export(self.opt))

    def test_lbte_exports_its_own_run_at_the_rta_selected_mesh(self):
        import pandas as pd

        self._sweep(STO_300K)
        p3.phono3py_kappa_collect(self.opt, 300.0)
        self._write_kappa([20, 20, 20], {200.0: 8.0, 300.0: 6.0}, mode="lbte")
        csv = p3.phono3py_kappa_export(self.opt, mode="lbte")
        self.assertEqual(csv.name, "kappa_lattice_vs_T_lbte.csv")
        row = pd.read_csv(csv).set_index("T [K]").loc[300.0]
        # the LBTE value, not the RTA one at the same mesh
        self.assertAlmostEqual(row["k_iso [W/m.K]"], 6.0, places=6)

    def test_wigner_exports_the_total_conductivity(self):
        import h5py
        import numpy as np
        import pandas as pd

        temps = np.array([300.0])
        tot = np.zeros((1, 6))
        tot[0, :3] = 7.0
        particle = np.zeros((1, 6))
        particle[0, :3] = 5.0
        with h5py.File(self.phon3 / p3._kappa_filename([8, 8, 8], "wigner"), "w") as f:
            f.create_dataset("temperature", data=temps)
            f.create_dataset("kappa_TOT_RTA", data=tot)
            f.create_dataset("kappa_P_RTA", data=particle)
            f.create_dataset("mesh", data=np.array([8, 8, 8]))
        csv = p3.phono3py_kappa_export(self.opt, mode="wigner")
        self.assertEqual(csv.name, "kappa_lattice_vs_T_wigner.csv")
        self.assertAlmostEqual(pd.read_csv(csv)["k_iso [W/m.K]"].iloc[0], 7.0, places=6)

    def test_a_lone_production_run_is_exported_without_a_selection(self):
        # e.g. a per-structure mesh override, never swept
        self._write_kappa([9, 9, 9], {300.0: 4.0}, mode="lbte")
        self.assertIsNotNone(p3.phono3py_kappa_export(self.opt, mode="lbte"))

    def test_several_production_runs_need_a_named_mesh(self):
        self._write_kappa([8, 8, 8], {300.0: 4.0}, mode="lbte")
        self._write_kappa([12, 12, 12], {300.0: 4.5}, mode="lbte")
        self.assertIsNone(p3.phono3py_kappa_export(self.opt, mode="lbte"))
        self.assertIsNotNone(
            p3.phono3py_kappa_export(self.opt, mesh=[12, 12, 12], mode="lbte")
        )

    def test_collect_ignores_other_treatments(self):
        import pandas as pd

        self._sweep([5.0, 5.0])
        self._write_kappa([8, 8, 8], {200.0: 99.0, 300.0: 99.0}, mode="lbte")
        csv = p3.phono3py_kappa_collect(self.opt, 300.0)
        self.assertEqual(pd.read_csv(csv)["kappa_avg"].max(), 5.0)

    def test_an_unstable_harmonic_spectrum_is_mentioned(self):
        self._sweep([5.0, 5.0])
        (self.phon3 / p3.STABILITY_RECORD).write_text(
            json.dumps({"n_imaginary": 12, "min_freq": -2.8}), encoding="utf-8"
        )
        with mock.patch.object(sys.stdout, "write") as out:
            p3.phono3py_kappa_collect(self.opt, 300.0)
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertIn("imaginary", printed)


# ---------------------------------------------------------------------------
# Submission gates: BORN, nodes, temperature range
# ---------------------------------------------------------------------------


def _patch_gap(value):
    """Patch the band-gap reader where born_status looks it up."""
    gap_value = None if value is None else (value, 0.0, value)
    return mock.patch(
        "gogophono.phonopy_calcs.phonopy_process.vp.get_band_gap_from_dir",
        return_value=gap_value,
    )


class KappaSubmitGateTests(InheritanceFixture):
    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        _write_disp_yaml(self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]))
        for name in ("fc2.hdf5", "fc3.hdf5"):
            (self.phon3 / name).write_text("x", encoding="utf-8")

    def _submit(self, gap=None, resources=None, **kwargs):
        if resources is None:
            resources = p3.hpc.JobResources(12, "1-0", 1)
        with mock.patch.object(
            p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
        ) as write, mock.patch.object(p3.shutil, "copy"), mock.patch.object(
            p3, "_submit_or_dry"
        ), _patch_gap(gap):
            result = p3.phono3py_kappa_submit(
                self.opt, [[7, 7, 7]], resources, **kwargs
            )
        return result, write

    def _config(self, mode="rta"):
        with open(self.phon3 / p3._kappa_config_name(mode)) as handle:
            return json.load(handle)

    def test_a_gapped_material_without_born_is_refused(self):
        result, write = self._submit(gap=3.2)
        self.assertFalse(result)
        write.assert_not_called()

    def test_the_refusal_can_be_overridden(self):
        result, write = self._submit(gap=3.2, allow_no_nac=True)
        self.assertTrue(result)
        write.assert_called_once()

    def test_a_metal_needs_no_born(self):
        result, _ = self._submit(gap=0.0)
        self.assertTrue(result)

    def test_an_unreadable_gap_does_not_block(self):
        result, _ = self._submit(gap=None)
        self.assertTrue(result)

    def test_a_multi_node_request_is_reduced_to_one_node(self):
        # phono3py is one OpenMP process; extra nodes would sit idle
        _, write = self._submit(resources=p3.hpc.JobResources(64, "1-0", 4))
        args = write.call_args[0]
        self.assertEqual(args[2], 64)  # cores
        self.assertEqual(args[4], 1)  # nodes

    def test_auto_resources_become_one_whole_node(self):
        # the default answer to the resource prompt; it used to reach the job
        # script unresolved, as '-N 0 -n 0'
        auto = p3.hpc.JobResources(0, "1-00:00:00", 0, auto=True)
        model = dict(p3.hpc.DEFAULT_RESOURCE_MODEL, cores_per_node=168,
                     default_walltime="3-00:00:00")
        with mock.patch.object(p3.hpc, "_resource_model", return_value=model):
            _, write = self._submit(resources=auto)
        args = write.call_args[0]
        self.assertEqual(args[2], 168)  # cores: the whole node, as threads
        self.assertEqual(args[3], "3-00:00:00")
        self.assertEqual(args[4], 1)  # nodes

    def test_the_job_script_names_its_own_config(self):
        _, write = self._submit(mode="lbte")
        self.assertEqual(
            write.call_args[0][0], "run_phon3_kappa.py " + p3._kappa_config_name("lbte")
        )
        self.assertEqual(self._config("lbte")["output_suffix"], "lbte")

    def test_rta_writes_phono3pys_plain_name(self):
        self._submit()
        self.assertIsNone(self._config()["output_suffix"])

    def test_a_temperature_range_is_passed_through(self):
        self._submit(temperature_range=(0, 1200, 20))
        self.assertEqual(
            self._config()["temperature_args"],
            ["--tmin", "0", "--tmax", "1200", "--tstep", "20"],
        )

    def test_an_invalid_temperature_range_is_refused(self):
        result, write = self._submit(temperature_range=(500, 100, 10))
        self.assertFalse(result)
        write.assert_not_called()


class BornSingleSourceTests(InheritanceFixture):
    def setUp(self):
        super().setUp()
        self.phon3.mkdir()

    def test_a_copy_with_no_source_is_reported_not_hidden(self):
        # phono3py WILL apply NAC from it, so it must not read as "no BORN"
        (self.phon3 / "BORN").write_text(BORN_TEXT, encoding="utf-8")
        with _patch_gap(3.0), mock.patch.object(sys.stdout, "write") as out:
            result = p3.phono3py_inherit_born(self.opt)
        self.assertEqual(result, self.phon3 / "BORN")
        printed = "".join(c.args[0] for c in out.call_args_list)
        self.assertIn("no BORN in", printed)

    def test_generating_born_refreshes_the_phono3py_copy(self):
        from gogophono.phonopy_calcs import phonopy_process as pp

        born_calc = self.phon / "born_calc"
        born_calc.mkdir()
        (born_calc / "vasprun.xml").write_text("x", encoding="utf-8")
        (born_calc / "OUTCAR").write_text("x", encoding="utf-8")
        (self.phon3 / "BORN").write_text("stale", encoding="utf-8")
        with mock.patch.object(
            pp.vp, "check_complete", return_value=0
        ), mock.patch.object(pp.sp, "run", return_value=mock.Mock(stdout=BORN_TEXT)):
            pp.phonopy_born_generate(self.opt)
        self.assertEqual((self.phon / "BORN").read_text(encoding="utf-8"), BORN_TEXT)
        self.assertEqual((self.phon3 / "BORN").read_text(encoding="utf-8"), BORN_TEXT)


# ---------------------------------------------------------------------------
# Imaginary-mode gate on the (expensive) pair-displacement setup
# ---------------------------------------------------------------------------


class StabilityGateTests(InheritanceFixture):
    UNSTABLE = {
        "min_freq": -2.8, "n_imaginary": 310, "n_modes": 9000, "mesh": [20, 20, 20]
    }
    STABLE = {"min_freq": -0.01, "n_imaginary": 0, "n_modes": 9000, "mesh": [20, 20, 20]}

    def _setup(self, stability, **kwargs):
        def _fake_run(cwd, args, action):
            (Path(cwd) / "POSCAR-00001").write_text("x", encoding="utf-8")
            return mock.Mock(stdout="")

        with mock.patch.object(
            p3, "harmonic_stability", return_value=stability
        ), mock.patch.object(
            p3, "_run_phono3py_setup", side_effect=_fake_run
        ) as run, mock.patch.object(
            p3, "_supercell_dim", return_value=self.HARMONIC_DIM
        ), mock.patch.object(
            p3, "harmonic_dim", return_value=self.HARMONIC_DIM
        ), mock.patch.object(p3.vp, "write_incar"), mock.patch.object(
            p3.vp, "write_k_points"
        ):
            result = p3.phono3py_setup(None, self.opt, **kwargs)
        return result, run

    def test_an_unstable_structure_is_refused_before_any_displacements(self):
        result, run = self._setup(self.UNSTABLE)
        self.assertFalse(result)
        run.assert_not_called()

    def test_the_refusal_can_be_overridden(self):
        result, run = self._setup(self.UNSTABLE, allow_unstable=True)
        self.assertTrue(result)
        run.assert_called_once()

    def test_a_stable_structure_goes_ahead_and_is_recorded(self):
        result, _ = self._setup(self.STABLE)
        self.assertTrue(result)
        record = json.loads(
            (self.phon3 / p3.STABILITY_RECORD).read_text(encoding="utf-8")
        )
        self.assertEqual(record["n_imaginary"], 0)

    def test_no_harmonic_force_sets_is_not_fatal(self):
        result, _ = self._setup(None)
        self.assertTrue(result)

    def test_a_check_already_made_is_not_repeated(self):
        # the menu checks before asking anything else and hands the verdict on;
        # None ("could not check") must not trigger a second check either
        for verdict in (self.STABLE, None):
            with mock.patch.object(p3, "harmonic_stability") as check:
                with mock.patch.object(
                    p3, "_run_phono3py_setup",
                    side_effect=lambda cwd, a, b: (
                        (Path(cwd) / "POSCAR-00001").write_text("x", encoding="utf-8"),
                        mock.Mock(stdout=""),
                    )[1],
                ), mock.patch.object(
                    p3, "_supercell_dim", return_value=self.HARMONIC_DIM
                ), mock.patch.object(
                    p3, "harmonic_dim", return_value=self.HARMONIC_DIM
                ), mock.patch.object(p3.vp, "write_incar"), mock.patch.object(
                    p3.vp, "write_k_points"
                ):
                    result = p3.phono3py_setup(None, self.opt, stability_result=verdict)
            self.assertTrue(result)
            check.assert_not_called()

    def test_a_passed_unstable_verdict_still_needs_the_override(self):
        with mock.patch.object(p3, "_run_phono3py_setup") as run:
            result = p3.phono3py_setup(None, self.opt, stability_result=self.UNSTABLE)
        self.assertFalse(result)
        run.assert_not_called()


# ---------------------------------------------------------------------------
# Sweep meshes scaled to the reciprocal lattice
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAVE_YAML and _importable("numpy"), "PyYAML/numpy not installed")
class SweepMeshTests(InheritanceFixture):
    def _primitive(self, a, b, c):
        self.phon3.mkdir(exist_ok=True)
        (self.phon3 / "phono3py_disp.yaml").write_text(
            "primitive_cell:\n  lattice:\n"
            f"  - [ {a}, 0.0, 0.0 ]\n  - [ 0.0, {b}, 0.0 ]\n  - [ 0.0, 0.0, {c} ]\n",
            encoding="utf-8",
        )

    def test_a_cubic_cell_gets_n_n_n(self):
        self._primitive(3.9, 3.9, 3.9)
        self.assertEqual(
            p3.kappa_sweep_meshes(self.opt, [8, 12]), [[8, 8, 8], [12, 12, 12]]
        )

    def test_a_long_axis_gets_proportionally_fewer_points(self):
        # c twice as long -> half the reciprocal length -> half the subdivisions
        self._primitive(4.0, 4.0, 8.0)
        self.assertEqual(p3.kappa_sweep_meshes(self.opt, [12]), [[12, 12, 6]])

    def test_an_unreadable_cell_falls_back_to_n_n_n(self):
        self.assertEqual(p3.kappa_sweep_meshes(self.opt, [10]), [[10, 10, 10]])

    def test_scaled_axes_keep_the_parity_of_n(self):
        # c = 7/4 a: plain rounding gives 12 -> 7 and 11 -> 6, mixing odd and
        # even meshes across the axes; each axis must keep N's parity
        self._primitive(4.0, 4.0, 7.0)
        self.assertEqual(
            p3.kappa_sweep_meshes(self.opt, [12, 11]), [[12, 12, 6], [11, 11, 7]]
        )


class SweepSizesTests(unittest.TestCase):
    def test_the_default_step_keeps_one_parity(self):
        self.assertEqual(p3.sweep_sizes(8, 16), [8, 10, 12, 14, 16])

    def test_an_odd_step_is_refused(self):
        # it would alternate odd and even meshes
        self.assertIsNone(p3.sweep_sizes(8, 28, 3))

    def test_a_reversed_range_is_refused(self):
        self.assertIsNone(p3.sweep_sizes(28, 8, 4))

    def test_parity_rounding_never_drops_below_one_point(self):
        self.assertEqual(p3._round_to_parity(0.2, 3), 1)
        self.assertEqual(p3._round_to_parity(0.2, 4), 2)


# ---------------------------------------------------------------------------
# The job-side runner
# ---------------------------------------------------------------------------


def _load_runner():
    import importlib.util

    path = (
        Path(__file__).resolve().parents[1]
        / "gogophono"
        / "templates"
        / "python_jobs"
        / "run_phon3_kappa.py"
    )
    spec = importlib.util.spec_from_file_location("run_phon3_kappa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class KappaRunnerTests(unittest.TestCase):
    def setUp(self):
        self.runner = _load_runner()

    def test_config_and_threads_are_read_from_the_command_line(self):
        self.assertEqual(
            self.runner.parse_args(["x", "kappa_job_lbte.json", "168"]),
            ("kappa_job_lbte.json", 168),
        )
        # ARCHER passes no core count
        self.assertEqual(
            self.runner.parse_args(["x", "kappa_job_rta.json"]),
            ("kappa_job_rta.json", None),
        )

    def test_threads_fall_back_to_the_scheduler_allocation(self):
        with mock.patch.dict(
            os.environ, {"SLURM_NTASKS_PER_NODE": "128", "SLURM_CPUS_ON_NODE": "256"}
        ):
            # tasks-per-node wins: CPUS_ON_NODE counts hyperthreads on ARCHER2
            self.assertEqual(self.runner.thread_count(None), 128)

    def test_the_runner_matches_the_module_naming(self):
        for mode in ("rta", "lbte", "wigner"):
            self.assertEqual(
                self.runner.kappa_filename([9, 9, 9], p3._kappa_suffix(mode)),
                p3._kappa_filename([9, 9, 9], mode),
            )

    def test_omp_threads_are_handed_to_phono3py(self):
        config = {"primary": ["phono3py"], "mode_args": ["--br"], "output_suffix": None}
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            self.runner.subprocess, "run", return_value=mock.Mock(returncode=1)
        ) as run:
            os.chdir(tmp)
            try:
                self.runner.run_mesh([4, 4, 4], config, {"OMP_NUM_THREADS": "168"})
            finally:
                os.chdir(cwd)
        self.assertEqual(run.call_args.kwargs["env"]["OMP_NUM_THREADS"], "168")

    def test_a_missing_phono3py_load_falls_through_to_the_older_form(self):
        # a module without phono3py-load raises rather than returning an exit
        # code; the runner must move on instead of crashing the array task
        config = {
            "primary": ["phono3py-load", "phono3py_disp.yaml"],
            "fallback": ["phono3py", "--fc2", "--fc3"],
            "mode_args": ["--br"],
            "output_suffix": None,
        }
        cwd = os.getcwd()
        seen = []

        def _run(cmd, env=None, cwd=None):
            seen.append(cmd[0])
            if cmd[0] == "phono3py-load":
                raise FileNotFoundError(cmd[0])
            open(os.path.join(cwd, "kappa-m444.hdf5"), "w").close()
            return mock.Mock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            self.runner.subprocess, "run", side_effect=_run
        ):
            os.chdir(tmp)
            try:
                ok = self.runner.run_mesh([4, 4, 4], config, {})
            finally:
                os.chdir(cwd)
        self.assertTrue(ok)
        self.assertEqual(seen, ["phono3py-load", "phono3py"])

    def _run_in(self, tmp, mesh, config, fake_run):
        """run_mesh in a phono3py folder at tmp with sp.run replaced."""
        cwd = os.getcwd()
        with mock.patch.object(self.runner.subprocess, "run", side_effect=fake_run):
            os.chdir(tmp)
            try:
                return self.runner.run_mesh(mesh, config, {})
            finally:
                os.chdir(cwd)

    def test_a_treatment_is_stored_under_its_name_without_dash_o(self):
        # phono3py v4's '-o' renames phono3py.yaml, not the kappa file, so the
        # runner must not pass it: the plain file is renamed instead, and an RTA
        # result at the same mesh is left alone
        config = {"primary": ["phono3py", "phono3py_disp.yaml"], "mode": "lbte",
                  "mode_args": ["--lbte"], "output_suffix": "lbte"}
        seen = []

        def _run(cmd, env=None, cwd=None):
            seen.append(list(cmd))
            open(os.path.join(cwd, "kappa-m444.hdf5"), "w").close()
            open(os.path.join(cwd, "phono3py.yaml"), "w").close()
            return mock.Mock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "kappa-m444.hdf5").write_text("rta", encoding="utf-8")
            Path(tmp, "fc3.hdf5").write_text("fc3", encoding="utf-8")
            self.assertTrue(self._run_in(tmp, [4, 4, 4], config, _run))
            self.assertTrue(Path(tmp, "kappa-m444.lbte.hdf5").is_file())
            self.assertEqual(
                Path(tmp, "kappa-m444.hdf5").read_text(encoding="utf-8"), "rta"
            )
            # the work folder (and its phono3py.yaml) is gone after a success
            self.assertFalse(Path(tmp, self.runner.WORK_ROOT, "lbte-m444").exists())
        self.assertNotIn("-o", seen[0])

    def test_the_run_sees_the_inputs_in_its_work_folder(self):
        config = {"primary": ["phono3py", "phono3py_disp.yaml"], "mode_args": [],
                  "output_suffix": None}
        found = {}

        def _run(cmd, env=None, cwd=None):
            found["fc3"] = Path(cwd, "fc3.hdf5").read_text(encoding="utf-8")
            open(os.path.join(cwd, "kappa-m444.hdf5"), "w").close()
            return mock.Mock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "fc3.hdf5").write_text("fc3", encoding="utf-8")
            self.assertTrue(self._run_in(tmp, [4, 4, 4], config, _run))
        self.assertEqual(found["fc3"], "fc3")

    def test_an_error_after_a_complete_kappa_file_is_a_success(self):
        # phono3py writes phono3py.yaml after the kappa file; failing there
        # must not throw away the mesh
        config = {"primary": ["phono3py", "phono3py_disp.yaml"], "mode_args": [],
                  "output_suffix": None}

        def _run(cmd, env=None, cwd=None):
            open(os.path.join(cwd, "kappa-m444.hdf5"), "w").close()
            return mock.Mock(returncode=1)

        for complete in (True, False):
            with self.subTest(complete=complete), \
                    tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(self.runner, "kappa_complete",
                                      return_value=complete):
                self.assertEqual(self._run_in(tmp, [4, 4, 4], config, _run), complete)
                self.assertEqual(Path(tmp, "kappa-m444.hdf5").is_file(), complete)
                # a failed mesh keeps its work folder for inspection, minus the
                # part-written kappa file
                work = Path(tmp, self.runner.WORK_ROOT, "rta-m444")
                self.assertEqual(work.is_dir(), not complete)
                self.assertFalse((work / "kappa-m444.hdf5").exists())

    def test_a_fallback_never_takes_the_primary_forms_partial_file(self):
        config = {"primary": ["phono3py-load", "phono3py_disp.yaml"],
                  "fallback": ["phono3py", "--fc2", "--fc3"], "mode_args": [],
                  "output_suffix": None}

        def _run(cmd, env=None, cwd=None):
            if cmd[0] == "phono3py-load":
                open(os.path.join(cwd, "kappa-m444.hdf5"), "w").close()
            return mock.Mock(returncode=1)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(self.runner, "kappa_complete", return_value=False):
            self.assertFalse(self._run_in(tmp, [4, 4, 4], config, _run))
            self.assertFalse(Path(tmp, "kappa-m444.hdf5").exists())

    @unittest.skipUnless(_importable("h5py"), "h5py not installed")
    def test_kappa_complete_reads_the_file(self):
        import h5py

        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp, "good.hdf5")
            with h5py.File(good, "w") as handle:
                handle["temperature"] = [300.0]
                handle["kappa"] = [[1.0] * 6]
            bad = Path(tmp, "bad.hdf5")
            bad.write_bytes(b"\x89HDF\r\n\x1a\n")  # a header and nothing else
            self.assertTrue(self.runner.kappa_complete(str(good)))
            self.assertFalse(self.runner.kappa_complete(str(bad)))


class BatchBornGenerateTests(unittest.TestCase):
    """The batch step builds BORN where the dielectric run finished, and names
    the gapped structures that still have none."""

    def setUp(self):
        from gogophono.workflow import workflow as wf

        self.wf = wf
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.done = self.tmp / "done"
        self.todo = self.tmp / "todo"
        for struct in (self.done, self.todo):
            (struct / "1_structure_optimisation").mkdir(parents=True)
            (struct / p3.PHON_DIR_NAME).mkdir()
        born_calc = self.done / p3.PHON_DIR_NAME / "born_calc"
        born_calc.mkdir()
        (born_calc / "vasprun.xml").write_text("x", encoding="utf-8")

    def _run(self):
        wf = self.wf
        with mock.patch.object(
            wf, "_optimised_structure_dirs", return_value=[self.done, self.todo]
        ), mock.patch.object(
            wf, "find_opt_final", side_effect=lambda s: s / "1_structure_optimisation"
        ), mock.patch.object(
            wf.phonopy_process, "phonopy_born_generate", return_value=Path("BORN")
        ) as generate, mock.patch.object(
            wf.phonopy_process, "born_status", return_value=("missing", 3.2)
        ), mock.patch.object(sys.stdout, "write") as out:
            wf.batch_born_generate(self.tmp)
        printed = "".join(c.args[0] for c in out.call_args_list)
        return generate, printed

    def test_only_finished_dielectric_runs_are_processed(self):
        generate, _ = self._run()
        generate.assert_called_once_with(self.done / "1_structure_optimisation")

    def test_gapped_structures_without_a_run_are_named(self):
        _, printed = self._run()
        self.assertIn("todo", printed)
        self.assertIn("3.200 eV", printed)


# ---------------------------------------------------------------------------
# Batch phono3py (workflow branch A)
# ---------------------------------------------------------------------------


class BatchPhono3pyFixture(unittest.TestCase):
    """Two structures under one parent; each test decides how far each got."""

    def setUp(self):
        from gogophono.workflow import workflow as wf

        self.wf = wf
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.structs = []
        for name in ("alpha", "beta"):
            struct = self.tmp / name
            (struct / "1_structure_optimisation").mkdir(parents=True)
            (struct / p3.PHON_DIR_NAME).mkdir()
            self.structs.append(struct)
        patches = [
            mock.patch.object(
                wf, "_optimised_structure_dirs", return_value=self.structs
            ),
            mock.patch.object(
                wf, "find_opt_final",
                side_effect=lambda s: Path(s) / "1_structure_optimisation",
            ),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def opt(self, struct):
        return struct / "1_structure_optimisation"

    def phon3(self, struct):
        path = struct / p3.PHON3PY_DIR_NAME
        path.mkdir(exist_ok=True)
        return path

    def printed(self, out):
        return "".join(c.args[0] for c in out.call_args_list)


class BatchPhono3pySetupTests(BatchPhono3pyFixture):
    STABLE = {"min_freq": 0.0, "n_imaginary": 0, "n_modes": 9, "mesh": [20, 20, 20]}
    UNSTABLE = {"min_freq": -2.8, "n_imaginary": 5, "n_modes": 9, "mesh": [20, 20, 20]}

    def _run(self, stability_by_name, **kwargs):
        def _check(opt, allow_unstable):
            stab = stability_by_name[opt.parent.name]
            return (stab["n_imaginary"] == 0 or allow_unstable), stab

        with mock.patch.object(
            p3, "check_harmonic_stability", side_effect=_check
        ), mock.patch.object(
            p3, "phono3py_setup", return_value=True
        ) as setup, mock.patch.object(
            p3, "phono3py_forces_submit", return_value=True
        ) as submit, mock.patch.object(sys.stdout, "write") as out:
            self.wf.batch_phono3py_setup(
                self.tmp, p3.hpc.JobResources(12, "1-0", 1), **kwargs
            )
        return setup, submit, self.printed(out)

    def _force_sets(self, *structs):
        for struct in structs:
            (struct / p3.PHON_DIR_NAME / "FORCE_SETS").write_text("x", encoding="utf-8")

    def test_structures_without_harmonic_force_sets_wait(self):
        # the imaginary-mode gate needs FORCE_SETS, so it is required here
        self._force_sets(self.structs[0])
        setup, _, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertEqual(setup.call_count, 1)
        self.assertEqual(setup.call_args[0][1], self.opt(self.structs[0]))

    def test_unstable_structures_are_skipped_and_listed(self):
        self._force_sets(*self.structs)
        setup, submit, printed = self._run(
            {"alpha": self.STABLE, "beta": self.UNSTABLE}
        )
        self.assertEqual(setup.call_count, 1)
        self.assertEqual(submit.call_count, 1)
        self.assertIn("beta", printed.split("dynamically unstable")[1])

    def test_unstable_structures_can_be_included(self):
        self._force_sets(*self.structs)
        setup, _, _ = self._run(
            {"alpha": self.STABLE, "beta": self.UNSTABLE}, allow_unstable=True
        )
        self.assertEqual(setup.call_count, 2)

    def test_the_stability_result_is_not_recomputed(self):
        self._force_sets(self.structs[0])
        setup, _, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertIs(setup.call_args.kwargs["stability_result"], self.STABLE)

    def _set_up(self, struct, record=None, sub_script=False, disp_dir=False):
        phon3 = self.phon3(struct)
        (phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")
        if record is not None:
            (phon3 / p3.FORCES_SUBMIT_RECORD).write_text(
                json.dumps(record), encoding="utf-8"
            )
        if sub_script:
            (phon3 / "phono3py_forces_VASP.sub").write_text("x", encoding="utf-8")
        if disp_dir:
            (phon3 / "disp-00001").mkdir()

    def test_an_existing_submission_is_not_resubmitted(self):
        self._force_sets(*self.structs)
        self._set_up(self.structs[1], record={"submitted": True})
        _, submit, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertEqual(submit.call_count, 1)

    def test_a_setup_that_was_never_submitted_is_redone(self):
        # a dry run (or refused submission) used to be skipped for good as
        # "already set up"
        self._force_sets(*self.structs)
        self._set_up(self.structs[1], record={"submitted": False, "dry_run": True})
        _, submit, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertEqual(submit.call_count, 2)

    def test_a_setup_that_crashed_before_submission_is_redone(self):
        self._force_sets(*self.structs)
        self._set_up(self.structs[1])
        _, submit, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertEqual(submit.call_count, 2)

    def test_output_on_disk_counts_as_submitted(self):
        # runs from before submissions were recorded
        self._force_sets(*self.structs)
        self._set_up(self.structs[1], disp_dir=True)
        _, submit, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertEqual(submit.call_count, 1)

    def test_unrecorded_job_scripts_are_not_doubled_up(self):
        # an old-style submission that may still be queued
        self._force_sets(*self.structs)
        self._set_up(self.structs[1], sub_script=True)
        _, submit, _ = self._run({"alpha": self.STABLE, "beta": self.STABLE})
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(
            p3.forces_submission_state(self.structs[1] / p3.PHON3PY_DIR_NAME),
            "unknown",
        )

    def test_supercell_overrides_reach_the_setup(self):
        self._force_sets(self.structs[0])
        setup, _, _ = self._run(
            {"alpha": self.STABLE, "beta": self.STABLE},
            override_map={"alpha": [1, 1, 2]},
        )
        self.assertEqual(setup.call_args[0][0], [1, 1, 2])


class BatchPhono3pyForceConstantsTests(BatchPhono3pyFixture):
    def test_only_complete_structures_go_through_the_chain(self):
        for struct in self.structs:
            (self.phon3(struct) / "phono3py_disp.yaml").write_text("x", encoding="utf-8")
        # alpha's single points are done; beta's are not
        forces = {"alpha": Path("FORCES_FC3"), "beta": None}
        with mock.patch.object(
            p3, "phono3py_force_sets", side_effect=lambda o: forces[o.parent.name]
        ), mock.patch.object(
            p3, "phono3py_inherit_fc2", return_value=Path("fc2.hdf5")
        ) as fc2, mock.patch.object(
            p3, "phono3py_force_constants", return_value=("fc3", "fc2")
        ) as fc3:
            self.wf.batch_phono3py_force_constants(self.tmp)
        fc2.assert_called_once_with(self.opt(self.structs[0]))
        fc3.assert_called_once_with(self.opt(self.structs[0]))

    def test_structures_with_fc3_are_left_alone(self):
        for struct in self.structs:
            phon3 = self.phon3(struct)
            (phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")
            (phon3 / "fc3.hdf5").write_text("x", encoding="utf-8")
        with mock.patch.object(p3, "phono3py_force_sets") as sets:
            self.wf.batch_phono3py_force_constants(self.tmp)
        sets.assert_not_called()


class BatchKappaSubmitTests(BatchPhono3pyFixture):
    def setUp(self):
        super().setUp()
        for struct in self.structs:
            (self.phon3(struct) / "fc3.hdf5").write_text("x", encoding="utf-8")

    def _run(self, born=("present", None), selection=None, **kwargs):
        with mock.patch.object(
            self.wf.phonopy_process, "born_status", return_value=born
        ), mock.patch.object(
            p3, "kappa_sweep_meshes", side_effect=lambda opt, sizes: [[n] * 3 for n in sizes]
        ), mock.patch.object(
            p3, "read_kappa_selection", return_value=selection
        ), mock.patch.object(
            p3, "phono3py_kappa_submit", return_value=True
        ) as submit, mock.patch.object(sys.stdout, "write") as out:
            self.wf.batch_kappa_submit(
                self.tmp, p3.hpc.JobResources(12, "1-0", 1), **kwargs
            )
        return submit, self.printed(out)

    def test_a_rerun_submits_only_meshes_with_no_result_and_none_queued(self):
        alpha, beta = self.structs
        # alpha: 8^3 finished, 12^3 queued earlier -> nothing left to submit
        (self.phon3(alpha) / p3._kappa_filename([8, 8, 8])).write_text("x")
        p3._record_kappa_meshes(self.phon3(alpha), "rta", [[12, 12, 12]])
        # beta: 8^3 finished only -> just 12^3
        (self.phon3(beta) / p3._kappa_filename([8, 8, 8])).write_text("x")
        submit, text = self._run(sizes=[8, 12])
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(Path(submit.call_args[0][0]).parent, beta)
        self.assertEqual(submit.call_args[0][1], [[12, 12, 12]])
        self.assertIn("left alone): alpha", text)

    def test_a_queued_mesh_of_another_treatment_does_not_count(self):
        alpha, _ = self.structs
        p3._record_kappa_meshes(self.phon3(alpha), "rta", [[20, 20, 20]])
        self.assertEqual(
            p3.kappa_meshes_to_run(self.opt(alpha), [[20, 20, 20]], "lbte"),
            ([[20, 20, 20]], [], []),
        )

    def test_a_sweep_gets_each_structures_scaled_meshes(self):
        submit, _ = self._run(sizes=[8, 12])
        self.assertEqual(submit.call_count, 2)
        self.assertEqual(submit.call_args[0][1], [[8, 8, 8], [12, 12, 12]])

    def test_a_production_run_uses_the_selected_mesh(self):
        submit, _ = self._run(
            selection={"mesh": [20, 20, 20], "converged": True}, mode="lbte"
        )
        self.assertEqual(submit.call_args[0][1], [[20, 20, 20]])
        self.assertEqual(submit.call_args.kwargs["mode"], "lbte")

    def test_a_production_run_without_a_selection_is_listed(self):
        submit, printed = self._run(selection=None, mode="lbte")
        submit.assert_not_called()
        self.assertIn("no converged RTA mesh", printed)

    def test_gapped_structures_without_born_are_skipped_and_listed(self):
        submit, printed = self._run(born=("missing", 3.2), sizes=[8])
        submit.assert_not_called()
        self.assertIn("3.200 eV", printed)

    def test_a_mesh_override_wins(self):
        submit, _ = self._run(sizes=[8], mesh_overrides={"alpha": [9, 9, 4]})
        meshes = [c.args[1] for c in submit.call_args_list]
        self.assertIn([[9, 9, 4]], meshes)
        self.assertIn([[8, 8, 8]], meshes)


class BatchKappaCollectTests(BatchPhono3pyFixture):
    def test_a_summary_row_per_structure(self):
        import csv

        (self.phon3(self.structs[0]) / "kappa-m888.hdf5").write_text("x", encoding="utf-8")
        export = self.tmp / "kappa_lattice_vs_T.csv"
        export.write_text(
            "T [K],k_iso [W/m.K]\n200.0,7.3\n300.0,5.2\n", encoding="utf-8"
        )
        with mock.patch.object(
            p3, "phono3py_kappa_collect", return_value=Path("x.csv")
        ), mock.patch.object(
            p3, "read_kappa_selection",
            return_value={"mesh": [20, 20, 20], "converged": False},
        ), mock.patch.object(
            p3, "phono3py_kappa_export", return_value=export
        ), mock.patch.object(
            self.wf.phonopy_process, "born_status", return_value=("present", None)
        ), mock.patch.object(sys.stdout, "write") as out:
            self.wf.batch_kappa_collect(self.tmp, 300.0)
        with open(self.tmp / "kappa_summary.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        # beta has no kappa files, so only alpha is summarised
        self.assertEqual([r["structure"] for r in rows], ["alpha"])
        self.assertEqual(rows[0]["mesh"], "20x20x20")
        self.assertEqual(float(rows[0]["kappa_iso_300K"]), 5.2)
        self.assertIn("NOT converged", self.printed(out))


class BatchKappaExportTests(BatchPhono3pyFixture):
    def test_only_structures_with_runs_of_that_treatment_are_exported(self):
        import csv

        (self.phon3(self.structs[0]) / "kappa-m888.lbte.hdf5").write_text("x", encoding="utf-8")
        # beta only has an RTA run, which this export does not touch
        (self.phon3(self.structs[1]) / "kappa-m888.hdf5").write_text("x", encoding="utf-8")
        export = self.tmp / "kappa_lattice_vs_T_lbte.csv"
        export.write_text("T [K],k_iso [W/m.K]\n300.0,6.1\n", encoding="utf-8")
        with mock.patch.object(
            p3, "phono3py_kappa_export", return_value=export
        ) as do_export, mock.patch.object(
            p3, "read_kappa_selection",
            return_value={"mesh": [8, 8, 8], "converged": True},
        ), mock.patch.object(
            self.wf.phonopy_process, "born_status", return_value=("present", None)
        ), mock.patch.object(sys.stdout, "write"):
            self.wf.batch_kappa_export(self.tmp, "lbte", 300.0)
        do_export.assert_called_once_with(self.opt(self.structs[0]), mode="lbte")
        with open(self.tmp / "kappa_summary_lbte.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["structure"] for r in rows], ["alpha"])
        self.assertEqual(float(rows[0]["kappa_iso_300K"]), 6.1)


class Phono3pyStatusTests(BatchPhono3pyFixture):
    def test_progress_is_read_from_the_files_left_behind(self):
        from gogophono.workflow import status_report

        struct = self.structs[0]
        phon3 = self.phon3(struct)
        (phon3 / "phono3py_disp.yaml").write_text("x", encoding="utf-8")
        for i in (1, 2):
            (phon3 / f"POSCAR-0000{i}").write_text("x", encoding="utf-8")
        (phon3 / "FORCES_FC3").write_text("x", encoding="utf-8")
        (phon3 / "kappa-m888.hdf5").write_text("x", encoding="utf-8")
        (phon3 / "kappa-m888.lbte.hdf5").write_text("x", encoding="utf-8")
        (phon3 / p3.STABILITY_RECORD).write_text(
            json.dumps({"n_imaginary": 3, "min_freq": -1.5}), encoding="utf-8"
        )
        with mock.patch.object(
            status_report, "find_opt_final", return_value=self.opt(struct)
        ):
            status = status_report.phono3py_status(struct)
        self.assertTrue(status["started"])
        self.assertIn("UNSTABLE", status["stability_text"])
        self.assertIn("2 pair displacement", status["disp_text"])
        self.assertEqual(status["forces_fc3_text"], "DONE")
        self.assertIn("fc3 pending", status["fc_text"])
        self.assertIn("RTA 1", status["kappa_text"])
        self.assertIn("LBTE 1", status["kappa_text"])
        self.assertEqual(status["selection_text"], "pending")

    def test_no_phono3py_folder_reads_as_not_started(self):
        from gogophono.workflow import status_report

        self.assertFalse(status_report.phono3py_status(self.structs[1])["started"])


# ---------------------------------------------------------------------------
# Job arrays larger than the scheduler allows are split into parts
# ---------------------------------------------------------------------------


class ArrayChunkTests(unittest.TestCase):
    def test_a_set_within_the_limit_is_one_array(self):
        self.assertEqual(p3.hpc.array_chunks(220, 1000, 20), [(0, 220, 20)])

    def test_a_large_set_is_split_evenly_with_offsets(self):
        chunks = p3.hpc.array_chunks(2500, 1000, 20)
        self.assertEqual([c[1] for c in chunks], [834, 833, 833])
        self.assertEqual([c[0] for c in chunks], [0, 834, 1667])
        # every task covered exactly once
        self.assertEqual(sum(c[1] for c in chunks), 2500)

    def test_the_concurrency_cap_is_shared_not_multiplied(self):
        chunks = p3.hpc.array_chunks(2500, 1000, 20)
        self.assertTrue(all(c[2] == 6 for c in chunks))
        self.assertLessEqual(sum(c[2] for c in chunks), 20)

    def test_the_cap_never_drops_to_zero(self):
        chunks = p3.hpc.array_chunks(50, 10, 3)
        self.assertTrue(all(c[2] == 1 for c in chunks))

    def test_no_tasks_is_no_arrays(self):
        self.assertEqual(p3.hpc.array_chunks(0, 1000, 20), [])


class MaxArraySizeTests(unittest.TestCase):
    def setUp(self):
        p3.hpc._detected_array_limit.clear()
        self.addCleanup(p3.hpc._detected_array_limit.clear)

    def _with_config(self, config):
        return mock.patch.object(p3.hpc, "get_config", return_value=config)

    def _scheduler_says(self, stdout=None, error=None):
        if error is not None:
            return mock.patch.object(p3.hpc.sp, "run", side_effect=error)
        result = mock.Mock(stdout=stdout)
        return mock.patch.object(p3.hpc.sp, "run", return_value=result)

    def test_the_system_config_wins(self):
        with self._with_config(
            {"type": "SLURM", "hpc": {"max_array_size": 4000}}
        ), self._scheduler_says("MaxArraySize = 50001\n") as run:
            self.assertEqual(p3.hpc.max_array_size(), 4000)
        run.assert_not_called()

    def test_slurm_limit_is_read_from_scontrol(self):
        out = "ClusterName = archer2\nMaxArraySize            = 10001\nMaxJobCount = 1\n"
        with self._with_config({"type": "SLURM", "hpc": {}}), self._scheduler_says(out) as run:
            # an array 1..N must stay below MaxArraySize
            self.assertEqual(p3.hpc.max_array_size(), 10000)
        self.assertEqual(run.call_args.args[0], ["scontrol", "show", "config"])

    def test_sge_limit_is_read_from_qconf(self):
        out = "execd_spool_dir   /var/spool\nmax_aj_tasks                 20000\n"
        with self._with_config({"type": "SGE", "hpc": {}}), self._scheduler_says(out):
            self.assertEqual(p3.hpc.max_array_size(), 20000)

    def test_sge_zero_means_unlimited(self):
        with self._with_config({"type": "SGE", "hpc": {}}), self._scheduler_says(
            "max_aj_tasks 0\n"
        ):
            self.assertEqual(p3.hpc.max_array_size(), sys.maxsize)

    def test_the_answer_is_cached(self):
        with self._with_config({"type": "SLURM", "hpc": {}}), self._scheduler_says(
            "MaxArraySize = 2001\n"
        ) as run:
            p3.hpc.max_array_size()
            p3.hpc.max_array_size()
        run.assert_called_once()

    def test_defaults_follow_the_scheduler_when_it_cannot_be_asked(self):
        with self._scheduler_says(error=FileNotFoundError("scontrol")):
            with self._with_config({"type": "SLURM", "hpc": {}}):
                self.assertEqual(p3.hpc.max_array_size(), 1000)
            with self._with_config({"type": "SGE", "hpc": {}}):
                self.assertEqual(p3.hpc.max_array_size(), 75000)

    def test_unparseable_output_falls_back_to_the_default(self):
        with self._with_config({"type": "SLURM", "hpc": {}}), self._scheduler_says(
            "slurm_load_ctl_conf error: Unable to contact slurm controller\n"
        ):
            self.assertEqual(p3.hpc.max_array_size(), 1000)

    def test_an_unreadable_config_falls_back_to_slurms_default(self):
        with mock.patch.object(
            p3.hpc, "get_config", side_effect=RuntimeError("x")
        ), self._scheduler_says(error=FileNotFoundError("scontrol")):
            self.assertEqual(p3.hpc.max_array_size(), 1000)


class SplitForcesSubmitTests(InheritanceFixture):
    """A pair-displacement set past the array limit goes out as several arrays."""

    N_DISP = 25

    def setUp(self):
        super().setUp()
        self.phon3.mkdir()
        for name in ("INCAR", "POTCAR", "KPOINTS"):
            (self.phon3 / name).write_text("x\n", encoding="utf-8")
        for i in range(1, self.N_DISP + 1):
            (self.phon3 / f"POSCAR-{i:05d}").write_text("x", encoding="utf-8")

    def _submit(self, limit):
        with mock.patch.object(p3.vp, "incar_change"), mock.patch.object(
            p3.vp, "parse_incar", return_value={}
        ), mock.patch.object(
            p3.hpc, "resolve_resources_for_poscar", side_effect=lambda r, p: r
        ), mock.patch.object(
            p3.hpc, "compute_ncore", return_value=4
        ), mock.patch.object(
            p3.hpc, "max_array_size", return_value=limit
        ), mock.patch.object(
            p3.hpc, "write_job_script", return_value="#!/bin/bash\n"
        ) as write, mock.patch.object(p3.shutil, "copy"), mock.patch(
            "gogophono.phonopy_calcs.phonopy_process._submit_or_dry"
        ) as submit:
            ok = p3.phono3py_forces_submit(self.opt)
        return ok, write, submit

    def test_each_part_is_its_own_array_with_an_offset(self):
        ok, write, submit = self._submit(limit=10)
        self.assertTrue(ok)
        job_types = [c.args[0] for c in write.call_args_list]
        self.assertEqual(
            job_types,
            [
                "run_phon_sp.py",
                "run_phon_sp.py --offset=9",
                "run_phon_sp.py --offset=17",
            ],
        )
        self.assertEqual(
            [c.kwargs["array_size"] for c in write.call_args_list], [9, 8, 8]
        )
        self.assertEqual(submit.call_count, 3)
        names = sorted(p.name for p in self.phon3.glob("phono3py_forces_VASP*.sub"))
        self.assertEqual(
            names,
            [
                "phono3py_forces_VASP_part1of3.sub",
                "phono3py_forces_VASP_part2of3.sub",
                "phono3py_forces_VASP_part3of3.sub",
            ],
        )

    def test_within_the_limit_the_single_script_keeps_its_name(self):
        _, write, submit = self._submit(limit=1000)
        self.assertEqual(write.call_count, 1)
        self.assertTrue((self.phon3 / "phono3py_forces_VASP.sub").exists())
        submit.assert_called_once()


def _load_force_runner():
    """Import run_phon_sp.py with the cluster config it reads stubbed out."""
    import importlib.util

    fake_config = types.ModuleType("gogophono.io_menu.config")
    fake_config.config = {
        "software": {"vasp_std": {"executable_cmd": "mpirun -n", "executable_name": "vasp_std"}}
    }
    path = (
        Path(__file__).resolve().parents[1]
        / "gogophono"
        / "templates"
        / "python_jobs"
        / "run_phon_sp.py"
    )
    spec = importlib.util.spec_from_file_location("run_phon_sp", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"gogophono.io_menu.config": fake_config}), \
            mock.patch.object(sys, "argv", ["run_phon_sp.py", "--offset=1000", "168"]):
        spec.loader.exec_module(module)
    return module


class ForceRunnerOffsetTests(unittest.TestCase):
    def setUp(self):
        self.runner = _load_force_runner()

    def test_offset_and_cores_are_both_read(self):
        self.assertEqual(self.runner.parse_args(["x", "--offset=1000", "168"]), (1000, "168"))
        # ARCHER passes no core count; the first part no offset
        self.assertEqual(self.runner.parse_args(["x"]), (0, None))

    def test_the_offset_does_not_leak_into_the_mpi_command(self):
        self.assertEqual(self.runner.RunVASP, "mpirun -n 168 vasp_std")


if __name__ == "__main__":
    unittest.main()
