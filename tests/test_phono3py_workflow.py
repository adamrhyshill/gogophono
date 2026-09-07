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
        # the harmonic KPOINTS was the unit-cell mesh divided by 3 3 3, so a
        # 2 2 2 fc3 supercell needs (2*3)/2 = 3 along each axis
        _, write_k = self._run_setup([2, 2, 2])
        self.assertTrue(write_k.called)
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
        ), mock.patch.object(
            p3, "_submit_or_dry"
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

    def test_v3_gets_the_sym_fc_flag(self):
        # no 'phono3py-init' on PATH means v3, which needs the flag
        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(p3.sp, "run") as run:
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        self.assertIn("--sym-fc", run.call_args[0][0])

    def test_v4_omits_the_sym_fc_flag(self):
        with mock.patch.object(p3.shutil, "which", return_value="/usr/bin/x"):
            with mock.patch.object(p3.sp, "run") as run:
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        self.assertNotIn("--sym-fc", run.call_args[0][0])

    def test_a_rejected_sym_fc_is_retried_without_it(self):
        # a v4 phono3py reached through a wrong seed guess: it rejects the flag,
        # and the retry (and every later call) must drop it rather than fail
        attempts = []

        def _run(cmd, **kwargs):
            attempts.append(list(cmd))
            if "--sym-fc" in cmd:
                raise p3.sp.CalledProcessError(
                    2, cmd, output="", stderr="unrecognized arguments: --sym-fc"
                )
            return mock.Mock(stdout="")

        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(p3.sp, "run", side_effect=_run):
                result = p3._run_phono3py_fc("cwd", "write fc3.hdf5")
                self.assertIsNotNone(result)
                # the correction sticks, so the next call goes straight through
                p3._run_phono3py_fc("cwd", "write fc3.hdf5")
        self.assertEqual(len(attempts), 3)
        self.assertIn("--sym-fc", attempts[0])
        self.assertNotIn("--sym-fc", attempts[1])
        self.assertNotIn("--sym-fc", attempts[2])

    def test_an_unrelated_failure_is_not_retried(self):
        # a real phono3py error must be reported once, not masked by a retry
        def _run(cmd, **kwargs):
            raise p3.sp.CalledProcessError(
                1, cmd, output="", stderr="displacement count mismatch"
            )

        with mock.patch.object(p3.shutil, "which", return_value=None):
            with mock.patch.object(p3.sp, "run", side_effect=_run) as run:
                self.assertIsNone(p3._run_phono3py_fc("cwd", "write fc3.hdf5"))
        self.assertEqual(run.call_count, 1)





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

    def _config(self):
        with open(self.phon3 / "kappa_job.json") as handle:
            return json.load(handle)

    def test_the_array_has_one_task_per_mesh(self):
        write, submit = self._submit([[7, 7, 7], [9, 9, 9], [11, 11, 11]])
        self.assertEqual(write.call_args.kwargs["array_size"], 3)
        self.assertEqual(
            write.call_args.kwargs["array_throttle"], p3.KAPPA_ARRAY_MAX_CONCURRENT
        )
        submit.assert_called_once()

    def test_the_job_config_carries_the_meshes_and_mode(self):
        self._submit([[7, 7, 7], [9, 9, 9]])
        config = self._config()
        self.assertEqual(config["meshes"], [[7, 7, 7], [9, 9, 9]])
        self.assertEqual(config["mode_args"], ["--br"])
        self.assertEqual(config["primary"], ["phono3py", "phono3py_disp.yaml"])

    @unittest.skipUnless(HAVE_YAML, "PyYAML not installed")
    def test_the_v3_fallback_states_the_supercell(self):
        # a v3 phono3py that will not take the yaml alone needs -c and --dim
        self._submit([[7, 7, 7]])
        fallback = self._config()["fallback"]
        self.assertIn("--dim=2 2 2", fallback)
        self.assertIn("-c", fallback)
        self.assertIn("POSCAR", fallback)

    def test_lbte_mode_is_passed_through(self):
        self._submit([[7, 7, 7]], mode="lbte")
        self.assertEqual(self._config()["mode_args"], ["--lbte"])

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
        (self.phon / "BORN").write_text("born-data", encoding="utf-8")
        with self._gap(2.5):
            result = p3.phono3py_inherit_born(self.opt)
        self.assertEqual(result, self.phon3 / "BORN")
        self.assertEqual(
            (self.phon3 / "BORN").read_text(encoding="utf-8"), "born-data"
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
        (self.phon / "BORN").write_text("born-data", encoding="utf-8")
        self.assertIsNone(p3.phono3py_inherit_born(self.opt))

    def test_setup_carries_born_across(self):
        (self.phon / "BORN").write_text("born-data", encoding="utf-8")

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
            (self.phon3 / "BORN").read_text(encoding="utf-8"), "born-data"
        )

    def test_kappa_submit_refreshes_born_before_submitting(self):
        # the BORN file is often produced after the displacements were set up, so
        # the submission is the last chance to pick it up
        _write_disp_yaml(self.phon3 / "phono3py_disp.yaml", _diag([2, 2, 2]))
        for name in ("fc2.hdf5", "fc3.hdf5"):
            (self.phon3 / name).write_text("x", encoding="utf-8")
        (self.phon / "BORN").write_text("born-data", encoding="utf-8")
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
            (self.phon3 / "BORN").read_text(encoding="utf-8"), "born-data"
        )


if __name__ == "__main__":
    unittest.main()
