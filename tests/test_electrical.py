"""Tests for the electrical property calculations (gogophono.tensors.electrical).

VASP, amset and the scheduler are mocked: these check the inputs each run is
given, the order amset reads the runs in, the dielectric mesh choice and the
AMSET settings file (including the POP frequency flag). Where the SrTiO3
reference run is present its OUTCARs are read for real.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import hpc_scripts as hpc
from gogophono.tensors import electrical
from gogophono.tools import vasp_parse as vp

from tests.test_vasp_tensors import DIELECTRIC_OUTCAR, ELASTIC_OUTCAR, REFERENCE

DONE = "\n General timing and accounting informations for this job:\n Voluntary context switches: 1\n"
RES = hpc.JobResources(12, "1-0", 1)


def _write(path, text="stub"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _fake_write_incar(path, cutoff, name, stage, cores=12, nodes=1):
    # the template route is tested elsewhere; a phonon-like static INCAR
    path.with_name(name).write_text(
        f"ENCUT={cutoff}\nIBRION=-1\nNSW=0\nISMEAR=0\nNCORE={cores}\n"
    )


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.struct = self.tmp / "STO"
        self.opt = self.struct / "1_structure_optimisation"
        _write(self.opt / "POSCAR.Opt", "Sr Ti O\n")
        _write(self.opt / "INCAR", "ENCUT=520\n")
        _write(self.opt / "KPOINTS", "auto\n0\nGamma\n6 6 6\n0 0 0\n")
        # largest ENMAX 400 -> elastic floor 520
        _write(
            self.opt / "POTCAR",
            "   ENMAX  =  400.000; ENMIN  =  300.000 eV\n",
        )
        templates = self.tmp / "pkg" / "templates" / "python_jobs"
        for name in ("run_single.py", "run_phon_sp.py", "run_phon_born.py"):
            _write(templates / name)
        self.submitted = []
        patches = [
            mock.patch.object(electrical, "files", lambda pkg: self.tmp / "pkg"),
            mock.patch.object(electrical.vp, "write_incar", _fake_write_incar),
            mock.patch.object(
                electrical.hpc, "resolve_resources_for_poscar", lambda r, p, *a: r
            ),
            mock.patch.object(
                electrical.hpc, "write_job_script", lambda *a, **k: "#!/bin/bash\n"
            ),
            mock.patch.object(
                electrical.pp, "_submit_or_dry",
                lambda path, dry: self.submitted.append(Path(path)) or True,
            ),
            # plain 'amset': never this machine's saved or found install
            mock.patch.object(electrical.amset_cli, "_saved_name", lambda: None),
            mock.patch.object(electrical.amset_cli, "detect", lambda verbose=False: None),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    @property
    def elec(self):
        return self.struct / electrical.ELEC_DIR_NAME


class ElasticTests(_Case):
    def test_elastic_run_inputs(self):
        self.assertTrue(electrical.elastic_submit(self.opt, RES, dry_run=True))
        folder = self.elec / "elastic"
        incar = vp.parse_incar(folder / "INCAR")
        self.assertEqual(str(incar["IBRION"]), "6")
        self.assertEqual(str(incar["ISIF"]), "3")
        self.assertEqual(str(incar["NFREE"]), "2")
        self.assertEqual(str(incar["NSW"]), "1")
        self.assertEqual((folder / "KPOINTS").read_text(), (self.opt / "KPOINTS").read_text())
        self.assertEqual(self.submitted, [folder / electrical.ELASTIC_SUB])

    def test_encut_raised_for_stress(self):
        _write(self.opt / "INCAR", "ENCUT=450\n")
        electrical.elastic_submit(self.opt, RES, dry_run=True)
        incar = vp.parse_incar(self.elec / "elastic" / "INCAR")
        self.assertEqual(float(incar["ENCUT"]), 520.0)

    def test_collect_reads_total_tensor(self):
        folder = self.elec / "elastic"
        _write(folder / "OUTCAR", ELASTIC_OUTCAR + DONE)
        _write(folder / "POSCAR", "not a real cell\n")
        total = electrical.elastic_collect(self.opt)
        self.assertIsNotNone(total)
        self.assertTrue(
            (self.struct / "analysis" / "electrical" / "elastic_tensor.csv").is_file()
        )

    def test_collect_refuses_unfinished_run(self):
        _write(self.elec / "elastic" / "OUTCAR", ELASTIC_OUTCAR)
        self.assertIsNone(electrical.elastic_collect(self.opt))


class DeformationTests(_Case):
    def _fake_amset(self, calls):
        def run(args, cwd=None, **kw):
            calls.append((list(args), Path(cwd)))
            if args[1:3] == ["deform", "create"]:
                for n in (1, 2, 3):
                    _write(Path(cwd) / f"POSCAR-{n:02d}")
            elif args[1:3] == ["deform", "read"]:
                _write(Path(cwd) / "deformation.h5")
            return mock.Mock(stdout="ok", stderr="")
        return run

    def test_submit_adds_bulk_and_static_core_level_runs(self):
        calls, arrays = [], []
        with mock.patch.object(electrical.sp, "run", self._fake_amset(calls)), \
                mock.patch.object(
                    electrical.pp, "_submit_array_jobs",
                    lambda folder, script, name, stem, res, n, cap, dry: arrays.append(n) or [1],
                ):
            self.assertTrue(electrical.deformation_submit(self.opt, RES, dry_run=True))
        folder = self.elec / "deformation"
        self.assertEqual(calls[0][0][:5], ["amset", "deform", "create", "-f", "POSCAR"])
        self.assertIn("-s", calls[0][0])
        # amset writes only the strained cells; the bulk is added as 00
        self.assertEqual((folder / "POSCAR-00").read_text(), (folder / "POSCAR").read_text())
        self.assertEqual(arrays, [4])
        incar = vp.parse_incar(folder / "INCAR")
        self.assertEqual(str(incar["ICORELEVEL"]), "1")
        self.assertEqual(str(incar["IBRION"]), "-1")
        self.assertEqual(str(incar["NSW"]), "0")

    def test_missing_amset_is_reported(self):
        def missing(*a, **k):
            raise FileNotFoundError
        with mock.patch.object(electrical.sp, "run", missing):
            self.assertFalse(electrical.deformation_submit(self.opt, RES, dry_run=True))

    def test_read_puts_bulk_first(self):
        folder = self.elec / "deformation"
        for n in ("00", "01", "02", "03"):
            _write(folder / f"POSCAR-{n}")
            _write(folder / f"disp-{n}" / "OUTCAR", DONE)
        calls = []
        with mock.patch.object(electrical.sp, "run", self._fake_amset(calls)):
            h5 = electrical.deformation_collect(self.opt)
        self.assertEqual(h5, folder / "deformation.h5")
        args = calls[0][0]
        self.assertEqual(args[-4:], ["disp-00", "disp-01", "disp-02", "disp-03"])
        self.assertEqual(electrical.property_states(self.struct)["deformation"], "complete")

    def test_read_waits_for_unfinished_runs(self):
        folder = self.elec / "deformation"
        for n in ("00", "01"):
            _write(folder / f"POSCAR-{n}")
        _write(folder / "disp-00" / "OUTCAR", DONE)
        _write(folder / "disp-01" / "OUTCAR", "running")
        with mock.patch.object(electrical.sp, "run") as run:
            self.assertIsNone(electrical.deformation_collect(self.opt))
            run.assert_not_called()


class DielectricTests(_Case):
    def setUp(self):
        super().setUp()
        self.born = self.struct / "2_phonopy_calcs" / "born_calc"
        _write(self.born / "INCAR", "LEPSILON=.TRUE.\nIBRION=8\n")
        _write(self.born / "POSCAR")
        _write(self.born / "POTCAR")
        _write(self.born / "KPOINTS", "auto\n0\nGamma\n6  6  6\n0 0 0\n")
        p = mock.patch.object(electrical.pp, "born_status", lambda opt: ("present", None))
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(electrical.vp, "get_band_gap_from_dir", lambda d: (1.6, 0, 1.6))
        p.start()
        self.addCleanup(p.stop)

    def test_meshes_are_multiples_of_the_born_run(self):
        self.assertTrue(electrical.dielectric_submit(self.opt, RES, dry_run=True))
        base = self.elec / "dielectric"
        self.assertEqual(sorted(d.name for d in base.iterdir()), ["k_12x12x12", "k_18x18x18"])
        lines = (base / "k_18x18x18" / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[2], "Gamma")
        self.assertEqual(lines[3].split(), ["18", "18", "18"])
        self.assertEqual(
            (base / "k_12x12x12" / "INCAR").read_text(), (self.born / "INCAR").read_text()
        )

    def test_finished_mesh_is_left_alone(self):
        _write(self.elec / "dielectric" / "k_12x12x12" / "OUTCAR", DONE)
        electrical.dielectric_submit(self.opt, RES, dry_run=True)
        self.assertEqual(
            [p.parent.name for p in self.submitted], ["k_18x18x18"]
        )

    def test_needs_the_born_run(self):
        shutil.rmtree(self.born)
        self.assertFalse(electrical.dielectric_submit(self.opt, RES, dry_run=True))

    def test_metal_is_skipped(self):
        with mock.patch.object(electrical.pp, "born_status", lambda opt: ("metal", 0.0)):
            self.assertFalse(electrical.dielectric_submit(self.opt, RES, dry_run=True))


def _point(label, mesh, static):
    eye = [[static if i == j else 0.0 for j in range(3)] for i in range(3)]
    inf = [[6.6 if i == j else 0.0 for j in range(3)] for i in range(3)]
    return {"label": label, "mesh": mesh, "folder": Path("."),
            "tensors": {"epsilon_inf": inf, "epsilon_static": eye}}


class ChooseDielectricTests(unittest.TestCase):
    def test_sto_like_numbers_pick_the_middle_mesh(self):
        # 6^3: 287, 12^3: 351.95, 18^3: 352.10 (the reference run)
        points = [
            _point("BORN run", [6, 6, 6], 287.35),
            _point("k_12x12x12", [12, 12, 12], 351.95),
            _point("k_18x18x18", [18, 18, 18], 352.10),
        ]
        chosen, converged, changes = electrical.choose_dielectric(points)
        self.assertTrue(converged)
        self.assertEqual(chosen["label"], "k_12x12x12")
        self.assertGreater(changes[0], 0.15)

    def test_unconverged_uses_densest(self):
        points = [_point("a", [6, 6, 6], 200.0), _point("b", [12, 12, 12], 300.0)]
        chosen, converged, _ = electrical.choose_dielectric(points)
        self.assertFalse(converged)
        self.assertEqual(chosen["label"], "b")


class AmsetSettingsTests(_Case):
    def _finished_runs(self):
        _write(self.elec / "elastic" / "OUTCAR", ELASTIC_OUTCAR + DONE)
        born = self.struct / "2_phonopy_calcs" / "born_calc"
        _write(born / "OUTCAR", DIELECTRIC_OUTCAR + DONE)
        _write(born / "KPOINTS", "auto\n0\nGamma\n6 6 6\n0 0 0\n")
        _write(self.elec / "deformation" / "deformation.h5")

    def test_pop_frequency_flagged_when_missing(self):
        self._finished_runs()
        path = electrical.write_amset_settings(self.opt)
        text = path.read_text()
        self.assertIn("elastic_constant:", text)
        self.assertIn("static_dielectric:", text)
        self.assertIn("deformation_potential:", text)
        self.assertIn("# pop_frequency: NOT SET - comes from the phonons", text)
        self.assertIn("convergence unchecked", text)

    def test_pop_frequency_picked_up_from_phonons(self):
        self._finished_runs()
        _write(
            self.struct / "analysis" / "phonons" / "pop_frequency.yaml",
            "pop_frequency: 3.4100\npop_frequency_ir_weighted: 4.0\n",
        )
        text = electrical.write_amset_settings(self.opt).read_text()
        self.assertIn("pop_frequency: 3.4100", text)
        self.assertNotIn("NOT SET - needs the PHONON", text)


class BatchTests(_Case):
    def test_dielectric_waits_for_born_and_others_run(self):
        from gogophono.workflow import workflow

        called = []
        fake = {
            p: (lambda prop: lambda opt, res, dry: called.append(prop) or True)(p)
            for p in electrical.PROPERTIES
        }
        # no phonons here: included on purpose, as when asked in the menu
        with mock.patch.dict(workflow.ELECTRICAL_SUBMIT, fake):
            workflow.batch_electrical_submit(
                self.tmp, RES, dry_run=True, allow_unchecked=True
            )
        # the HSE06 gap only on request
        self.assertEqual(called, ["wavefunction", "elastic", "deformation"])

    def test_finished_property_is_skipped(self):
        from gogophono.workflow import workflow

        _write(self.elec / "elastic" / "OUTCAR", DONE)
        called = []
        fake = {
            p: (lambda prop: lambda opt, res, dry: called.append(prop) or True)(p)
            for p in electrical.PROPERTIES
        }
        with mock.patch.dict(workflow.ELECTRICAL_SUBMIT, fake):
            workflow.batch_electrical_submit(
                self.tmp, RES, dry_run=True, properties=("elastic",)
            )
        self.assertEqual(called, [])

    def test_collect_counts_a_zero_piezo_tensor_as_complete(self):
        # a centrosymmetric material has no piezoelectric_constant on purpose;
        # the summary must not call its Branch B incomplete for that
        import csv

        from gogophono.transport import amset_runs
        from gogophono.workflow import workflow

        _write(self.elec / "wavefunction" / "vasprun.xml")
        settings = {key: 1.0 for key in amset_runs.REQUIRED}
        missing = {"piezoelectric_constant": "zero (centrosymmetric) - omitted"}
        states = dict.fromkeys(electrical.PROPERTIES, "none")
        with mock.patch.object(
            electrical, "amset_settings", lambda opt: (settings, missing, [])
        ), mock.patch.object(
            electrical, "property_states", lambda d: states
        ), mock.patch.object(
            electrical, "write_amset_settings", lambda opt: None
        ), mock.patch.object(electrical, "dielectric_points", lambda opt: []):
            workflow.batch_electrical_collect(self.tmp)
        with open(self.tmp / "batch_electrical_summary.csv", newline="") as handle:
            (row,) = list(csv.DictReader(handle))
        self.assertEqual(row["piezoelectric_constant"], "zero (omitted)")
        self.assertEqual(row["bandgap"], "missing")  # optional for AMSET
        self.assertEqual(row["amset_inputs_complete"], "yes")


AMSET_STATS_INDIRECT = """Band structure information
Indirect band gap: 2.902 eV
Direct band gap: 3.293 eV
"""


class BandStructureSubmitTests(_Case):
    def test_dense_run_is_three_times_the_mesh_and_writes_wavecar(self):
        self.assertTrue(electrical.wavefunction_submit(self.opt, RES, dry_run=True))
        folder = self.elec / "wavefunction"
        lines = (folder / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[2], "Gamma")
        self.assertEqual(lines[3].split(), ["18", "18", "18"])
        incar = vp.parse_incar(folder / "INCAR")
        self.assertEqual(incar["LWAVE"], ".TRUE.")
        self.assertEqual(str(incar["NSW"]), "0")
        self.assertEqual(self.submitted, [folder / electrical.WAVEFUNCTION_SUB])

    def test_hybrid_run_is_hse06_without_u(self):
        _write(self.opt / "KPOINTS", "auto\n0\nMonkhorst-Pack\n6 6 6\n0 0 0\n")
        with mock.patch.object(
            electrical.vp, "write_incar",
            lambda path, cutoff, name, stage, cores=12, nodes=1: path.with_name(name).write_text(
                f"ENCUT={cutoff}\nGGA=PS\nLDAU=.TRUE.\nMETAGGA=SCAN\n"
            ),
        ):
            self.assertTrue(electrical.hybrid_gap_submit(self.opt, RES, dry_run=True))
        folder = self.elec / "hybrid_gap"
        incar = vp.parse_incar(folder / "INCAR")
        self.assertEqual(incar["LHFCALC"], ".TRUE.")
        self.assertEqual(incar["GGA"], "PE")
        self.assertEqual(float(incar["HFSCREEN"]), 0.2)
        self.assertEqual(incar["LDAU"], ".FALSE.")
        self.assertNotIn("METAGGA", incar)
        lines = (folder / "KPOINTS").read_text().splitlines()
        self.assertEqual(lines[2], "Gamma")
        self.assertEqual(lines[3].split(), ["6", "6", "6"])


class BandStatsTests(unittest.TestCase):
    def test_indirect_gap_is_the_fundamental_one(self):
        stats = electrical.parse_band_stats(AMSET_STATS_INDIRECT)
        self.assertEqual(stats["gap"], 2.902)
        self.assertEqual(stats["direct_gap"], 3.293)
        self.assertTrue(stats["indirect"])

    def test_direct_only(self):
        stats = electrical.parse_band_stats("Direct band gap: 1.200 eV\n")
        self.assertEqual(stats["gap"], 1.2)
        self.assertFalse(stats["indirect"])

    def test_metal(self):
        stats = electrical.parse_band_stats(
            "System is metallic, cannot not print band stats\n"
        )
        self.assertTrue(stats["metal"])

    @unittest.skipUnless(REFERENCE.is_dir(), "SrTiO3 reference run not present")
    def test_reference_amset_output(self):
        # the user's own `amset plot band --stats` output for the two runs
        hybrid = (REFERENCE / "1_WFN/Hybrid_band_gap/band_gap.txt").read_text(
            encoding="utf-8", errors="replace"
        )
        pbesol = (REFERENCE / "1_WFN/PBESol_high_K/band_gap.txt").read_text(
            encoding="utf-8", errors="replace"
        )
        self.assertEqual(electrical.parse_band_stats(hybrid)["gap"], 2.902)
        self.assertEqual(electrical.parse_band_stats(pbesol)["gap"], 1.645)


def _vasprun_done(folder, eigenval=None):
    _write(folder / "OUTCAR", DONE)
    _write(folder / "vasprun.xml", "<modeling/>")
    _write(folder / "KPOINTS", "auto\n0\nGamma\n6 6 6\n0 0 0\n")
    if eigenval:
        _write(folder / "EIGENVAL", eigenval)


class BandGapCollectTests(_Case):
    def _amset(self, outputs, calls):
        def run(args, cwd=None, **kw):
            calls.append(list(args))
            if args[1] == "wave":
                _write(Path(cwd) / "wavefunction.h5")
                return mock.Mock(stdout="Writing coefficients to wavefunction.h5")
            return mock.Mock(stdout=outputs[Path(cwd).name], stderr="")
        return run

    def test_hybrid_gap_becomes_amset_bandgap(self):
        _vasprun_done(self.elec / "wavefunction")
        _vasprun_done(self.elec / "hybrid_gap")
        _write(self.elec / "wavefunction" / "WAVECAR")
        outputs = {
            "wavefunction": "Indirect band gap: 1.645 eV\nDirect band gap: 1.948 eV\n",
            "hybrid_gap": AMSET_STATS_INDIRECT,
        }
        calls = []
        with mock.patch.object(electrical.sp, "run", self._amset(outputs, calls)):
            gaps = electrical.collect_band_gaps(self.opt)
            h5 = electrical.wavefunction_collect(self.opt)
        self.assertEqual(gaps["hybrid_gap"]["gap"], 2.902)
        self.assertIn("--stats", calls[0])
        self.assertEqual(calls[-1], ["amset", "wave"])
        self.assertTrue(h5.is_file())

        text = electrical.write_amset_settings(self.opt).read_text()
        self.assertIn("bandgap: 2.902", text)
        self.assertIn("wavefunction_coefficients:", text)
        # bandgap leads, as in the reference settings.yaml
        self.assertLess(text.index("bandgap:"), text.index("wavefunction_coefficients:"))

    def test_without_amset_the_mesh_gap_is_used_and_marked(self):
        _vasprun_done(self.elec / "hybrid_gap")

        def missing(*a, **k):
            raise FileNotFoundError

        with mock.patch.object(electrical.sp, "run", missing), mock.patch.object(
            electrical.vp, "get_band_gap", lambda path: (3.47, 1.46, 4.93)
        ):
            gaps = electrical.collect_band_gaps(self.opt)
        self.assertEqual(gaps["hybrid_gap"]["gap"], 3.47)
        self.assertEqual(gaps["hybrid_gap"]["source"], electrical.MESH_GAP_NOTE)
        text = electrical.write_amset_settings(self.opt).read_text()
        self.assertIn("bandgap: 3.470", text)
        self.assertIn("read from the k-mesh", text)

    def test_no_hybrid_leaves_bandgap_unset_with_reason(self):
        text = electrical.write_amset_settings(self.opt).read_text()
        self.assertIn("# bandgap: NOT SET - no hybrid (HSE06) gap yet", text)

    def test_wave_needs_the_wavecar(self):
        _vasprun_done(self.elec / "wavefunction")
        with mock.patch.object(electrical.sp, "run") as run:
            self.assertIsNone(electrical.wavefunction_collect(self.opt))
            run.assert_not_called()


class CleanupKeepsWavecarTests(unittest.TestCase):
    def test_wavecar_kept_until_wavefunction_h5(self):
        from gogophono.tools import housekeeping

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        wave = _write(tmp / "STO" / "3_electrical_calcs" / "wavefunction" / "WAVECAR")
        other = _write(tmp / "STO" / "3_electrical_calcs" / "elastic" / "WAVECAR")
        paths, _ = housekeeping.find_removable(tmp)
        self.assertEqual(paths, [other])
        _write(wave.parent / "wavefunction.h5")
        paths, _ = housekeeping.find_removable(tmp)
        self.assertEqual(sorted(paths), sorted([wave, other]))


class ElasticFrameTests(unittest.TestCase):
    def test_cubic_tensor_unchanged_by_90_degree_rotation(self):
        import numpy as np
        from gogophono.tools import tensor_frames

        c = np.zeros((6, 6))
        c[:3, :3] = 107.06
        np.fill_diagonal(c[:3, :3], 368.67)
        c[3, 3] = c[4, 4] = c[5, 5] = 109.67
        rz = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        np.testing.assert_allclose(tensor_frames.rotate_elastic_voigt(c, rz), c, atol=1e-8)

    def test_shear_entries_follow_the_axes(self):
        import numpy as np
        from gogophono.tools import tensor_frames

        c = np.diag([300.0, 200.0, 100.0, 40.0, 50.0, 60.0])
        rz = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # x -> y, y -> -x
        r = tensor_frames.rotate_elastic_voigt(c, rz)
        np.testing.assert_allclose(np.diag(r), [200, 300, 100, 50, 40, 60], atol=1e-8)


@unittest.skipUnless(REFERENCE.is_dir(), "SrTiO3 reference run not present")
class SrTiO3ReferenceTests(unittest.TestCase):
    """The reference's own dielectric runs: 6^3, 12^3, 18^3 -> pick 12^3."""

    def test_reference_meshes_pick_what_the_manual_run_used(self):
        from gogophono.tensors import vasp_tensors as vt

        points = []
        for n, mesh in ((1, 6), (2, 12), (3, 18)):
            points.append({
                "label": f"k{mesh}", "mesh": [mesh] * 3,
                "folder": REFERENCE / f"4_Dielectric/{n}",
                "tensors": vt.read_dielectric(REFERENCE / f"4_Dielectric/{n}/OUTCAR"),
            })
        chosen, converged, _ = electrical.choose_dielectric(points)
        self.assertTrue(converged)
        self.assertEqual(chosen["label"], "k12")
        settings, _ = vt.amset_material_settings(
            chosen["tensors"], vt.read_elastic(REFERENCE / "3_Elastic/OUTCAR")
        )
        self.assertAlmostEqual(settings["static_dielectric"][0][0], 351.950287, places=3)
        self.assertAlmostEqual(settings["elastic_constant"][0][0], 368.669067, places=3)


if __name__ == "__main__":
    unittest.main()
