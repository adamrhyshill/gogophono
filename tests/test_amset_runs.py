"""Tests for the AMSET transport runs (gogophono.transport.amset_runs).

AMSET and the scheduler are mocked, except in the driver tests, which run
run_amset.py against a stand-in 'amset' script. Where the SrTiO3 reference run
is present, its convergence runs are read for real: the factor choice must
come out as 20, the factor chosen there by hand.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import hpc_scripts as hpc
from gogophono.tensors import electrical
from gogophono.tools import submission
from gogophono.transport import amset_runs as ar

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "gogophono/examples/full_manual_example/phonopy_workflow/phonopy_workflow"
    / "STO/4_Amset_calc_stage/1_convergence"
)
DRIVER = Path(ar.__file__).resolve().parents[1] / "templates" / "python_jobs" / ar.DRIVER
RES = hpc.JobResources(64, "1-0", 1)

MATERIAL = {
    "bandgap": 2.902,
    "wavefunction_coefficients": "/abs/wavefunction.h5",
    "deformation_potential": "/abs/deformation.h5",
    "elastic_constant": [[368.7, 107.1, 107.1, 0, 0, 0]] * 6,
    "static_dielectric": [[351.95, 0, 0], [0, 351.95, 0], [0, 0, 351.95]],
    "high_frequency_dielectric": [[6.66, 0, 0], [0, 6.66, 0], [0, 0, 6.66]],
    "piezoelectric_constant": [[0.0] * 6] * 3,
    "pop_frequency": 4.83,
}


def _tensor(value):
    return [[value, 0.0, 0.0], [0.0, value, 0.0], [0.0, 0.0, value]]


def write_transport(run_dir, doping, temperatures, sigma, seebeck, kappa=1.0,
                    mesh="20x20x20"):
    """A transport json in AMSET's layout: [doping][temperature][3][3]."""
    n_t = len(temperatures)

    def block(values):
        return [[_tensor(v) for v in values] for _ in doping]

    data = {
        "doping": list(doping),
        "temperatures": list(temperatures),
        "fermi_levels": [[4.5] * n_t for _ in doping],
        "conductivity": block([sigma] * n_t),
        "seebeck": block([seebeck] * n_t),
        "electronic_thermal_conductivity": block([kappa] * n_t),
        "mobility": {"overall": block([10.0] * n_t), "POP": block([12.0] * n_t)},
    }
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    path = Path(run_dir) / f"transport_{mesh}.json"
    path.write_text(json.dumps(data))
    return path


class GridTests(unittest.TestCase):
    def test_reference_grids(self):
        self.assertEqual(ar.grid_values(*ar.PROD_GRID.temperatures)[:3], [200, 220, 240])
        self.assertEqual(len(ar.grid_values(*ar.PROD_GRID.temperatures)), 41)
        concentrations = ar.grid_values(*ar.PROD_GRID.log_doping)
        self.assertEqual(len(concentrations), 25)
        self.assertEqual((concentrations[1], concentrations[-1]), (16.25, 22))
        self.assertEqual(len(ar.grid_runs(ar.CONV_GRID)), 14)

    def test_names_and_signs(self):
        self.assertEqual(ar.run_name("n", 16.25), "n_16.25")
        self.assertAlmostEqual(ar.doping_value("n", 16), -1e16)
        self.assertAlmostEqual(ar.doping_value("p", 19), 1e19)

    def test_bad_range(self):
        with self.assertRaises(ValueError):
            ar.grid_values(1000, 200, 20)
        with self.assertRaises(ValueError):
            ar.grid_values(200, 1000, 0)

    def test_settings_text(self):
        text = ar.settings_text(MATERIAL, 20, [200, 300], -1e19)
        self.assertIn("bandgap: 2.902", text)
        self.assertIn("pop_frequency: 4.8300", text)
        self.assertIn("interpolation_factor: 20\n", text)
        self.assertIn("temperatures: [200, 300]", text)
        self.assertIn("doping: [-1.000000e+19]", text)
        self.assertIn("scattering_type: auto", text)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_read_rows_and_power_factor(self):
        path = write_transport(self.tmp, [-1e19], [300, 600], 1000.0, -400.0)
        rows = ar.read_transport(path, 20)
        self.assertEqual(len(rows), 2)
        row = rows[1]
        self.assertEqual(row["carrier"], "n")
        self.assertEqual(row["concentration_cm3"], 1e19)
        self.assertEqual(row["temperature_K"], 600)
        self.assertEqual(row["interpolation_factor"], 20)
        self.assertAlmostEqual(row[ar.SIGMA], 1000.0)
        self.assertAlmostEqual(row["seebeck_zz_uV_K"], -400.0)
        self.assertAlmostEqual(row[ar.PF], 1000.0 * 400.0 ** 2 * 1e-12)
        self.assertAlmostEqual(row["mobility_POP_iso_cm2_Vs"], 12.0)

    def test_p_type(self):
        path = write_transport(self.tmp, [1e18], [300], 10.0, 300.0)
        self.assertEqual(ar.read_transport(path)[0]["carrier"], "p")


def _results(sigma_by_factor, seebeck_by_factor=None):
    """Synthetic convergence results: two carriers x two concentrations x two
    temperatures per factor."""
    results = {}
    for factor, sigma in sigma_by_factor.items():
        seebeck = (seebeck_by_factor or {}).get(factor, -300.0)
        for carrier in ("n", "p"):
            for log_n in (16.0, 19.0):
                for temperature in (300.0, 600.0):
                    row = {
                        "carrier": carrier, "concentration_cm3": 10 ** log_n,
                        "temperature_K": temperature, ar.SIGMA: sigma,
                        ar.SEEBECK: seebeck, ar.KAPPA_E: 1.0,
                        ar.PF: sigma * seebeck ** 2 * 1e-12,
                    }
                    results.setdefault(factor, {})[ar._key(row)] = row
    return results


class ChooseFactorTests(unittest.TestCase):
    def test_smallest_factor_agreeing_with_the_next(self):
        factor, converged, comparisons = ar.choose_factor(
            _results({10: 115.0, 20: 101.0, 30: 100.0})
        )
        self.assertEqual((factor, converged), (20, True))
        self.assertFalse(comparisons[0][2]["converged"])
        self.assertAlmostEqual(comparisons[1][2]["sigma"], 0.01)

    def test_unconverged_falls_back_to_the_largest(self):
        factor, converged, _ = ar.choose_factor(_results({10: 150.0, 20: 120.0, 30: 100.0}))
        self.assertEqual((factor, converged), (30, False))

    def test_seebeck_floor(self):
        # 8 uV/K apart near S = 20 uV/K: 40% relative, but under the 10 uV/K floor
        small = _results({10: 100.0, 20: 100.0}, {10: -28.0, 20: -20.0})
        self.assertEqual(ar.choose_factor(small)[:2], (10, True))
        large = _results({10: 100.0, 20: 100.0}, {10: -330.0, 20: -300.0})
        self.assertEqual(ar.choose_factor(large)[:2], (20, False))

    def test_single_factor(self):
        self.assertEqual(ar.choose_factor(_results({20: 100.0}))[:2], (20, False))


class _Structure(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.struct = self.tmp / "STO"
        self.opt = self.struct / "1_structure_optimisation"
        self.opt.mkdir(parents=True)
        (self.opt / "POSCAR.Opt").write_text("Sr Ti O\n")
        wave = self.struct / electrical.ELEC_DIR_NAME / electrical.WAVEFUNCTION_DIR
        wave.mkdir(parents=True)
        (wave / "vasprun.xml").write_text("<modeling/>")
        self.submitted = []
        self.material = dict(MATERIAL)
        patches = [
            mock.patch.object(
                ar.electrical, "amset_settings",
                lambda opt: (dict(self.material), {}, []),
            ),
            mock.patch.object(
                ar.hpc, "write_job_script", lambda job, *a, **k: f"#!/bin/bash\n{job}\n"
            ),
            mock.patch.object(ar.hpc, "resolve_single_node_resources", lambda r: r),
            mock.patch.object(ar.hpc, "max_array_size", lambda: 1000),
            mock.patch.object(ar.pp, "_submit_or_dry", self._submit),
            mock.patch.object(ar.amset_cli, "command", lambda: ["/envs/amset/bin/amset"]),
            mock.patch.object(ar.amset_cli, "isolated", lambda: True),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _submit(self, path, dry_run):
        self.submitted.append(Path(path))
        submission.record_submission(path, True, dry_run)
        return True

    @property
    def conv(self):
        return ar.stage_folder(self.opt, "convergence")

    @property
    def prod(self):
        return ar.stage_folder(self.opt, "production")


class SubmitTests(_Structure):
    def test_convergence_runs(self):
        self.assertTrue(ar.convergence_submit(self.opt, RES))
        runs = ar._run_dirs(self.conv)
        self.assertEqual(len(runs), 3 * 2 * 7)
        settings = (self.conv / "i10" / "n_16.00" / "settings.yaml").read_text()
        self.assertIn("interpolation_factor: 10\n", settings)
        self.assertIn("doping: [-1.000000e+16]", settings)
        self.assertIn("temperatures: [200, 300, 400, 500, 600, 700, 800, 900, 1000]", settings)
        self.assertIn("doping: [1.000000e+22]",
                      (self.conv / "i30" / "p_22.00" / "settings.yaml").read_text())

        job = json.loads((self.conv / "amset_jobs_1.json").read_text())
        self.assertEqual(len(job["runs"]), 42)
        self.assertEqual(job["runs"][0], "i10/n_16.00")
        self.assertEqual(job["command"], ["/envs/amset/bin/amset"])
        self.assertTrue(job["isolated"])
        self.assertTrue(job["vasprun"].endswith("vasprun.xml"))
        self.assertTrue((self.conv / ar.DRIVER).is_file())
        self.assertEqual([p.name for p in self.submitted], ["amset_convergence_1.sub"])
        self.assertIn("run_amset.py amset_jobs_1.json", self.submitted[0].read_text())
        self.assertEqual(ar.stage_state(self.struct, "convergence"), "submitted")

    def test_resubmission_only_redoes_unfinished_runs(self):
        ar.convergence_submit(self.opt, RES)
        for run in ar._run_dirs(self.conv)[:40]:
            write_transport(run, [-1e16], [300], 1.0, -1.0)
        self.assertTrue(ar.convergence_submit(self.opt, RES))
        job = json.loads((self.conv / "amset_jobs_2.json").read_text())
        self.assertEqual(len(job["runs"]), 2)
        self.assertEqual(self.submitted[-1].name, "amset_convergence_2.sub")
        for run in ar._run_dirs(self.conv)[40:]:
            write_transport(run, [-1e16], [300], 1.0, -1.0)
        self.assertEqual(ar.stage_state(self.struct, "convergence"), "complete")
        self.assertTrue(ar.convergence_submit(self.opt, RES))
        self.assertEqual(len(self.submitted), 2)  # nothing left to submit

    def test_missing_input_blocks_the_runs(self):
        del self.material["pop_frequency"]
        self.assertFalse(ar.convergence_submit(self.opt, RES))
        self.assertFalse(self.conv.exists())
        _, problems, _ = ar.material_inputs(self.opt)
        self.assertIn("pop_frequency", problems)

    def test_missing_band_structure_blocks_the_runs(self):
        ar.vasprun_path(self.opt).unlink()
        _, problems, _ = ar.material_inputs(self.opt)
        self.assertIn("band structure", problems)

    def test_missing_band_gap_only_warns(self):
        del self.material["bandgap"]
        _, problems, notes = ar.material_inputs(self.opt)
        self.assertEqual(problems, {})
        self.assertTrue(any(n.startswith("no band gap") for n in notes))

    def test_one_node_per_run(self):
        with mock.patch.object(ar.pp, "_submit_array_jobs", return_value=[]) as array:
            ar.convergence_submit(self.opt, hpc.JobResources(64, "1-0", 4))
        resources = array.call_args.args[4]
        self.assertEqual((resources.cores, resources.nodes), (64, 1))

    def test_production_needs_a_factor(self):
        self.assertFalse(ar.production_submit(self.opt, RES))
        self.assertFalse(self.prod.exists())
        self.assertTrue(ar.production_submit(self.opt, RES, factor=25))
        self.assertEqual(len(ar._run_dirs(self.prod)), 50)
        settings = (self.prod / "n_16.25" / "settings.yaml").read_text()
        self.assertIn("interpolation_factor: 25\n", settings)
        self.assertIn("doping: [-1.778279e+16]", settings)
        import yaml
        parsed = yaml.safe_load(settings)  # AMSET reads it as YAML
        self.assertEqual(len(parsed["temperatures"]), 41)
        self.assertEqual(parsed["elastic_constant"][0][0], 368.7)


class CollectTests(_Structure):
    def _finish_convergence(self, sigma_by_factor):
        ar.convergence_submit(self.opt, RES, factors=sorted(sigma_by_factor))
        for run in ar._run_dirs(self.conv):
            factor = int(run.parent.name[1:])
            carrier, log_n = run.name.split("_")
            write_transport(
                run, [ar.doping_value(carrier, log_n)],
                ar.grid_values(*ar.CONV_GRID.temperatures),
                sigma_by_factor[factor], -300.0,
            )

    def test_convergence_then_production(self):
        self._finish_convergence({10: 120.0, 20: 101.0, 30: 100.0})
        self.assertEqual(ar.convergence_collect(self.opt), (20, True))
        out = ar.analysis_folder(self.opt)
        self.assertTrue((out / ar.CONVERGENCE_CSV).is_file())
        record = ar.read_interpolation_record(self.opt)
        self.assertEqual(record["interpolation_factor"], 20)
        self.assertTrue(record["converged"])
        self.assertEqual(len(record["comparisons"]), 2)

        grid = ar.Grid((300, 600, 300), (18, 19, 1), ("n",))
        self.assertTrue(ar.production_submit(self.opt, RES, grid=grid))
        self.assertIn("interpolation_factor: 20\n",
                      (self.prod / "n_18.00" / "settings.yaml").read_text())
        write_transport(self.prod / "n_18.00", [-1e18], [300, 600], 50.0, -500.0)
        write_transport(self.prod / "n_19.00", [-1e19], [300, 600], 500.0, -300.0)
        best = ar.production_collect(self.opt)
        self.assertAlmostEqual(best["n"]["concentration_cm3"], 1e19)
        lines = (out / ar.TRANSPORT_CSV).read_text().splitlines()
        self.assertEqual(len(lines), 5)
        header = lines[0].split(",")
        self.assertEqual(header[:5], ["interpolation_factor", "carrier",
                                      "concentration_cm3", "temperature_K",
                                      "fermi_level_eV"])
        self.assertEqual(ar.stage_state(self.struct, "production"), "complete")

    def test_partial_convergence_compares_shared_points(self):
        self._finish_convergence({10: 100.0, 20: 100.0})
        for run in ar._run_dirs(self.conv / "i20")[3:]:
            for f in run.glob("transport_*.json"):
                f.unlink()
        self.assertEqual(ar.convergence_collect(self.opt), (10, True))
        record = ar.read_interpolation_record(self.opt)
        self.assertEqual(record["runs_finished"], "17 of 28")
        self.assertEqual(record["comparisons"][0]["points"], 3 * 9)

    def test_nothing_to_collect(self):
        self.assertIsNone(ar.convergence_collect(self.opt))
        self.assertIsNone(ar.production_collect(self.opt))


@unittest.skipUnless(REFERENCE.is_dir(), "SrTiO3 reference run not present")
class SrTiO3ReferenceTests(unittest.TestCase):
    def test_reference_chooses_factor_20(self):
        results = {}
        for factor in (10, 20, 30):
            for run in sorted((REFERENCE / str(factor)).iterdir()):
                path = ar.transport_file(run)
                if path is not None:
                    for row in ar.read_transport(path, factor):
                        results.setdefault(factor, {})[ar._key(row)] = row
        self.assertEqual({f: len(r) for f, r in results.items()}, {10: 63, 20: 63, 30: 63})
        factor, converged, comparisons = ar.choose_factor(results)
        self.assertEqual((factor, converged), (20, True))
        self.assertGreater(comparisons[0][2]["sigma"], 0.15)
        self.assertLess(comparisons[1][2]["sigma"], 0.05)
        # the values AMSET's own log reports for 1e19 cm^-3 electrons at 600 K
        row = results[20][("n", 19.0, 600.0)]
        self.assertAlmostEqual(row[ar.SIGMA], 1.07e3, delta=10)
        self.assertAlmostEqual(row[ar.SEEBECK], -476.0, delta=1)


def _load_driver():
    spec = importlib.util.spec_from_file_location("run_amset", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKE_AMSET = """\
import json, os, sys
# a stand-in for 'amset run -s settings.yaml --nworkers N'
assert sys.argv[1:4] == ["run", "-s", "settings.yaml"], sys.argv
assert os.path.isfile("vasprun.xml") and os.path.isfile("settings.yaml")
with open("seen.json", "w") as handle:
    json.dump({"argv": sys.argv[1:], "pythonpath": os.environ.get("PYTHONPATH"),
               "nousersite": os.environ.get("PYTHONNOUSERSITE")}, handle)
if "fail" in os.getcwd():
    sys.exit(3)
open("transport_5x5x5.json", "w").write("{}")
"""


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.driver = _load_driver()
        fake = self.tmp / "fake_amset.py"
        fake.write_text(FAKE_AMSET)
        vasprun = self.tmp / "vasprun.xml"
        vasprun.write_text("<modeling/>")
        self.job = {"command": [sys.executable, str(fake)], "isolated": True,
                    "vasprun": str(vasprun), "runs": ["i10/n_16.00", "i10/fail"]}
        for run in self.job["runs"]:
            (self.tmp / run).mkdir(parents=True)
            (self.tmp / run / "settings.yaml").write_text("x: 1\n")

    def test_arguments(self):
        self.assertEqual(
            self.driver.parse_args(["run_amset.py", "amset_jobs_2.json", "--offset=50", "64"]),
            ("amset_jobs_2.json", 50, 64),
        )

    def test_run_isolated_and_cleaned_up(self):
        run = str(self.tmp / "i10/n_16.00")
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/gogophono/site"}):
            env = self.driver.amset_environment(True)
        self.assertTrue(self.driver.run_one(run, self.job, 8, env))
        seen = json.loads((Path(run) / "seen.json").read_text())
        self.assertEqual(seen["argv"][-2:], ["--nworkers", "8"])
        self.assertIsNone(seen["pythonpath"])
        self.assertEqual(seen["nousersite"], "1")
        self.assertFalse(os.path.lexists(Path(run) / "vasprun.xml"))
        # finished: not run again
        (Path(run) / "seen.json").unlink()
        self.assertTrue(self.driver.run_one(run, self.job, 8, env))
        self.assertFalse((Path(run) / "seen.json").exists())

    def test_failed_run(self):
        run = str(self.tmp / "i10/fail")
        self.assertFalse(self.driver.run_one(run, self.job, None, dict(os.environ)))
        self.assertFalse(os.path.lexists(Path(run) / "vasprun.xml"))

    def test_array_task_runs_its_own_run(self):
        (self.tmp / "amset_jobs_1.json").write_text(json.dumps(self.job))
        env = {k: v for k, v in os.environ.items()
               if k not in ("SLURM_ARRAY_TASK_ID", "SGE_TASK_ID")}
        env["SLURM_ARRAY_TASK_ID"] = "1"
        result = subprocess.run(
            [sys.executable, str(DRIVER), "amset_jobs_1.json", "4"],
            cwd=self.tmp, env=env, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIsNotNone(ar.transport_file(self.tmp / "i10/n_16.00"))
        self.assertFalse((self.tmp / "i10/fail/seen.json").exists())


if __name__ == "__main__":
    unittest.main()
