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


# a BORN file phonopy can read (as phonopy-vasp-born writes it, for MgO)
BORN_TEXT = (
    "# epsilon and Z* of atoms 1 2\n"
    "   3.10000000    0.00000000    0.00000000    0.00000000    3.10000000    0.00000000    0.00000000    0.00000000    3.10000000\n"
    "   1.96000000    0.00000000    0.00000000    0.00000000    1.96000000    0.00000000    0.00000000    0.00000000    1.96000000\n"
    "  -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000\n"
)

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

    def _earlier(self, path, minutes=1):
        """Date ``path`` back, so what is written now comes after it."""
        earlier = path.stat().st_mtime - 60 * minutes
        os.utime(path, (earlier, earlier))

    def test_partial_results_are_labelled_then_asked_for_again(self):
        grid = ar.Grid((300, 300, 100), (18, 19, 1), ("n",))
        self.assertTrue(ar.production_submit(self.opt, RES, factor=20, grid=grid))
        write_transport(self.prod / "n_18.00", [-1e18], [300], 50.0, -500.0)
        with mock.patch.object(sys.stdout, "write"):
            ar.production_collect(self.opt)
        # collected from 1 of 2 runs on purpose: labelled, nothing to do yet
        self.assertEqual(ar.results_state(self.opt), "partial")
        text, step = ar.stage_progress(self.opt, "workflow")
        self.assertIn("part of the grid (1 of 2 runs finished", text)
        self.assertIsNone(step)
        # the other run finishes after the collect: collect again
        self._earlier(next((self.prod / "n_18.00").glob("transport_*.json")), 2)
        self._earlier(ar.analysis_folder(self.opt) / ar.TRANSPORT_CSV)
        write_transport(self.prod / "n_19.00", [-1e19], [300], 5.0, -300.0)
        self.assertEqual(ar.results_state(self.opt), "stale")
        text, step = ar.stage_progress(self.opt, "workflow")
        self.assertIn("1 production run(s) finished after the results were collected", text)
        self.assertEqual(step, "collect them again: Workflow 7 > 4")
        with mock.patch.object(sys.stdout, "write"):
            ar.production_collect(self.opt)
        self.assertEqual(ar.results_state(self.opt), "current")

    def test_a_factor_chosen_early_is_compared_again(self):
        grid = ar.Grid((300, 300, 100), (18, 18, 1), ("n",))
        ar.convergence_submit(self.opt, RES, factors=(10, 20), grid=grid)
        first, second = ar._run_dirs(self.conv)
        write_transport(first, [-1e18], [300], 100.0, -300.0)
        with mock.patch.object(sys.stdout, "write"):
            ar.convergence_collect(self.opt)
        record = ar.read_interpolation_record(self.opt)
        self.assertEqual((record["finished_runs"], record["total_runs"]), (1, 2))
        # chosen from part of the runs on purpose: production may go ahead
        text, step = ar.stage_progress(self.opt, "workflow")
        self.assertIn("chosen from 1 of 2 convergence runs", text)
        self.assertEqual(step, "production runs: Workflow 7 > 3")
        # ...until another run finishes
        write_transport(second, [-1e18], [300], 100.0, -300.0)
        text, step = ar.stage_progress(self.opt, "workflow")
        self.assertIn("1 convergence run(s) finished after factor", text)
        self.assertEqual(step, "compare the factors again: Workflow 7 > 2")

    def test_the_batch_holds_back_unfinished_stages_unless_asked(self):
        from gogophono.workflow import workflow as wf

        grid = ar.Grid((300, 300, 100), (18, 19, 1), ("n",))
        ar.production_submit(self.opt, RES, factor=20, grid=grid)
        write_transport(self.prod / "n_18.00", [-1e18], [300], 50.0, -500.0)
        results = ar.analysis_folder(self.opt) / ar.TRANSPORT_CSV
        with mock.patch.object(
            wf, "_optimised_structure_dirs", return_value=[self.struct]
        ):
            self.assertEqual(
                wf.unfinished_collects(self.tmp, "amset_production"),
                [("STO", "1 of 2 AMSET production runs finished")],
            )
            with mock.patch.object(sys.stdout, "write") as out:
                wf.batch_amset_collect(self.tmp, "production")
            self.assertFalse(results.exists())
            printed = "".join(c.args[0] for c in out.call_args_list)
            self.assertIn("Held back", printed)
            self.assertIn("STO: 1 of 2 AMSET production runs finished", printed)
            with mock.patch.object(sys.stdout, "write"):
                wf.batch_amset_collect(self.tmp, "production", allow_partial=True)
            self.assertTrue(results.exists())

    def test_stage_progress_names_the_next_option_on_each_route(self):
        def step(route="single"):
            return ar.stage_progress(self.opt, route)

        self.assertEqual(step(), ("not started",
                                  "interpolation convergence runs: Electrical 14"))
        self.assertIn("Workflow 7 > 1", step("workflow")[1])
        ar.convergence_submit(self.opt, RES, factors=(10, 20),
                              grid=ar.Grid((300, 300, 100), (18, 18, 1), ("n",)))
        text, nxt = step()
        self.assertIn("convergence queued or running (0 of 2 runs finished)", text)
        self.assertIsNone(nxt)
        for run in ar._run_dirs(self.conv):
            write_transport(run, [-1e18], [300], 100.0, -300.0)
        self.assertEqual(step()[1], "compare the factors: Electrical 15")
        ar.convergence_collect(self.opt)
        text, nxt = step("workflow")
        self.assertIn("interpolation factor 10 chosen (converged)", text)
        self.assertEqual(nxt, "production runs: Workflow 7 > 3")
        ar.production_submit(self.opt, RES,
                             grid=ar.Grid((300, 300, 100), (18, 18, 1), ("n",)))
        self.assertIsNone(step()[1])
        write_transport(self.prod / "n_18.00", [-1e18], [300], 50.0, -500.0)
        self.assertEqual(step()[1], "collect the results: Electrical 17")
        ar.production_collect(self.opt)
        self.assertEqual(step(), ("transport results written (amset_transport.csv)",
                                  None))
        best = ar.best_power_factors(self.opt)
        self.assertAlmostEqual(best["n"][ar.PF], 50.0 * 500.0 ** 2 * 1e-12)
        self.assertEqual(best["n"]["temperature_K"], 300.0)


class ReadinessTests(_Structure):
    """What AMSET still needs, said as the option that makes it."""

    def setUp(self):
        super().setUp()
        ar._READINESS_CACHE.clear()
        self.missing = {}
        self.states = dict.fromkeys(electrical.PROPERTIES, "none")
        self.calls = 0

        def settings(opt):
            self.calls += 1
            have = {k: v for k, v in MATERIAL.items() if k not in self.missing}
            return have, dict(self.missing), []

        for p in (
            mock.patch.object(ar.electrical, "amset_settings", settings),
            mock.patch.object(ar.electrical, "property_states",
                              lambda struct: dict(self.states)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_everything_present(self):
        ready = ar.readiness(self.opt, "single")
        self.assertTrue(ready.ready)
        self.assertEqual(ready.missing, [])
        self.assertEqual(
            ar.readiness_line(self.opt, "single"),
            "inputs ready; not started - next: interpolation convergence runs: "
            "Electrical 14",
        )

    def test_missing_inputs_name_the_option_on_each_route(self):
        self.missing = {
            "pop_frequency": electrical.POP_NOTE,
            "static_dielectric": "no finished dielectric run",
            "high_frequency_dielectric": "no finished dielectric run",
            "elastic_constant": "the elastic run has not finished",
            "deformation_potential": "deformation.h5 not built yet",
        }
        self.states["deformation"] = "complete"  # run, but h5 not built
        self.states["elastic"] = "submitted"
        single = {m.label: m.step for m in ar.readiness(self.opt, "single").missing}
        self.assertEqual(single, {
            "POP frequency": "Electrical p, needs FORCE_SETS + BORN",
            "dielectric tensors": "Phonopy 5 > 2 (the BORN run)",
            "elastic tensor": "queued or running (Electrical 7)",
            "deformation.h5": "run finished - collect it: Electrical 10",
        })
        workflow = ar.readiness(self.opt, "workflow")
        self.assertFalse(workflow.ready)
        steps = {m.label: m.step for m in workflow.missing}
        self.assertEqual(steps["POP frequency"],
                         "Workflow 7 > 6, made automatically once phonons (3) + "
                         "BORN (4) are done")
        self.assertEqual(steps["deformation.h5"],
                         "run finished - collect it: Workflow 6 > 2")
        # four missing: the menu line names them, and where the detail is
        self.assertEqual(
            ar.readiness_line(self.opt, "workflow"),
            "NOT READY - still needs 4 inputs: deformation.h5, elastic tensor, "
            "dielectric tensors, POP frequency (Workflow 7 > 5 says which "
            "option makes each)",
        )

    def test_a_short_list_gives_each_option_in_the_line(self):
        self.missing = {"pop_frequency": electrical.POP_NOTE}
        self.assertEqual(
            ar.readiness_line(self.opt, "single"),
            "NOT READY - still needs: POP frequency (Electrical p, needs "
            "FORCE_SETS + BORN)",
        )

    def test_one_run_is_named_once(self):
        ar.vasprun_path(self.opt).unlink()
        self.missing = {"wavefunction_coefficients": "not built"}
        labels = [m.label for m in ar.readiness(self.opt, "single").missing]
        self.assertEqual(labels, ["wavefunction.h5"])

    def test_band_structure_and_optional_gap(self):
        (ar.vasprun_path(self.opt)).unlink()
        self.missing = {"bandgap": "no hybrid gap yet"}
        self.states["hybrid_gap"] = "prepared"
        ready = ar.readiness(self.opt, "single")
        self.assertEqual([m.label for m in ready.missing],
                         ["band structure (vasprun.xml)"])
        self.assertEqual(ready.missing[0].step, "Electrical 3")
        self.assertEqual(
            [(m.label, m.step) for m in ready.optional],
            [("HSE06 band gap", "prepared but never submitted - submit it: "
              "Electrical 4")],
        )

    def test_cached_until_an_input_file_changes(self):
        ar.readiness(self.opt, "single")
        ar.readiness(self.opt, "single")
        self.assertEqual(self.calls, 1)
        h5 = electrical.elec_folder(self.opt) / electrical.DEFORM_DIR / "deformation.h5"
        h5.parent.mkdir(parents=True)
        h5.write_text("x")
        ar.readiness(self.opt, "single")
        self.assertEqual(self.calls, 2)

    def _report(self):
        from gogophono.workflow import status_report

        (self.struct / status_report.CONV_DIR_NAME).mkdir(exist_ok=True)
        with mock.patch("builtins.print") as printed:
            status_report.report_progress(self.tmp)
        return "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)

    def test_progress_report_says_what_amset_still_needs(self):
        self.missing = {"pop_frequency": electrical.POP_NOTE}
        self.states.update(wavefunction="complete", elastic="submitted")
        text = self._report()
        self.assertIn("How to read this", text)
        self.assertIn("'Workflow 6 > 2' means\noption 6 on the Workflow menu", text)
        self.assertIn("waiting  5 Phono3py (A)     after the phonons (stage 3)", text)
        self.assertIn(
            "TO DO    6 Electrical (B)   1/4 calculations finished, 2 not submitted",
            text,
        )
        # the HSE06 gap is not counted until it is asked for
        self.assertIn("optional: HSE06 gap run not run", text)
        self.assertIn("-> Workflow 6 > 1 (submit the Branch B calculations)", text)
        self.assertIn("Band structure  : COMPLETE", text)
        self.assertIn("Elastic         : queued / running", text)
        self.assertIn(
            "waiting    POP frequency    waits on FORCE_SETS (stage 3) and BORN "
            "(stage 4); computed automatically then", text,
        )
        self.assertIn("waiting  7 AMSET            needs: POP frequency", text)
        self.assertIn("POP frequency                 Workflow 7 > 6, made automatically", text)
        self.assertIn("Next: Workflow 3 > 1, Workflow 6 > 1", text)
        self.assertIn("To do now", text)
        self.assertIn("Workflow 6 > 1  submit the Branch B calculations", text)

    def test_progress_report_when_ready(self):
        pop = ar.pp._analysis_folder(self.opt, "phonons") / "pop_frequency.yaml"
        pop.parent.mkdir(parents=True)
        pop.write_text("pop_frequency: 4.83\n")
        text = self._report()
        self.assertIn("done       POP frequency    4.8300 THz (from stages 3 + 4)", text)
        self.assertIn(
            "TO DO    7 AMSET            not started -> Workflow 7 > 1 (submit "
            "AMSET convergence runs)", text,
        )
        self.assertIn("Workflow 7 > 1  submit AMSET convergence runs", text)

    def test_a_stale_pop_frequency_is_redone(self):
        phon = self.struct / "2_phonopy_calcs"
        phon.mkdir()
        pop = ar.pp._analysis_folder(self.opt, "phonons") / "pop_frequency.yaml"
        pop.parent.mkdir(parents=True)
        pop.write_text("pop_frequency: 4.83\n")
        (phon / "FORCE_SETS").write_text("x")
        (phon / "BORN").write_text(BORN_TEXT)
        stamp = pop.stat().st_mtime
        os.utime(phon / "BORN", (stamp + 60, stamp + 60))
        from gogophono.workflow import status_report

        self.assertEqual(status_report.pop_state(self.struct), "stale")
        text = self._report()
        self.assertIn("TO DO      POP frequency    4.8300 THz is out of date", text)
        self.assertIn("Workflow 7 > 6 (compute POP frequencies)", text)
        os.utime(pop, (stamp + 120, stamp + 120))
        self.assertEqual(status_report.pop_state(self.struct), "current")

    def test_nothing_started_is_one_line(self):
        shutil.rmtree(electrical.elec_folder(self.opt))
        text = self._report()
        # Branch B waits for the phonons to be shown stable
        self.assertIn(
            "waiting  6 Electrical (B)   after the phonons (stage 3) - Branch B "
            "starts once they are shown stable",
            text,
        )
        self.assertIn(
            "waiting  7 AMSET            needs Branch B (stage 6) and the POP "
            "frequency", text,
        )
        self.assertNotIn("needs:", text)

    def test_results_summary_columns(self):
        from gogophono.workflow import status_report, workflow

        (self.struct / status_report.CONV_DIR_NAME).mkdir()
        self.missing = {"pop_frequency": electrical.POP_NOTE}
        with mock.patch("builtins.print"):
            path = workflow.batch_results_summary(self.tmp)
        import csv as _csv

        with open(path, newline="") as handle:
            (row,) = list(_csv.DictReader(handle))
        for column in workflow.ZT_SUMMARY_COLUMNS:
            self.assertIn(column, row)
        self.assertEqual(row["amset_ready"], "no")
        self.assertEqual(row["amset_missing"],
                         "POP frequency (Workflow 7 > 6, made automatically once "
                         "phonons (3) + BORN (4) are done)")
        self.assertEqual(row["kappa_lattice_export"], "no")
        self.assertEqual(row["branchB_complete"], "0/5")
        self.assertEqual(row["bandgap_for_amset_eV"], "2.902")

    def test_status_never_stops_a_menu(self):
        with mock.patch.object(ar, "material_inputs", side_effect=OSError("disk")):
            self.assertEqual(ar.readiness_line(self.opt),
                             "could not check the inputs (disk)")


class PopAutoTests(_Structure):
    """The POP frequency is made as soon as FORCE_SETS and BORN both exist."""

    def setUp(self):
        super().setUp()
        from gogophono.tools import spectroscopy_lib
        from gogophono.workflow import workflow

        self.workflow = workflow
        self.phon = self.struct / "2_phonopy_calcs"
        self.phon.mkdir()
        self.computed = []
        self.have_lib = True

        def compute(opt):
            self.computed.append(Path(opt).parent.name)
            path = ar.pp._analysis_folder(opt, "phonons") / "pop_frequency.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("pop_frequency: 4.83\n")
            return path

        for p in (
            mock.patch.object(workflow.phonopy_process, "phonopy_pop_frequency", compute),
            mock.patch.object(spectroscopy_lib, "available", lambda: self.have_lib),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _run(self, **kwargs):
        with mock.patch("builtins.print") as printed:
            n = self.workflow.batch_pop_frequencies(self.tmp, **kwargs)
        return n, "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)

    def test_waits_for_both_inputs(self):
        (self.phon / "FORCE_SETS").write_text("x")
        self.assertEqual(self.workflow.pop_pending(self.tmp), {})
        self.assertEqual(self._run(auto=True), (0, ""))
        (self.phon / "BORN").write_text(BORN_TEXT)
        self.assertEqual(self.workflow.pop_pending(self.tmp), {self.struct: "missing"})
        n, text = self._run(auto=True)
        self.assertEqual((n, self.computed), (1, ["STO"]))
        self.assertIn("POP frequencies: 1 computed, 0 failed.", text)
        # current now: an automatic call is silent, a direct one says so
        self.assertEqual(self._run(auto=True), (0, ""))
        self.assertIn("nothing to compute", self._run()[1])

    def test_redone_when_born_changes(self):
        (self.phon / "FORCE_SETS").write_text("x")
        (self.phon / "BORN").write_text(BORN_TEXT)
        self._run(auto=True)
        pop = ar.pp._analysis_folder(self.opt, "phonons") / "pop_frequency.yaml"
        stamp = pop.stat().st_mtime
        os.utime(self.phon / "BORN", (stamp + 60, stamp + 60))
        self.assertEqual(self.workflow.pop_pending(self.tmp), {self.struct: "stale"})
        self._run(auto=True)
        self.assertEqual(self.computed, ["STO", "STO"])

    def test_without_the_library_it_says_where_to_set_it_up(self):
        (self.phon / "FORCE_SETS").write_text("x")
        (self.phon / "BORN").write_text(BORN_TEXT)
        self.have_lib = False
        n, text = self._run(auto=True)
        self.assertEqual((n, self.computed), (0, []))
        self.assertIn("POP frequency needed for 1 structure(s) (STO)", text)
        self.assertIn("Workflow 7 > 6", text)

    def test_amset_submission_makes_it_first(self):
        (self.phon / "FORCE_SETS").write_text("x")
        (self.phon / "BORN").write_text(BORN_TEXT)
        with mock.patch("builtins.print"):
            self.workflow.batch_amset_submit(self.tmp, "convergence", {}, dry_run=True)
        self.assertEqual(self.computed, ["STO"])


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
