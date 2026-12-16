"""Convergence tests run as a job array: one (cutoff, k-mesh) point per task."""

import csv
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from gogophono.convergence import conv_points as cp
from gogophono.convergence import conv_process
from gogophono.io_menu import hpc_scripts as hpc
from gogophono.workflow import status_report as sr

POSCAR = """cubic
1.0
4.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
Si
1
Direct
0.0 0.0 0.0
"""
POTCAR = "PAW_PBE Si\n   ENMAX  =  400.000; ENMIN  =  300.000 eV\n"
INCAR = "PREC = Accurate\nISMEAR = 0\n"


def fake_run(folder, kmesh, energy=-10.5, pressure=1.25, elapsed=12.345):
    """The OUTCAR, IBZKPT and OSZICAR of a finished single point."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "OUTCAR").write_text(
        f"  external pressure =      {pressure:.2f} kB  Pullay stress =  0.00 kB\n"
        f"  Elapsed time (sec):       {elapsed:.3f}\n"
        "  Voluntary context switches:     1\n"
    )
    n = kmesh[0] * kmesh[1] * kmesh[2]
    (folder / "IBZKPT").write_text(
        f"Automatically generated mesh\n  1\nReciprocal lattice\n 0 0 0 {n}\n"
    )
    (folder / "OSZICAR").write_text(
        "DAV:   1    -0.1E+02\nDAV:   2    -0.1E+02\n"
        f"   1 F= {energy:.8E} E0= {energy:.8E}  d E =0\n"
    )


class ConvArrayCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.conv = self.tmp / "Si" / "0_convergence_test"
        self.conv.mkdir(parents=True)
        (self.conv.parent / "POSCAR").write_text(POSCAR)
        for name, text in (("POSCAR", POSCAR), ("POTCAR", POTCAR), ("INCAR", INCAR)):
            (self.conv / name).write_text(text)

    def plan(self):
        return cp.write_plan(self.conv)[0]


class PlanTests(ConvArrayCase):
    def test_cutoffs_then_meshes_in_the_serial_order(self):
        points = self.plan()
        cutoffs = [p["cutoff"] for p in points]
        # 400..1000 eV in 50 eV steps at the first mesh
        self.assertEqual(cutoffs[:13], [400.0 + 50 * i for i in range(13)])
        self.assertTrue(all(p["kmesh"] == points[0]["kmesh"] for p in points[:13]))
        # then every other mesh at the lowest cutoff
        self.assertTrue(all(p["cutoff"] == 400.0 for p in points[13:]))
        self.assertGreater(len(points), 13)
        self.assertEqual([p["index"] for p in points], list(range(1, len(points) + 1)))
        # folder names as the serial sweep made them, so its runs are reused
        self.assertEqual(points[0]["dir"], cp.point_dir_name(400.0, points[0]["kmesh"]))
        self.assertRegex(points[0]["dir"], r"^0400\.00eV_\d\dx\d\dx\d\d$")

    def test_plan_is_read_back_and_gives_the_total(self):
        points = self.plan()
        self.assertEqual(cp.read_plan(self.conv), points)
        self.assertEqual(sr.convergence_total(self.conv), len(points))
        self.assertIsNone(cp.read_plan(self.tmp))

    def test_total_without_a_plan_matches_the_plan(self):
        total = sr.convergence_total(self.conv)
        self.assertEqual(total, len(self.plan()))

    def test_enmax_above_the_sweep_is_refused(self):
        (self.conv / "POTCAR").write_text(
            "PAW\n   ENMAX  =  1200.000; ENMIN  =  900.000 eV\n"
        )
        with self.assertRaises(ValueError):
            cp.plan_points(self.conv)


class ResultTests(ConvArrayCase):
    def test_results_rebuild_the_csv_in_plan_order(self):
        points = self.plan()
        # finish the third point before the first, and leave the second
        for p in (points[2], points[0]):
            fake_run(self.conv / p["dir"], p["kmesh"], energy=-10 - p["index"])
            self.assertIsNotNone(cp.record_result(self.conv, p))

        self.assertEqual(cp.write_csv(self.conv), 2)
        with open(self.conv / cp.CSV_NAME) as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0], cp.CSV_HEADER)
        self.assertEqual([float(r[0]) for r in rows[1:]], [400.0, 500.0])
        self.assertEqual(float(rows[1][7]), -11.0)
        self.assertEqual(cp.finished_indices(self.conv, points), [1, 3])
        self.assertEqual(cp.missing_indices(self.conv, points)[:2], [2, 4])
        # no temporary files left behind
        self.assertEqual(
            sorted(p.name for p in self.conv.iterdir() if p.is_file() and p.name.startswith(".")),
            [],
        )

    def test_unfinished_run_has_no_result(self):
        points = self.plan()
        run = self.conv / points[0]["dir"]
        run.mkdir()
        (run / "OUTCAR").write_text("  external pressure = 1.00 kB\n")
        self.assertIsNone(cp.record_result(self.conv, points[0]))
        self.assertEqual(cp.write_csv(self.conv), 0)
        self.assertFalse((self.conv / cp.CSV_NAME).exists())

    def test_finished_runs_without_a_result_are_adopted(self):
        points = self.plan()
        fake_run(self.conv / points[1]["dir"], points[1]["kmesh"])
        self.assertEqual(cp.adopt_finished_runs(self.conv, points), 1)
        self.assertEqual(cp.finished_indices(self.conv, points), [2])

    def test_status_counts_point_results(self):
        from gogophono.convergence.conv_process import CONV_SCRIPT_NAME
        from gogophono.tools import submission

        points = self.plan()
        # no job script: the setup stopped before it, nothing is queued
        self.assertEqual(
            sr.convergence_status(self.conv)[0],
            f"{sr.NOT_SUBMITTED} (setup stopped before the job script)",
        )
        script = self.conv / CONV_SCRIPT_NAME
        script.write_text("#!/bin/sh\n")
        submission.record_submission(script, False, dry_run=True)
        self.assertEqual(
            sr.convergence_status(self.conv)[0],
            f"{sr.NOT_SUBMITTED} (dry run or refused submission)",
        )
        submission.record_submission(script, True)
        self.assertEqual(sr.convergence_status(self.conv)[0], "queued / no output yet")
        fake_run(self.conv / points[0]["dir"], points[0]["kmesh"])
        cp.record_result(self.conv, points[0])
        text, done, total = sr.convergence_status(self.conv)
        self.assertEqual((done, total), (1, len(points)))
        self.assertTrue(text.startswith("running (1/"))


class ArrayArgsTests(unittest.TestCase):
    def test_index_ranges(self):
        self.assertEqual(hpc.index_ranges([9, 1, 2, 3, 7, 10]), "1-3,7,9-10")
        self.assertEqual(hpc.index_ranges([4]), "4")

    def test_slurm_takes_the_list_and_throttle(self):
        with mock.patch.object(hpc, "_scheduler", return_value="SLURM"):
            self.assertEqual(hpc.array_override_args([3, 7, 8], 10), ["--array=3,7-8"])
            self.assertEqual(
                hpc.array_override_args(range(1, 13), 10), ["--array=1-12%10"]
            )
            self.assertEqual(hpc.array_override_args([]), [])

    def test_sge_takes_the_span(self):
        with mock.patch.object(hpc, "_scheduler", return_value="SGE"):
            self.assertEqual(hpc.array_override_args([3, 7, 8], 10), ["-t", "3-8"])

    def test_submit_passes_the_options_before_the_script(self):
        run = mock.Mock(return_value=mock.Mock(stdout="Submitted batch job 5"))
        with mock.patch.object(hpc.sp, "run", run), \
                mock.patch.object(hpc, "get_config", return_value={"type": "SLURM"}), \
                mock.patch("builtins.print"):
            self.assertTrue(hpc.submit_job(Path("job.sub"), ["--array=2"]))
        self.assertEqual(run.call_args[0][0], ["sbatch", "--array=2", "job.sub"])


class ArrayJobTests(ConvArrayCase):
    def setUp(self):
        super().setUp()
        for target, value in (("submit_job", True), ("queued_jobs", None),
                              ("_scheduler", "SLURM")):
            patcher = mock.patch.object(hpc, target, return_value=value)
            setattr(self, target.strip("_"), patcher.start())
            self.addCleanup(patcher.stop)

    def write_job(self):
        resources = hpc.JobResources(8, "02:00:00", 1, auto=False)
        with mock.patch.object(
            hpc, "write_job_script", return_value="#!/bin/bash\n"
        ) as write, mock.patch("builtins.print"):
            path = conv_process.write_conv_job(self.conv, resources)
        return path, write

    def test_job_script_is_an_array_of_the_points(self):
        path, write = self.write_job()
        points = cp.read_plan(self.conv)
        self.assertEqual(path, self.conv / conv_process.CONV_SCRIPT_NAME)
        self.assertEqual(write.call_args.kwargs["array_size"], len(points))
        self.assertEqual(
            write.call_args.kwargs["array_throttle"],
            conv_process.CONV_ARRAY_MAX_CONCURRENT,
        )
        self.assertTrue((self.conv / "run_conv.py").is_file())

    def test_resubmission_runs_only_the_missing_points(self):
        self.write_job()
        points = cp.read_plan(self.conv)
        done = [p for p in points if p["index"] not in (2, 5, 6)]
        for p in done:
            fake_run(self.conv / p["dir"], p["kmesh"])
        # results not yet recorded (killed before writing them): adopted here
        with mock.patch("builtins.print"):
            self.assertTrue(conv_process.resume_convergence(self.conv))
        self.submit_job.assert_called_once_with(
            self.conv / conv_process.CONV_SCRIPT_NAME, ["--array=2,5-6"]
        )
        self.assertTrue((self.conv / cp.CSV_NAME).is_file())

    def test_a_test_never_started_sends_the_whole_array(self):
        self.write_job()
        with mock.patch("builtins.print"):
            self.assertTrue(conv_process.resume_convergence(self.conv))
        self.submit_job.assert_called_once_with(
            self.conv / conv_process.CONV_SCRIPT_NAME, ()
        )

    def test_every_point_finished_is_not_resubmitted(self):
        self.write_job()
        for p in cp.read_plan(self.conv):
            fake_run(self.conv / p["dir"], p["kmesh"])
            cp.record_result(self.conv, p)
        with mock.patch("builtins.print"):
            self.assertFalse(conv_process.resume_convergence(self.conv))
        self.submit_job.assert_not_called()

    def test_serial_points_are_kept_when_the_test_becomes_an_array(self):
        # a test set up before points were planned: run folders, no plan
        points = cp.plan_points(self.conv)[0]
        fake_run(self.conv / points[0]["dir"], points[0]["kmesh"])
        self.write_job()
        self.assertEqual(cp.finished_indices(self.conv, cp.read_plan(self.conv)), [1])
        self.assertTrue((self.conv / cp.CSV_NAME).is_file())


class ConvergenceWalltimeTests(unittest.TestCase):
    MODEL = dict(hpc.DEFAULT_RESOURCE_MODEL, default_walltime="3-00:00:00")

    def walltime(self, n_atoms=10, stage="convergence", **model):
        return hpc.estimate_walltime(n_atoms, dict(self.MODEL, **model), stage)

    def test_convergence_gets_its_own_shorter_walltime(self):
        self.assertEqual(self.walltime(), "12:00:00")
        self.assertEqual(self.walltime(stage=None), "3-00:00:00")
        self.assertEqual(self.walltime(convergence_walltime="02:30:00"), "02:30:00")

    def test_never_longer_than_the_job_walltime(self):
        self.assertEqual(self.walltime(default_walltime="06:00:00"), "06:00:00")
        # a per-atom estimate below it wins too
        self.assertEqual(
            self.walltime(n_atoms=4, walltime_per_atom_min=15, walltime_base_min=30),
            "01:30:00",
        )

    def test_empty_means_the_job_walltime(self):
        self.assertEqual(self.walltime(convergence_walltime=""), "3-00:00:00")
        self.assertEqual(self.walltime(convergence_walltime=None), "3-00:00:00")

    def test_text_names_the_convergence_walltime(self):
        with mock.patch.object(hpc, "_resource_model", return_value=dict(self.MODEL)):
            self.assertEqual(hpc.auto_walltime_text("convergence"), "a walltime of 12:00:00")
            self.assertEqual(hpc.auto_walltime_text(), "a walltime of 3-00:00:00")
        model = dict(self.MODEL, walltime_per_atom_min=2, max_walltime="2-00:00:00")
        with mock.patch.object(hpc, "_resource_model", return_value=model):
            self.assertIn("(at most 12:00:00)", hpc.auto_walltime_text("convergence"))
            self.assertIn("(at most 2-00:00:00)", hpc.auto_walltime_text())


class AutoConvergenceJobTests(ConvArrayCase):
    def test_auto_configured_convergence_job_asks_for_the_convergence_walltime(self):
        model = dict(hpc.DEFAULT_RESOURCE_MODEL, default_walltime="3-00:00:00")
        resources = hpc.JobResources(0, "3-00:00:00", 0, auto=True)
        with mock.patch.object(hpc, "_resource_model", return_value=model), \
                mock.patch.object(hpc, "write_job_script", return_value="#!/bin/bash\n") as write, \
                mock.patch("builtins.print"):
            conv_process.write_conv_job(self.conv, resources)
        self.assertEqual(write.call_args[0][3], "12:00:00")


class ResubmitWalltimeTests(ConvArrayCase):
    """A resubmitted test's walltime is sized from its finished points."""

    MODEL = dict(hpc.DEFAULT_RESOURCE_MODEL, default_walltime="3-00:00:00")

    def setUp(self):
        super().setUp()
        self.points = self.plan()
        # costs from the full mesh, so the expected numbers are easy to follow
        for patcher in (
            mock.patch.object(conv_process.vp, "count_irreducible_kpoints", return_value=None),
            mock.patch.object(hpc, "_resource_model", return_value=dict(self.MODEL)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def cost(self, point):
        n1, n2, n3 = point["kmesh"]
        return point["cutoff"] ** 1.5 * n1 * n2 * n3

    def finish(self, point, seconds):
        fake_run(self.conv / point["dir"], point["kmesh"], elapsed=seconds)
        cp.record_result(self.conv, point)

    def estimate(self, current=None):
        missing = cp.missing_indices(self.conv, self.points)
        return conv_process.estimate_resubmit_walltime(
            self.conv, self.points, missing, current
        )

    def test_scaled_from_the_nearest_finished_point_below(self):
        # the cheapest point (start-up dominated) and a k-mesh point further up
        cheap, near = self.points[0], self.points[-3]
        self.finish(cheap, 30)
        self.finish(near, 300)
        costliest = max(
            (p for p in self.points if p["index"] not in (cheap["index"], near["index"])),
            key=self.cost,
        )
        self.assertGreater(self.cost(costliest), self.cost(near))
        need = 300 * self.cost(costliest) / self.cost(near) / 60
        expected = need * conv_process.WALLTIME_SAFETY + conv_process.WALLTIME_OVERHEAD_MIN
        expected = 15 * -(-max(expected, conv_process.WALLTIME_FLOOR_MIN) // 15)

        walltime, reason = self.estimate()

        self.assertEqual(walltime, hpc.format_walltime(expected))
        self.assertIn(f"{costliest['dir']} should take", reason)
        self.assertIn(f"scaled from {near['dir']}", reason)

    def test_a_finished_costlier_point_bounds_the_ones_below_it(self):
        # everything but a middle k-mesh point finished. The mesh below took
        # 10 min and the one above 5 min (fewer SCF steps): scaled up from
        # below it would get more than the costlier run needed
        middle, below, above = self.points[-3], self.points[-4], self.points[-2]
        times = {below["index"]: 600, above["index"]: 300}
        for p in self.points:
            if p is not middle:
                self.finish(p, times.get(p["index"], 1))
        walltime, reason = self.estimate()
        self.assertIn(f"scaled from {above['dir']}", reason)
        # 5 min x 2 + 10 min overhead, below the floor
        self.assertEqual(walltime, "00:30:00")

    def test_a_point_below_every_finished_one_scales_from_the_cheapest(self):
        # only an expensive point finished: the rest scale down from it
        self.finish(self.points[-1], 3600)
        walltime, reason = self.estimate()
        self.assertIn(f"scaled from {self.points[-1]['dir']}", reason)
        self.assertLessEqual(hpc.walltime_minutes(walltime), 2 * 60 + 15)

    def test_quick_points_get_the_floor(self):
        self.finish(self.points[0], 1)
        self.assertEqual(self.estimate()[0], "00:30:00")

    def test_never_more_than_the_job_walltime(self):
        self.finish(self.points[0], 86400)
        walltime, reason = self.estimate()
        self.assertEqual(walltime, "3-00:00:00")
        self.assertIn("capped", reason)

    def test_points_that_ran_out_of_time_get_twice_what_they_had(self):
        self.finish(self.points[0], 1)
        (self.conv / "slurm-55_4.out").write_text(
            "slurmstepd: error: *** JOB 56 CANCELLED AT 2026-12-07 ***"
            " DUE TO TIME LIMIT ***\n"
        )
        self.assertEqual(conv_process.timed_out_indices(self.conv), {4})
        walltime, reason = self.estimate(current="02:00:00")
        self.assertEqual(walltime, "04:00:00")
        self.assertIn("ran out of time", reason)
        # a finished point's old timeout does not count
        self.finish(self.points[3], 1)
        self.assertEqual(self.estimate(current="02:00:00")[0], "00:30:00")

    def test_no_run_times_no_estimate(self):
        self.assertIsNone(self.estimate())

    def resume(self, resources=None, script_walltime="12:00:00"):
        (self.conv / conv_process.CONV_SCRIPT_NAME).write_text(
            f"#!/bin/bash\n#SBATCH -t {script_walltime}\n#SBATCH --array=1-30%10\n"
        )
        with mock.patch.object(hpc, "submit_job", return_value=True), \
                mock.patch.object(hpc, "queued_jobs", return_value=None), \
                mock.patch.object(hpc, "_scheduler", return_value="SLURM"), \
                mock.patch.object(
                    conv_process, "write_conv_job",
                    return_value=self.conv / conv_process.CONV_SCRIPT_NAME,
                ), mock.patch("builtins.print"):
            self.assertTrue(conv_process.resume_convergence(self.conv, resources))
        return hpc.script_walltime(self.conv / conv_process.CONV_SCRIPT_NAME)

    def test_a_kept_script_is_resubmitted_with_the_sized_walltime(self):
        self.finish(self.points[0], 1)
        self.assertEqual(self.resume(), "00:30:00")

    def test_auto_resources_are_sized_too(self):
        self.finish(self.points[0], 1)
        auto = hpc.JobResources(0, "3-00:00:00", 0, auto=True)
        self.assertEqual(self.resume(auto), "00:30:00")

    def test_a_typed_walltime_is_used_as_given(self):
        self.finish(self.points[0], 1)
        typed = hpc.JobResources(8, "05:00:00", 1, auto=False)
        self.assertEqual(self.resume(typed, script_walltime="05:00:00"), "05:00:00")


class ScriptWalltimeEditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def edit(self, text, walltime):
        path = self.tmp / "job.sub"
        path.write_text(text)
        changed = hpc.set_script_walltime(path, walltime)
        return changed, path.read_text()

    def test_each_directive_form(self):
        self.assertEqual(
            self.edit("#SBATCH -N 1\n#SBATCH -t 3-00:00:00\n#SBATCH -p x\n", "01:30:00"),
            (True, "#SBATCH -N 1\n#SBATCH -t 01:30:00\n#SBATCH -p x\n"),
        )
        self.assertEqual(
            self.edit("#SBATCH --time=1-00:00:00\n", "02:00:00"),
            (True, "#SBATCH --time=02:00:00\n"),
        )
        # SGE takes hours only
        self.assertEqual(
            self.edit("#$ -l h_rt=72:00:00\n", "1-06:00:00"),
            (True, "#$ -l h_rt=30:00:00\n"),
        )
        self.assertEqual(self.edit("#!/bin/bash\n", "01:00:00"), (False, "#!/bin/bash\n"))


def _load_driver(argv):
    """Import run_conv.py with the cluster config it reads stubbed out."""
    fake_config = types.ModuleType("gogophono.io_menu.config")
    fake_config.config = {"software": {
        "vasp_std": {"executable_cmd": "mpirun -n", "executable_name": "vasp_std"},
        "vasp_gam": {"executable_name": "vasp_gam"},
    }}
    path = (Path(__file__).resolve().parents[1] / "gogophono" / "templates"
            / "python_jobs" / "run_conv.py")
    spec = importlib.util.spec_from_file_location("run_conv", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"gogophono.io_menu.config": fake_config}), \
            mock.patch.object(sys, "argv", argv):
        spec.loader.exec_module(module)
    return module


class DriverTests(ConvArrayCase):
    def setUp(self):
        super().setUp()
        self.points = self.plan()
        cwd = os.getcwd()
        os.chdir(self.conv)
        self.addCleanup(os.chdir, cwd)
        self.driver = _load_driver(["run_conv.py", "8"])
        patcher = mock.patch.object(self.driver.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_vasp_commands(self):
        self.assertEqual(self.driver.VASP["std"], "mpirun -n 8 vasp_std")
        self.assertEqual(self.driver.VASP["gam"], "8 vasp_gam")
        self.assertEqual(_load_driver(["run_conv.py"]).VASP["std"], "mpirun -n vasp_std")

    def test_a_point_runs_in_its_folder_and_writes_the_csv(self):
        point = self.points[1]
        commands = []

        def vasp(command):
            commands.append(command)
            fake_run(".", point["kmesh"])

        with mock.patch.object(self.driver.os, "system", side_effect=vasp), \
                mock.patch("builtins.print"):
            self.assertTrue(self.driver.run_point(point, "[2/n]"))

        self.assertIn("vasp_std", commands[0])
        incar = (self.conv / point["dir"] / "INCAR").read_text()
        self.assertIn("ENCUT = 450.000", incar)
        self.assertIn("ISMEAR = 0", incar)
        self.assertIn("Gamma", (self.conv / point["dir"] / "KPOINTS").read_text())
        self.assertEqual(cp.finished_indices(self.conv, self.points), [2])
        self.assertTrue((self.conv / cp.CSV_NAME).is_file())

        # a second run of the same task does not start VASP again
        with mock.patch.object(self.driver.os, "system") as system, \
                mock.patch("builtins.print"):
            self.assertTrue(self.driver.run_point(point, "[2/n]"))
        system.assert_not_called()

    def test_a_failed_point_says_so_in_the_job_log(self):
        printed = []
        with mock.patch.object(self.driver.os, "system"), \
                mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(a)):
            self.assertFalse(self.driver.run_point(self.points[0], "[1/n]"))
        text = " ".join(str(a) for args in printed for a in args).lower()
        # the progress report's failure marker for this driver
        self.assertIn("error: job failed", text)
        self.assertEqual(Path.cwd(), self.conv)


if __name__ == "__main__":
    unittest.main()
