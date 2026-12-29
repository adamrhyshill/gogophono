"""Resubmitting displacement force runs that stopped part way.

A force-run array can stop before every displacement has run (a walltime
kill, a cancelled job, a split array whose later part was refused). These
tests check that only the unfinished displacements go back in, as the same
array tasks, that the finished ones are kept, and that the batch listing and
the progress report point at the resubmission. Nothing is submitted: the
scheduler calls are mocked.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.test_phonopy_workflow import STO_POSCAR, _write  # stubs heavy deps
from gogophono.io_menu import hpc_scripts as hpc
from gogophono.phonopy_calcs import phonopy_process as pp
from gogophono.phono3py_calcs import phono3py_process as p3
from gogophono.tools import submission
from gogophono.workflow import status_report as sr
from gogophono.workflow import workflow

DONE_OUTCAR = "...\n Voluntary context switches:  12\n"


def _script(n, offset=0, throttle=20):
    """A force-run array script as _write_array_scripts writes one."""
    offset_arg = f" --offset={offset}" if offset else ""
    return (
        "#!/bin/bash\n"
        f"#SBATCH --array=1-{n}%{throttle}\n"
        "#SBATCH -t 1-00:00:00\n"
        f"python run_phon_sp.py{offset_arg}\n"
    )


class ForceResubmitFixture(unittest.TestCase):
    N_DISP = 20

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.struct = self.tmp / "STO"
        _write(self.struct / "1_structure_optimisation" / "POSCAR.Opt", STO_POSCAR)
        self.phon = self.struct / pp.PHON_DIR_NAME
        for name in ("INCAR", "POTCAR", "KPOINTS", "phonopy_disp.yaml"):
            _write(self.phon / name)
        _write(self.phon / "POSCAR", STO_POSCAR)
        for i in range(1, self.N_DISP + 1):
            _write(self.phon / f"POSCAR-{i:03d}", STO_POSCAR)
        # every scheduler call is SLURM's, and nothing reaches a real queue
        for target, value in (("_scheduler", "SLURM"), ("queued_jobs", {})):
            patcher = mock.patch.object(hpc, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.submitted = []

        def submit(path, extra_args=()):
            self.submitted.append((Path(path).name, list(extra_args)))
            return "4242"

        patcher = mock.patch.object(hpc, "submit_job", side_effect=submit)
        patcher.start()
        self.addCleanup(patcher.stop)

    def finish(self, *nums):
        for n in nums:
            _write(self.phon / f"disp-{n:03d}" / "OUTCAR", DONE_OUTCAR)

    def start(self, *nums, text="partial run\n"):
        for n in nums:
            _write(self.phon / f"disp-{n:03d}" / "OUTCAR", text)

    def quiet(self):
        return mock.patch("builtins.print")


class ReportTests(ForceResubmitFixture):
    def test_counts_finished_failed_started_and_never_started_runs(self):
        self.finish(*range(1, 11))
        self.start(11)
        self.start(12, text="VERY BAD NEWS! internal error in subroutine\n")
        _write(self.phon / "slurm-99_13.out", "CANCELLED AT x DUE TO TIME LIMIT")
        report = pp.force_run_report(self.phon)
        self.assertEqual(report["n_disp"], 20)
        self.assertEqual(report["missing"], list(range(11, 21)))
        self.assertEqual(report["started"], [11, 12])
        self.assertEqual(report["failed"], [12])
        self.assertTrue(report["timed_out"])
        self.assertEqual(
            pp.describe_force_runs(report),
            "10/20 finished; 1 failed, 1 started but unfinished, 8 never "
            "started; some ran out of time",
        )


class ResubmitTests(ForceResubmitFixture):
    def test_only_the_unfinished_tasks_are_resubmitted(self):
        _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        self.finish(*range(1, 12))
        with self.quiet():
            self.assertTrue(pp.phonopy_forces_resubmit(self.phon))
        self.assertEqual(
            self.submitted, [("phonopy_forces_VASP.sub", ["--array=12-20"])]
        )
        # the resubmission is recorded beside the script, with its job ID
        record = json.loads(
            (self.phon / ("phonopy_forces_VASP.sub" + submission.RECORD_SUFFIX))
            .read_text()
        )
        self.assertTrue(record["submitted"])
        self.assertEqual(record["job_id"], "4242")

    def test_a_split_array_resubmits_each_part_s_own_tasks(self):
        _write(self.phon / "phonopy_forces_VASP_part1of2.sub", _script(10, 0, 10))
        _write(self.phon / "phonopy_forces_VASP_part2of2.sub", _script(10, 10, 10))
        self.finish(*(n for n in range(1, 12) if n != 5))
        with self.quiet():
            self.assertTrue(pp.phonopy_forces_resubmit(self.phon))
        self.assertEqual(self.submitted, [
            ("phonopy_forces_VASP_part1of2.sub", ["--array=5"]),
            ("phonopy_forces_VASP_part2of2.sub", ["--array=2-10"]),
        ])

    def test_a_part_with_nothing_left_is_not_submitted(self):
        _write(self.phon / "phonopy_forces_VASP_part1of2.sub", _script(10, 0, 5))
        _write(self.phon / "phonopy_forces_VASP_part2of2.sub", _script(10, 10, 5))
        self.finish(*range(1, 11))
        with self.quiet():
            pp.phonopy_forces_resubmit(self.phon)
        # the part's own concurrency cap (read from its script) still holds
        self.assertEqual(
            self.submitted, [("phonopy_forces_VASP_part2of2.sub", ["--array=1-10%5"])]
        )

    def test_unfinished_runs_and_failure_logs_are_set_aside(self):
        _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        self.finish(*range(1, 11))
        self.start(11, 12)
        _write(self.phon / "slurm-99_11.out", "DUE TO TIME LIMIT")
        _write(self.phon / "slurm-99_1.out", "all fine")
        with self.quiet():
            pp.phonopy_forces_resubmit(self.phon)
        aside = list((self.phon / "failed_logs").iterdir())
        self.assertEqual(len(aside), 1)
        moved = sorted(p.name for p in aside[0].iterdir())
        self.assertEqual(moved, ["disp-011", "disp-012", "slurm-99_11.out"])
        self.assertTrue((self.phon / "disp-010" / "OUTCAR").is_file())
        self.assertTrue((self.phon / "slurm-99_1.out").is_file())
        # the report no longer calls the stage failed: the new runs are judged
        # by their own output
        self.assertFalse(sr.phonopy_status(self.struct)["forces_failed"])

    def test_a_dry_run_moves_nothing_and_keeps_the_record(self):
        script = _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        submission.record_submission(script, True, job_id="1")
        self.finish(*range(1, 11))
        self.start(11)
        with self.quiet() as printed:
            self.assertTrue(pp.phonopy_forces_resubmit(self.phon, dry_run=True))
        self.assertEqual(self.submitted, [])
        self.assertTrue((self.phon / "disp-011").is_dir())
        self.assertFalse((self.phon / "failed_logs").exists())
        self.assertEqual(submission.job_state(self.phon, "*.sub"), "submitted")
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("--array=11-20", text)

    def test_a_job_still_in_the_queue_is_left_alone(self):
        _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        queue = {hpc._queue_key(self.phon): ["777"]}
        with self.quiet():
            self.assertFalse(pp.phonopy_forces_resubmit(self.phon, queue=queue))
        self.assertEqual(self.submitted, [])

    def test_nothing_to_do_when_every_run_finished(self):
        _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        self.finish(*range(1, 21))
        with self.quiet():
            self.assertFalse(pp.phonopy_forces_resubmit(self.phon))
        self.assertEqual(self.submitted, [])

    def test_without_a_script_it_asks_for_resources(self):
        with self.quiet() as printed:
            self.assertFalse(pp.phonopy_forces_resubmit(self.phon))
        self.assertEqual(self.submitted, [])
        text = "\n".join(str(c.args[0]) for c in printed.call_args_list if c.args)
        self.assertIn("give job resources", text)

    def test_new_resources_rewrite_the_scripts_and_drop_stale_parts(self):
        _write(self.phon / "phonopy_forces_VASP_part1of2.sub", _script(10, 0, 10))
        _write(self.phon / "phonopy_forces_VASP_part2of2.sub", _script(10, 10, 10))
        self.finish(*range(1, 16))
        resources = hpc.JobResources(64, "2-00:00:00", 1)
        with mock.patch.object(pp, "prepare_force_inputs", return_value=resources), \
                mock.patch.object(hpc, "max_array_size", return_value=1000), \
                mock.patch.object(
                    hpc, "write_job_script",
                    lambda job, name, cores, time, nodes, array_size=None,
                    array_throttle=None: _script(array_size, 0, array_throttle),
                ), self.quiet():
            self.assertTrue(pp.phonopy_forces_resubmit(self.phon, resources))
        self.assertEqual(
            sorted(p.name for p in pp.force_scripts(self.phon, "phonopy_forces_VASP")),
            ["phonopy_forces_VASP.sub"],
        )
        self.assertEqual(
            self.submitted, [("phonopy_forces_VASP.sub", ["--array=16-20"])]
        )

    def test_phono3py_resubmission_updates_its_submission_record(self):
        phon3 = self.struct / p3.PHON3PY_DIR_NAME
        shutil.copytree(self.phon, phon3)
        _write(phon3 / "phono3py_forces_VASP.sub", _script(20))
        (phon3 / "phonopy_forces_VASP.sub").unlink(missing_ok=True)
        _write(phon3 / p3.FORCES_SUBMIT_RECORD, json.dumps({"submitted": False}))
        with self.quiet():
            self.assertTrue(p3.phono3py_forces_resubmit(phon3))
        self.assertEqual(self.submitted, [("phono3py_forces_VASP.sub", ["--array=1-20"])])
        record = json.loads((phon3 / p3.FORCES_SUBMIT_RECORD).read_text())
        self.assertTrue(record["submitted"])
        self.assertEqual(record["n_displacements"], 20)


class BatchTests(ForceResubmitFixture):
    def test_lists_structures_with_unfinished_runs(self):
        _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        self.finish(*range(1, 12))
        # a structure whose forces are collected is not looked at
        done = self.tmp / "MgO"
        _write(done / "1_structure_optimisation" / "POSCAR.Opt", STO_POSCAR)
        _write(done / pp.PHON_DIR_NAME / "phonopy_disp.yaml")
        _write(done / pp.PHON_DIR_NAME / "POSCAR-001")
        _write(done / pp.PHON_DIR_NAME / "FORCE_SETS")
        with self.quiet():
            rows = workflow.unfinished_force_runs(self.tmp, "phonopy", {})
        self.assertEqual([r["name"] for r in rows], ["STO"])
        self.assertEqual(rows[0]["status"], "11/20 finished; 9 never started")
        self.assertFalse(rows[0]["needs_scripts"])
        self.assertEqual(rows[0]["in_queue"], [])

        with self.quiet(), mock.patch.object(workflow, "progress", lambda it, **k: it):
            self.assertEqual(
                workflow.batch_resubmit_force_runs([r["folder"] for r in rows]), 1
            )
        self.assertEqual(
            self.submitted, [("phonopy_forces_VASP.sub", ["--array=12-20"])]
        )

    def test_a_structure_in_the_queue_is_flagged(self):
        _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        queue = {hpc._queue_key(self.phon): ["777"]}
        with self.quiet():
            rows = workflow.unfinished_force_runs(self.tmp, "phonopy", queue)
        self.assertEqual(rows[0]["in_queue"], ["777"])
        self.assertIn("in the queue (job 777)", rows[0]["status"])


class ProgressReportTests(ForceResubmitFixture):
    def stage(self):
        status = {"optimised": True, "phonopy": sr.phonopy_status(self.struct)}
        return sr._stage_phonons(status, replaced=None)

    def test_failed_force_runs_point_at_the_resubmission(self):
        script = _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        submission.record_submission(script, True)
        self.finish(*range(1, 11))
        self.start(11, text="VERY BAD NEWS!\n")
        stage = self.stage()
        self.assertEqual(stage.tag, "fail")
        self.assertEqual(stage.action, "phon_resubmit")
        self.assertIn("Workflow 3 > 6", stage.line())

    def test_unfinished_force_runs_say_how_to_carry_on_if_stopped(self):
        script = _write(self.phon / "phonopy_forces_VASP.sub", _script(20))
        submission.record_submission(script, True)
        self.finish(*range(1, 12))
        stage = self.stage()
        self.assertEqual(stage.tag, "run")
        self.assertTrue(any("Workflow 3 > 6" in d for d in stage.details))


if __name__ == "__main__":
    unittest.main()
