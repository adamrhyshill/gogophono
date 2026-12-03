"""Batch recovery and diagnostics of optimisations (Workflow -> Batch
optimisation, options 5-8), and the single-structure pieces they share:
restarting stalled optimisations, the relaxation sanity check, the ISYM=0
drift check and the ionic trajectory plots.
"""

import csv
import io
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import prompts
from gogophono.optimisation import opt_process
from gogophono.tools import submission
from gogophono.workflow import workflow

# importing main loads (and on a fresh install copies) the user's workflow
# config and VASP input templates; keep the tests away from the real home directory
with mock.patch("gogophono.io_menu.config.load_workflow_config"),         mock.patch("gogophono.io_menu.config.ensure_user_templates"):
    from gogophono import main


def _write(path, text="stub"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _opt(folder, finished=False, contcar=True, cycles=1):
    """An optimisation folder: Opt-NNN cycles (with a CONTCAR), inputs, and a
    POSCAR.Opt when ``finished``."""
    folder = Path(folder)
    for name in ("INCAR", "KPOINTS", "POTCAR", "POSCAR"):
        _write(folder / name)
    for n in range(1, cycles + 1):
        cycle = folder / f"Opt-{n:03d}"
        cycle.mkdir(parents=True, exist_ok=True)
        if contcar:
            _write(cycle / "CONTCAR", f"geometry {n}")
    if finished:
        _write(folder / "POSCAR.Opt")
    return folder


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        patcher = mock.patch("sys.stdout", io.StringIO())
        self.out = patcher.start()
        self.addCleanup(patcher.stop)


class LatestOptimisationTests(TempDirCase):
    def test_newest_stage_per_structure_and_molecule(self):
        _opt(self.tmp / "A" / "1_structure_optimisation", finished=True)
        a_new = _opt(self.tmp / "A" / "1A_structure_optimisation")
        b = _opt(self.tmp / "B" / "1_structure_optimisation", finished=True)
        gas = self.tmp / "Gas_mols"
        _opt(gas / "1_h2o_optimisation")
        h2o_new = _opt(gas / "1A_h2o_optimisation")
        co2 = _opt(gas / "1_co2_optimisation")
        # an optimisation-named folder inside a stage folder is not a structure's
        _opt(self.tmp / "A" / "2_phonopy_calcs" / "x" / "1_structure_optimisation")

        self.assertEqual(
            workflow.latest_optimisations(self.tmp),
            sorted([a_new, b, h2o_new, co2]),
        )

    def test_display_names(self):
        self.assertEqual(
            workflow.opt_display_name(self.tmp / "STO" / "1A_structure_optimisation"),
            "STO",
        )
        self.assertEqual(
            workflow.opt_display_name(
                self.tmp / "STO" / "Gas_mols" / "1_h2o_optimisation"
            ),
            "STO gas: h2o",
        )


class UnfinishedOptimisationTests(TempDirCase):
    def test_only_unfinished_ones_with_a_geometry_are_candidates(self):
        stalled = _opt(self.tmp / "A" / "1_structure_optimisation", cycles=2)
        _opt(self.tmp / "B" / "1_structure_optimisation", finished=True)
        # crashed before writing any geometry: nothing to continue from
        _opt(self.tmp / "C" / "1_structure_optimisation", contcar=False)
        # restarted already: the queued 1A (no output yet) is the newest stage
        _opt(self.tmp / "D" / "1_structure_optimisation")
        (self.tmp / "D" / "1A_structure_optimisation").mkdir()

        rows = workflow.unfinished_optimisations(self.tmp)

        self.assertEqual([r["opt_dir"] for r in rows], [stalled])
        self.assertEqual(rows[0]["name"], "A")
        self.assertIn("restart cycle 2", rows[0]["status"])

    def test_idle_time_comes_from_the_newest_cycle(self):
        opt = _opt(self.tmp / "A" / "1_structure_optimisation", cycles=2)
        old = time.time() - 3 * 86400
        os.utime(opt / "Opt-002" / "CONTCAR", (old, old))
        rows = workflow.unfinished_optimisations(self.tmp)
        self.assertEqual(rows[0]["idle"], "3 d")


class RestartTests(TempDirCase):
    def _patch_job_machinery(self, submitted=True):
        for target, value in (
            ("resolve_resources_for_poscar", lambda resources, poscar: resources),
            ("write_job_script", lambda *args: "#!/bin/bash\n"),
            ("submit_job", lambda path: submitted),
        ):
            patcher = mock.patch.object(opt_process.hpc, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(opt_process.vp, "check_poscar", lambda p: True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_restart_continues_from_the_latest_contcar_and_records_the_job(self):
        self._patch_job_machinery()
        opt = _opt(self.tmp / "A" / "1_structure_optimisation", cycles=2)

        new = opt_process.restart_optimisation(opt)

        self.assertEqual(new, self.tmp / "A" / "1A_structure_optimisation")
        self.assertEqual((new / "POSCAR").read_text(), "geometry 2")
        self.assertEqual(opt_process.optimisation_state(new), "submitted")

    def test_nothing_to_restart_from_returns_none(self):
        opt = _opt(self.tmp / "A" / "1_structure_optimisation", contcar=False)
        self.assertIsNone(opt_process.restart_optimisation(opt))
        self.assertFalse((self.tmp / "A" / "1A_structure_optimisation").exists())

    def test_batch_restart_counts_what_could_not_be_restarted(self):
        dirs = [self.tmp / "a", self.tmp / "b"]
        with mock.patch.object(
            opt_process, "restart_optimisation",
            side_effect=[self.tmp / "a1", None],
        ) as restart:
            made = workflow.batch_restart_optimisations(dirs, "resources")
        self.assertEqual(made, [self.tmp / "a1"])
        self.assertEqual(
            [c.args for c in restart.call_args_list],
            [(d, "resources") for d in dirs],
        )
        self.assertIn("1 restarted, 1 could not", self.out.getvalue())


class UnsymCheckStateTests(TempDirCase):
    def setUp(self):
        super().setUp()
        self.opt = _opt(self.tmp / "A" / "1_structure_optimisation", finished=True)

    def test_states_from_ready_through_done(self):
        self.assertEqual(opt_process.unsym_check_state(self.opt), "ready")

        script = _write(self.opt / opt_process.UNSYM_DIR_NAME / "unsym_check_VASP.sub")
        submission.record_submission(script, True)
        # queued: no OUTCAR yet, but it must not be submitted a second time
        self.assertEqual(opt_process.unsym_check_state(self.opt), "running")

        outcar = _write(self.opt / opt_process.UNSYM_DIR_NAME / "OUTCAR")
        with mock.patch.object(opt_process.vp, "check_complete", return_value=-1):
            self.assertEqual(opt_process.unsym_check_state(self.opt), "running")
        with mock.patch.object(opt_process.vp, "check_complete", return_value=1):
            self.assertEqual(opt_process.unsym_check_state(self.opt), "done")
        self.assertTrue(outcar.is_file())

    def test_a_refused_submission_is_ready_again(self):
        script = _write(self.opt / opt_process.UNSYM_DIR_NAME / "unsym_check_VASP.sub")
        submission.record_submission(script, False)
        self.assertEqual(opt_process.unsym_check_state(self.opt), "ready")

    def test_unfinished_optimisation_cannot_be_checked(self):
        (self.opt / "POSCAR.Opt").unlink()
        self.assertEqual(opt_process.unsym_check_state(self.opt), "unavailable")


def _metrics(**overrides):
    m = {
        "outcar": Path("Opt-001/OUTCAR"), "n_steps": 12, "max_force": 0.005,
        "drift": 0.001, "isym": None, "symmetrised": True, "ediffg": 0.01,
        "force_converged": True, "cell": {"dv": 2.0}, "cell_error": None,
    }
    m.update(overrides)
    return m


class BatchRelaxationCheckTests(TempDirCase):
    def test_problems_are_flagged_and_written_to_csv(self):
        for name in ("good", "loose", "swollen"):
            _opt(self.tmp / name / "1_structure_optimisation", finished=True)
        metrics = {
            "good": _metrics(),
            "loose": _metrics(max_force=0.05, force_converged=False),
            "swollen": _metrics(cell={"dv": 14.0}),
        }
        with mock.patch.object(
            opt_process, "relaxation_metrics",
            lambda opt_dir: metrics[Path(opt_dir).parent.name],
        ):
            rows = workflow.batch_relaxation_check(self.tmp)

        flags = {r["structure"]: r["flags"] for r in rows}
        self.assertEqual(flags["good"], "")
        self.assertEqual(flags["loose"], "forces NOT CONVERGED")
        self.assertEqual(flags["swollen"], "large volume change")
        with open(self.tmp / workflow.RELAXATION_CSV_NAME) as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)
        text = " ".join(self.out.getvalue().split())
        self.assertIn("1 of 3 look healthy; 2 flagged.", text)
        # the drift was symmetrised, so the raw-drift option is pointed out
        self.assertIn("Option 7", text)

    def test_single_structure_report_reads_the_same_metrics(self):
        opt = _opt(self.tmp / "A" / "1_structure_optimisation", finished=True)
        with mock.patch.object(
            opt_process, "relaxation_metrics",
            return_value=_metrics(
                force_converged=False, max_force=0.05,
                cell=None, cell_error="could not read cells (test)",
            ),
        ):
            opt_process.relaxation_sanity_check(opt)
        text = self.out.getvalue()
        self.assertIn("-> NOT CONVERGED", text)
        self.assertIn("Cell change       : could not read cells (test)", text)


class BatchUnsymCheckTests(TempDirCase):
    def test_submits_only_when_given_resources_and_tabulates_finished(self):
        done = _opt(self.tmp / "A" / "1_structure_optimisation", finished=True)
        ready = _opt(self.tmp / "B" / "1_structure_optimisation", finished=True)
        overview = {"done": [done], "running": [], "ready": [ready], "unavailable": []}
        results = {"max_force": 0.02, "drift": 0.004, "sym_drift": 0.0001}
        with mock.patch.object(
            opt_process, "unsym_results", return_value=results
        ), mock.patch.object(opt_process, "submit_unsym_check") as submit:
            workflow.batch_unsym_check(self.tmp, overview)
            submit.assert_not_called()
            rows = workflow.batch_unsym_check(self.tmp, overview, "resources")
            submit.assert_called_once_with(ready, "resources")
        self.assertEqual(rows[0]["raw_over_sym"], "40.0")
        self.assertTrue((self.tmp / workflow.UNSYM_CSV_NAME).is_file())


class BatchTrajectoryTests(TempDirCase):
    def test_every_newest_optimisation_is_plotted(self):
        a = _opt(self.tmp / "A" / "1_structure_optimisation", finished=True)
        b = _opt(self.tmp / "B" / "1_structure_optimisation")
        plotted = {a: a / "opt_trajectory.pdf", b: None}
        with mock.patch.object(
            opt_process, "plot_ionic_trajectory", lambda d: plotted[Path(d)]
        ):
            results = workflow.batch_plot_trajectories(self.tmp)
        self.assertEqual(dict(results), plotted)
        self.assertIn("Plotted 1 of 2", self.out.getvalue())


def _answers(*values):
    queue = list(values)

    def fake_input(prompt=""):
        value = queue.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    return fake_input


class MenuTests(TempDirCase):
    def setUp(self):
        super().setUp()
        for patcher in (
            mock.patch.object(prompts, "_use_toolkit", False),
            mock.patch.object(prompts, "clear_screen", mock.Mock()),
            mock.patch.object(main, "clear_screen", mock.Mock()),
            mock.patch.object(main, "prompt_job_resources", return_value="res"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, *values):
        patcher = mock.patch("builtins.input", _answers(*values))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_pick_numbered(self):
        self.answer("all", "", "1, 3-4", "9", "x", "2")
        self.assertEqual(main._pick_numbered(4, "? "), [0, 1, 2, 3])
        self.assertEqual(main._pick_numbered(4, "? "), [])
        self.assertEqual(main._pick_numbered(4, "? "), [0, 2, 3])
        # out of range, then not a number: asked again until valid
        self.assertEqual(main._pick_numbered(4, "? "), [1])

    def test_restart_only_the_picked_optimisations(self):
        first = _opt(self.tmp / "A" / "1_structure_optimisation")
        _opt(self.tmp / "B" / "1_structure_optimisation")
        third = _opt(self.tmp / "C" / "1_structure_optimisation")
        with mock.patch.object(workflow, "batch_restart_optimisations") as restart:
            self.answer("5", str(self.tmp), "1,3", "", "q")
            main.workflow_optimisation_menu()
        restart.assert_called_once_with([first, third], "res")

    def test_restart_nothing_picked_submits_nothing(self):
        _opt(self.tmp / "A" / "1_structure_optimisation")
        with mock.patch.object(workflow, "batch_restart_optimisations") as restart:
            self.answer("5", str(self.tmp), "", "", "q")
            main.workflow_optimisation_menu()
        restart.assert_not_called()

    def test_unsym_check_declined_reads_without_submitting(self):
        _opt(self.tmp / "A" / "1_structure_optimisation", finished=True)
        with mock.patch.object(workflow, "batch_unsym_check") as check:
            self.answer("7", str(self.tmp), "n", "", "q")
            main.workflow_optimisation_menu()
        overview, resources = check.call_args.args[1:]
        self.assertEqual(len(overview["ready"]), 1)
        self.assertIsNone(resources)


if __name__ == "__main__":
    unittest.main()
