"""Collecting from unfinished runs, and what the progress checklist says.

Every collect step (convergence thresholds, the kappa mesh choice, the AMSET
factor comparison and transport results) holds back a structure whose runs
have not all finished, unless asked to include it; a result collected from
part of the runs on purpose is labelled, and asked for again once more runs
finish. The AMSET side is tested in test_amset_runs.CollectTests.
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from gogophono.convergence import conv_process
from gogophono.phono3py_calcs import phono3py_process as p3
from gogophono.tools import submission
from gogophono.workflow import status_report as sr
from gogophono.workflow import workflow as wf


def printed(out):
    return "".join(c.args[0] for c in out.call_args_list)


# ---------------------------------------------------------------------------
# convergence thresholds


def _sweep(relative):
    """A cutoff sweep with the given relative energies (meV/atom); the
    pressures are all within threshold."""
    cutoffs = [300 + 100 * i for i in range(len(relative))]
    return pd.DataFrame({
        "Cutoff [eV]": cutoffs,
        "nk_1": [4] * len(cutoffs), "nk_2": [4] * len(cutoffs), "nk_3": [4] * len(cutoffs),
        "relative E_0 [meV / atom]": relative,
        "relative_p_ext [kbar]": [0.1] * len(cutoffs),
    })


class FindConvValuesTests(unittest.TestCase):
    # 400 eV is within 1 meV/atom, 500 eV strays out again, 600 eV on is in
    RELATIVE = [5.0, 0.5, 2.0, 0.4, 0.0]

    def choose(self, safe_mode):
        with mock.patch.object(sys.stdout, "write"):
            return conv_process.find_conv_values(
                _sweep(self.RELATIVE), 1.0, 1.0, safe_mode
            )[0]

    def test_safe_mode_needs_every_finer_point_within_threshold(self):
        self.assertEqual(self.choose(True), 600.0)

    def test_without_safe_mode_the_first_point_within_threshold(self):
        # it used to run on to the last passing row - the reference itself
        self.assertEqual(self.choose(False), 400.0)

    def test_nothing_within_threshold(self):
        with mock.patch.object(sys.stdout, "write") as out:
            chosen = conv_process.find_conv_values(
                _sweep([5.0, 4.0, 3.0]), 1.0, 1.0, False
            )
        self.assertEqual(chosen, (None, None))
        self.assertIn("No value meets the condition", printed(out))


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)


class ConvergenceBatchTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.conv = self.tmp / "MgO" / sr.CONV_DIR_NAME
        self.conv.mkdir(parents=True)
        (self.conv / "convergence_test.csv").write_text("x\n1\n", encoding="utf-8")

    def run_batch(self, done, total, allow_partial=False):
        with mock.patch.object(
            sr, "convergence_status", return_value=("running", done, total)
        ), mock.patch.object(conv_process, "process_conv") as process, \
                mock.patch.object(sys.stdout, "write") as out:
            wf.batch_convergence_param_calc(self.tmp, True, 1.0, 1.0, allow_partial)
        return process, printed(out)

    def test_an_unfinished_sweep_is_held_back(self):
        process, text = self.run_batch(3, 9)
        process.assert_not_called()
        self.assertIn("1 held back", text)
        self.assertIn("MgO: 3 of 9 convergence points finished", text)

    def test_unless_asked_for(self):
        process, _ = self.run_batch(3, 9, allow_partial=True)
        process.assert_called_once()

    def test_a_finished_sweep_is_processed(self):
        process, text = self.run_batch(9, 9)
        process.assert_called_once()
        self.assertNotIn("Held back", text)

    def test_the_menu_is_told_which_ones(self):
        with mock.patch.object(
            sr, "convergence_status", return_value=("running", 3, 9)
        ):
            self.assertEqual(
                wf.unfinished_collects(self.tmp, "convergence"),
                [("MgO", "3 of 9 convergence points finished")],
            )


# ---------------------------------------------------------------------------
# the kappa mesh choice


class KappaBatchTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.struct = self.tmp / "alpha"
        self.opt = self.struct / "1_structure_optimisation"
        self.opt.mkdir(parents=True)
        (self.opt / "POSCAR.Opt").write_text("x", encoding="utf-8")
        self.phon3 = self.struct / p3.PHON3PY_DIR_NAME
        self.phon3.mkdir()
        (self.phon3 / "kappa-m888.hdf5").write_text("x", encoding="utf-8")
        # 12x12x12 was submitted too, but has no result yet
        p3._record_kappa_meshes(self.phon3, "rta", [[8, 8, 8], [12, 12, 12]])
        for patch in (
            mock.patch.object(wf, "_optimised_structure_dirs", return_value=[self.struct]),
            mock.patch.object(wf, "find_opt_final", return_value=self.opt),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_batch(self, allow_partial=False):
        with mock.patch.object(p3, "phono3py_kappa_collect", return_value=None) as collect, \
                mock.patch.object(sys.stdout, "write") as out:
            wf.batch_kappa_collect(self.tmp, 300.0, allow_partial=allow_partial)
        return collect, printed(out)

    def test_meshes_still_queued_hold_the_structure_back(self):
        collect, text = self.run_batch()
        collect.assert_not_called()
        self.assertIn("alpha: 1 submitted mesh(es) without a result (12x12x12)", text)
        self.assertEqual(
            wf.unfinished_collects(self.tmp, "kappa"),
            [("alpha", "1 submitted mesh(es) without a result (12x12x12)")],
        )

    def test_unless_asked_for(self):
        collect, _ = self.run_batch(allow_partial=True)
        collect.assert_called_once()

    def test_a_finished_sweep_is_collected(self):
        (self.phon3 / "kappa-m121212.hdf5").write_text("x", encoding="utf-8")
        collect, _ = self.run_batch()
        collect.assert_called_once()
        self.assertEqual(wf.unfinished_collects(self.tmp, "kappa"), [])


class KappaSelectionRecordTests(_Tmp):
    """The mesh choice records what it compared, and what it went without."""

    def setUp(self):
        super().setUp()
        self.opt = self.tmp / "1_structure_optimisation"
        self.opt.mkdir()
        self.phon3 = self.tmp / p3.PHON3PY_DIR_NAME
        self.phon3.mkdir()

    def write_kappa(self, n, kappa):
        import h5py
        import numpy as np

        with h5py.File(self.phon3 / p3._kappa_filename([n, n, n]), "w") as f:
            f.create_dataset("temperature", data=np.array([300.0]))
            f.create_dataset("kappa", data=np.array([[kappa] * 3 + [0.0] * 3]))
            f.create_dataset("mesh", data=np.array([n, n, n]))

    def test_files_compared_and_meshes_without_a_result(self):
        for n, kappa in ((8, 10.0), (10, 10.1), (12, 10.0)):
            self.write_kappa(n, kappa)
        p3._record_kappa_meshes(self.phon3, "rta", [[8, 8, 8], [10, 10, 10],
                                                    [12, 12, 12], [16, 16, 16]])
        with mock.patch.object(sys.stdout, "write") as out:
            p3.phono3py_kappa_collect(self.opt, 300.0)
        self.assertIn("1 submitted mesh(es) have no result yet (16x16x16)", printed(out))
        selection = p3.read_kappa_selection(self.opt)
        self.assertEqual(len(selection["files"]), 3)
        self.assertEqual(selection["unfinished_meshes"], [[16, 16, 16]])
        self.assertEqual(p3.kappa_files_since_selection(self.opt), [])
        # the missing mesh finishes: the choice did not see it
        self.write_kappa(16, 10.0)
        self.assertEqual(p3.kappa_files_since_selection(self.opt), ["kappa-m161616.hdf5"])


# ---------------------------------------------------------------------------
# the checklist


def _p3(**overrides):
    """A phono3py status with the force constants done and nothing run."""
    status = {
        "started": True, "displaced": True, "forces_done": True, "fc_done": True,
        "failed": False, "forces_unsent": False, "n_kappa": 0, "n_rta": 0,
        "n_queued": 0, "n_without": 0, "n_new": 0, "sweep_unsent": False,
        "selected": False, "exported": False, "disp_text": "", "force_text": "",
        "fc_text": "", "kappa_text": "RTA 4 mesh(es)", "selection_text": "pending",
    }
    status.update(overrides)
    return {"phonopy": {"force_sets": True}, "phono3py": status}


class Phono3pyStageTests(unittest.TestCase):
    def stage(self, **overrides):
        return sr._stage_phono3py(_p3(**overrides))

    def test_a_queued_sweep_is_running(self):
        stage = self.stage(n_queued=4)
        self.assertEqual((stage.tag, stage.then), ("run", "p3_collect"))
        self.assertIn("4 mesh(es) still queued or running, none finished", stage.text)

    def test_a_partly_finished_sweep_is_running(self):
        stage = self.stage(n_kappa=2, n_rta=2, n_queued=2)
        self.assertEqual(stage.tag, "run")

    def test_a_finished_sweep_is_to_do(self):
        # it used to stay "running" until a mesh had been chosen
        stage = self.stage(n_kappa=4, n_rta=4)
        self.assertEqual((stage.tag, stage.action), ("next", "p3_collect"))
        self.assertIn("RTA sweep finished", stage.text)

    def test_a_sweep_never_queued_is_to_do(self):
        stage = self.stage(sweep_unsent=True)
        self.assertEqual((stage.tag, stage.action), ("next", "p3_sweep"))
        self.assertIn(sr.NOT_SUBMITTED, stage.text)

    def test_force_calcs_never_queued_are_to_do(self):
        stage = self.stage(forces_done=False, fc_done=False, forces_unsent=True,
                           force_text=f"{sr.NOT_SUBMITTED} (dry run or refused submission)")
        self.assertEqual((stage.tag, stage.action), ("next", "p3_submit"))

    def test_a_choice_made_without_a_mesh_on_purpose_is_labelled(self):
        stage = self.stage(n_kappa=3, n_rta=3, n_queued=1, n_without=1,
                           selected=True, exported=True, selection_text="12x12x12 (converged)")
        self.assertEqual(stage.tag, "done")
        self.assertIn("chosen without 1 unfinished mesh(es)", stage.text)

    def test_a_mesh_finishing_after_the_choice_asks_for_it_again(self):
        stage = self.stage(n_kappa=4, n_rta=4, n_new=1, selected=True,
                           exported=True, selection_text="12x12x12 (converged)")
        self.assertEqual((stage.tag, stage.action), ("next", "p3_collect"))

    def test_meshes_submitted_after_the_choice_are_waited_for(self):
        stage = self.stage(n_kappa=4, n_rta=4, n_queued=2, selected=True,
                           exported=True, selection_text="12x12x12 (converged)")
        self.assertEqual((stage.tag, stage.then), ("run", "p3_collect"))


def _conv_status(**overrides):
    status = {
        "conv_text": "COMPLETE (9/9 tests)", "conv_n_done": 9, "conv_n_total": 9,
        "conv_record": None, "conv_done": True, "conv_failed": False,
        "proc_text": "DONE - k-points 4x4x4, ENCUT 500 eV", "processed": True,
        "screen": {"text": "", "relevant": False, "done": False, "needed": False,
                   "failed": False},
        "opt": {"selected_text": "not started", "others": []},
    }
    status.update(overrides)
    return status


class ConvergenceStageTests(unittest.TestCase):
    def stage(self, **overrides):
        return sr._stage_convergence(_conv_status(**overrides))

    def test_never_submitted_is_to_do_not_queued(self):
        stage = self.stage(
            conv_text=f"{sr.NOT_SUBMITTED} (dry run or refused submission)",
            conv_n_done=0, conv_n_total=None, conv_done=False, processed=False,
            proc_text="pending",
        )
        self.assertEqual((stage.tag, stage.action), ("next", "conv_resubmit"))

    def test_thresholds_from_part_of_the_sweep_are_labelled(self):
        stage = self.stage(
            conv_text="running (5/9 tests, 56%)", conv_n_done=5, conv_done=False,
            conv_record={"points_used": 5, "points_total": 9},
        )
        self.assertEqual(stage.tag, "done")
        self.assertIn("thresholds set from 5 of 9 points (the rest unfinished)", stage.text)

    def test_and_asked_for_again_once_more_points_finish(self):
        stage = self.stage(conv_record={"points_used": 5, "points_total": 9})
        self.assertEqual((stage.tag, stage.action), ("next", "conv_process"))
        self.assertIn("9 have finished now", stage.text)

    def test_thresholds_from_the_full_sweep_are_done(self):
        stage = self.stage(conv_record={"points_used": 9, "points_total": 9})
        self.assertEqual(stage.tag, "done")

    def test_the_record_counts_the_points_used(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        conv_process.write_processed_record(tmp, 5, 9)
        self.assertEqual(conv_process.read_processed_record(tmp),
                         {"points_used": 5, "points_total": 9})
        self.assertIsNone(conv_process.read_processed_record(tmp / "missing"))


class JobStateTextTests(_Tmp):
    """A job left with no output is queued only if it was handed over."""

    def test_force_calcs_and_born_run(self):
        script = self.tmp / "phonopy_born_VASP.sub"
        self.assertEqual(sr._unstarted_text(self.tmp, script.name),
                         f"{sr.NOT_SUBMITTED} (no job script)")
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        submission.record_submission(script, False, dry_run=True)
        self.assertEqual(sr._unstarted_text(self.tmp, script.name),
                         f"{sr.NOT_SUBMITTED} (dry run or refused submission)")
        submission.record_submission(script, True)
        self.assertEqual(sr._unstarted_text(self.tmp, script.name),
                         "queued / no output yet")


class ZtStageTests(_Tmp):
    def setUp(self):
        super().setUp()
        from gogophono.transport import zt

        self.zt = zt
        self.opt = self.tmp / "1_structure_optimisation"
        self.inputs = [zt.transport_csv_path(self.opt), zt.kappa_csv_path(self.opt)]
        for path in self.inputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        patch = mock.patch.object(sr, "find_opt_final", return_value=self.opt)
        patch.start()
        self.addCleanup(patch.stop)

    def stage(self, p3_tag="done", amset_tag="done"):
        return sr._stage_zt(
            {"optimised": True}, self.tmp,
            sr.Stage(p3_tag, "5 Phono3py (A)", ""), sr.Stage(amset_tag, "7 AMSET", ""),
        )

    def test_ready_when_both_stages_are_done(self):
        self.assertEqual(self.stage().action, "zt")

    def test_waits_while_a_stage_is_redone(self):
        stage = self.stage(amset_tag="next")
        self.assertEqual(stage.tag, "wait")
        self.assertIn("AMSET (7)", stage.text)

    def test_rebuilt_when_its_inputs_change(self):
        import os

        zt_csv = self.zt.zt_csv_path(self.opt)
        zt_csv.parent.mkdir(parents=True, exist_ok=True)
        zt_csv.write_text("x", encoding="utf-8")
        self.assertEqual(self.stage().tag, "done")
        later = zt_csv.stat().st_mtime + 60
        os.utime(self.inputs[0], (later, later))
        stage = self.stage()
        self.assertEqual((stage.tag, stage.action), ("next", "zt"))


if __name__ == "__main__":
    unittest.main()
