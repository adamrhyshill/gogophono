"""Tests for resubmitting convergence tests that failed, stopped or never ran."""

import json
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.convergence import conv_process
from gogophono.io_menu import hpc_scripts as hpc
from gogophono.workflow import status_report as sr
from gogophono.workflow import workflow

SCRIPT = conv_process.CONV_SCRIPT_NAME
CSV_HEADER = '"Cutoff [eV]","nk_1","nk_2","nk_3"\n'


class ResubmitConvergenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        patcher = mock.patch.object(hpc, "submit_job", return_value=True)
        self.submit = patcher.start()
        self.addCleanup(patcher.stop)
        # the queue is unknown unless a test says otherwise
        patcher = mock.patch.object(hpc, "queued_jobs", return_value=None)
        self.queued_jobs = patcher.start()
        self.addCleanup(patcher.stop)

    def _conv(self, name, script=True, files=None):
        """A structure folder with a 0_convergence_test holding ``files``."""
        struct = self.tmp / name
        conv = struct / workflow.CONV_DIR_NAME
        conv.mkdir(parents=True)
        (struct / "POSCAR").write_text("poscar")
        (conv / "INCAR").write_text("ENCUT = 400\n")
        if script:
            (conv / SCRIPT).write_text("#!/bin/bash\n")
        for fname, text in (files or {}).items():
            (conv / fname).write_text(text)
        return conv

    def _rows(self, queue=None):
        with mock.patch("builtins.print"):
            rows = workflow.unfinished_convergence_tests(self.tmp, queue)
        return {r["name"]: r for r in rows}

    def test_known_queue_flags_queued_tests_and_names_the_stopped_ones(self):
        queued = self._conv("queued")
        self._conv("never_ran")
        self._conv("partial", files={
            "convergence_test.csv": CSV_HEADER + "400,2,2,2\n",
        })
        queue = {hpc._queue_key(queued): ["123"]}

        rows = self._rows(queue)

        self.assertEqual(rows["queued"]["in_queue"], ["123"])
        self.assertIn("in the queue (job 123)", rows["queued"]["status"])
        self.assertEqual(rows["never_ran"]["in_queue"], [])
        self.assertIn("not in the queue", rows["never_ran"]["status"])
        self.assertTrue(rows["partial"]["status"].startswith("stopped - 1 tests"))

    def test_a_test_still_in_the_queue_is_not_resubmitted(self):
        conv = self._conv("queued", files={"slurm-1.out": "ERROR: job failed\n"})
        self.queued_jobs.return_value = {hpc._queue_key(conv): ["77"]}

        with mock.patch("builtins.print"):
            self.assertFalse(conv_process.resume_convergence(conv))

        self.submit.assert_not_called()
        self.assertTrue((conv / "slurm-1.out").exists())  # logs left alone

    def test_lists_every_kind_of_unfinished_test(self):
        self._conv("failed", files={"slurm-1.out": "ERROR: job failed\n"})
        self._conv("prepared", files={
            SCRIPT + ".submitted": json.dumps({"submitted": False}),
        })
        self._conv("unknown")
        self._conv("no_script", script=False)
        self._conv("partial", files={
            "convergence_test.csv": CSV_HEADER + "400,2,2,2\n450,2,2,2\n",
        })
        self._conv("processed", files={
            "convergence_test.csv": CSV_HEADER + "400,2,2,2\n",
            "INCAR_CONV": "ENCUT = 400\n",
            "KPOINTS_CONV": "Automatic\n0\nGamma\n 2 2 2\n",
        })

        rows = self._rows()

        self.assertEqual(
            sorted(rows), ["failed", "no_script", "partial", "prepared", "unknown"]
        )
        self.assertIn("FAILED", rows["failed"]["status"])
        self.assertIn("never queued", rows["prepared"]["status"])
        self.assertIn("may still be queued", rows["unknown"]["status"])
        self.assertTrue(rows["no_script"]["needs_setup"])
        self.assertFalse(rows["failed"]["needs_setup"])
        self.assertTrue(rows["partial"]["status"].startswith("unfinished - 2 tests"))

    def test_resubmitting_a_failed_test_sets_its_logs_aside(self):
        conv = self._conv("failed", files={"slurm-1.out": "ERROR: job failed\n"})

        with mock.patch("builtins.print"):
            self.assertTrue(conv_process.resume_convergence(conv))

        # a test set up before points were planned: its script is sent whole
        self.submit.assert_called_once_with(conv / SCRIPT, ())
        self.assertFalse((conv / "slurm-1.out").exists())
        moved = list((conv / conv_process.FAILED_LOGS_DIR_NAME).glob("*/slurm-1.out"))
        self.assertEqual(len(moved), 1)
        # the new run is no longer reported as failed, and the submission is
        # recorded so a later scan knows it was queued
        self.assertNotIn("FAILED", sr.convergence_status(conv)[0])
        record = json.loads((conv / (SCRIPT + ".submitted")).read_text())
        self.assertTrue(record["submitted"])

    def test_new_resources_rewrite_the_job_script(self):
        conv = self._conv("stopped")
        resources = hpc.JobResources(8, "2-0", 2, auto=False)
        points = [
            {"index": i, "dir": f"p{i}", "cutoff": 400.0 + 50 * i,
             "kmesh": [2, 2, 2], "rho": 1.0}
            for i in (1, 2, 3)
        ]

        with mock.patch.object(
            hpc, "write_job_script", return_value="new script"
        ) as write, mock.patch.object(
            conv_process.conv_points, "plan_points", return_value=(points, [])
        ), mock.patch("builtins.print"):
            self.assertTrue(conv_process.resume_convergence(conv, resources))

        # rewritten as an array, one task per point
        write.assert_called_once_with(
            "run_conv.py", "VASP_conv", 8, "2-0", 2,
            array_size=3, array_throttle=conv_process.CONV_ARRAY_MAX_CONCURRENT,
        )
        self.assertTrue((conv / "run_conv.py").is_file())
        self.assertEqual((conv / SCRIPT).read_text(), "new script")
        self.submit.assert_called_once()

    def test_missing_job_script_needs_resources_to_set_up_again(self):
        conv = self._conv("no_script", script=False)
        resources = hpc.JobResources(8, "1-0", 1, auto=False)

        with mock.patch.object(
            conv_process, "conv_setup", return_value=True
        ) as setup, mock.patch("builtins.print"):
            self.assertFalse(conv_process.resume_convergence(conv))
            setup.assert_not_called()
            self.assertTrue(conv_process.resume_convergence(conv, resources))

        setup.assert_called_once_with(conv.parent / "POSCAR", resources)
        self.submit.assert_not_called()

    def test_batch_uses_setup_resources_only_where_there_is_no_script(self):
        with_script = self._conv("unknown")
        no_script = self._conv("no_script", script=False)
        setup_res = hpc.JobResources(4, "1-0", 1, auto=False)

        with mock.patch.object(
            conv_process, "resume_convergence", return_value=True
        ) as resume, mock.patch("builtins.print"):
            queued = workflow.batch_resubmit_convergence(
                [with_script, no_script], None, setup_res
            )

        self.assertEqual(queued, 2)
        # the queue is asked once for the batch (unknown here: {})
        self.queued_jobs.assert_called_once()
        resume.assert_has_calls([
            mock.call(with_script, None, {}), mock.call(no_script, setup_res, {}),
        ])

    def test_complete_test_is_not_resubmitted(self):
        conv = self._conv("done")
        with mock.patch.object(
            sr, "convergence_status", return_value=("COMPLETE (3/3 tests)", 3, 3)
        ), mock.patch("builtins.print"):
            self.assertFalse(conv_process.resume_convergence(conv))
        self.submit.assert_not_called()


SQUEUE_OUT = (
    "101|VASP_conv|RUNNING|1:02:03|1-00:00:00|node12|/scratch/u/SnSe_pnma/0_convergence_test\n"
    "102_[1-40]|phon|PENDING|0:00|12:00:00|(Priority)|/scratch/u/SnSe_pnma/2_phonopy_calcs\n"
)


class QueueTests(unittest.TestCase):
    def _squeue(self, stdout=SQUEUE_OUT, returncode=0, scheduler="SLURM"):
        run = mock.Mock(return_value=mock.Mock(stdout=stdout, returncode=returncode))
        return [
            mock.patch.object(hpc.sp, "run", run),
            mock.patch.object(hpc, "get_config", return_value={"type": scheduler}),
            mock.patch("getpass.getuser", return_value="u"),
        ], run

    def _with(self, patches, fn):
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return fn()

    def test_squeue_rows_are_parsed(self):
        patches, run = self._squeue()
        rows = self._with(patches, hpc.queue_rows)

        self.assertEqual([r["id"] for r in rows], ["101", "102_[1-40]"])
        self.assertEqual(rows[1]["reason"], "(Priority)")
        self.assertEqual(rows[0]["folder"], "/scratch/u/SnSe_pnma/0_convergence_test")
        self.assertEqual(run.call_args[0][0][:4], ["squeue", "-h", "-u", "u"])

    def test_jobs_are_matched_to_their_folder(self):
        patches, _ = self._squeue()
        queue = self._with(patches, hpc.queued_jobs)

        conv = "/scratch/u/SnSe_pnma/0_convergence_test"
        self.assertEqual(hpc.jobs_in(conv, queue), ["101"])
        self.assertEqual(hpc.jobs_in("/scratch/u/other", queue), [])
        self.assertEqual(hpc.jobs_in(conv, None), [])

    def test_queue_is_unknown_off_slurm_or_when_squeue_fails(self):
        patches, run = self._squeue(scheduler="SGE")
        self.assertIsNone(self._with(patches, hpc.queued_jobs))
        run.assert_not_called()

    def test_failing_squeue_means_unknown_not_empty(self):
        patches, _ = self._squeue(stdout="", returncode=1)
        self.assertIsNone(self._with(patches, hpc.queue_rows))

    def test_show_queue_prints_a_table_with_short_folders(self):
        patches, _ = self._squeue()
        printed = []
        patches.append(mock.patch(
            "builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a)))
        ))
        self.assertTrue(self._with(patches, hpc.show_queue))
        text = "\n".join(printed)
        self.assertIn("SnSe_pnma", text)
        self.assertIn("0_convergence_test", text)
        self.assertNotIn("/scratch/u/SnSe_pnma", text.replace("\\", "/"))
        self.assertIn("2 job(s): 1 pending, 1 running", text)


class ScriptWalltimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _walltime(self, text):
        path = self.tmp / "job.sub"
        path.write_text(text)
        return hpc.script_walltime(path)

    def test_every_directive_form_is_read(self):
        self.assertEqual(self._walltime("#!/bin/bash\n#SBATCH --time=3-00:00:00\n"), "3-00:00:00")
        self.assertEqual(self._walltime("#SBATCH -t 12:00:00\n"), "12:00:00")
        self.assertEqual(self._walltime("#$ -l h_rt=24:00:00\n"), "24:00:00")
        self.assertIsNone(self._walltime("#!/bin/bash\necho hi\n"))
        self.assertIsNone(hpc.script_walltime(self.tmp / "missing.sub"))

    def test_auto_walltime_text_follows_the_config(self):
        with mock.patch.object(hpc, "_resource_model", return_value={
            "default_walltime": "2-00:00:00", "walltime_per_atom_min": 0,
        }):
            self.assertEqual(hpc.auto_walltime_text(), "a walltime of 2-00:00:00")
        with mock.patch.object(hpc, "_resource_model", return_value={
            "default_walltime": "2-00:00:00", "walltime_per_atom_min": 2,
            "walltime_base_min": 30, "max_walltime": "3-00:00:00",
        }):
            self.assertIn("2 min per atom (at most 3-00:00:00)", hpc.auto_walltime_text())


class ConfigReloadTests(unittest.TestCase):
    """An edit to workflow_config.yaml is picked up without a restart."""

    def setUp(self):
        from gogophono.io_menu import config as cfg

        self.cfg = cfg
        names = ("_all_configs", "_system_name", "_config", "_config_stamp", "_bad_stamp")
        saved = {n: getattr(cfg, n) for n in names}
        self.addCleanup(lambda: [setattr(cfg, n, v) for n, v in saved.items()])
        for n in names:
            setattr(cfg, n, None)
        self.stamp = [("a",)]
        self.files = [{"box": {"type": "SLURM", "resources": {"default_walltime": "1-00:00:00"}}}]
        for target, fn in (
            ("_config_files_stamp", lambda: tuple(self.stamp)),
            ("load_workflow_config", self._load),
            ("detect_system", lambda configs: "box"),
        ):
            p = mock.patch.object(cfg, target, side_effect=fn)
            p.start()
            self.addCleanup(p.stop)
        self.loads = 0

    def _load(self):
        self.loads += 1
        result = self.files[0]
        if isinstance(result, Exception):
            raise result
        return result

    def _walltime(self):
        with mock.patch("builtins.print"):
            return self.cfg.get_config()["resources"]["default_walltime"]

    def test_unchanged_file_is_not_read_again(self):
        self._walltime()
        self._walltime()
        self.assertEqual(self.loads, 1)

    def test_edited_file_is_read_again(self):
        self.assertEqual(self._walltime(), "1-00:00:00")
        self.files[0] = {"box": {"type": "SLURM", "resources": {"default_walltime": "12:00:00"}}}
        self.stamp[0] = ("b",)
        self.assertEqual(self._walltime(), "12:00:00")

    def test_a_broken_edit_keeps_the_old_settings_and_warns_once(self):
        self._walltime()
        self.files[0] = ValueError("bad yaml")
        self.stamp[0] = ("b",)
        with mock.patch("builtins.print") as printed:
            self.assertEqual(self.cfg.get_config()["resources"]["default_walltime"], "1-00:00:00")
            self.cfg.get_config()
        warnings = [c for c in printed.call_args_list if "could not be read" in str(c)]
        self.assertEqual(len(warnings), 1)


class GlobalKeyTests(unittest.TestCase):
    def setUp(self):
        from gogophono.io_menu import prompts

        self.prompts = prompts
        saved = dict(prompts._global_keys)
        self.addCleanup(lambda: (prompts._global_keys.clear(),
                                 prompts._global_keys.update(saved)))
        prompts.menu_title("Test menu", show=False)
        prompts.register("1", "First")

    def _choose(self, answers):
        with mock.patch.object(self.prompts, "ask", side_effect=answers), \
                mock.patch.object(self.prompts, "clear_screen"), \
                mock.patch("builtins.print"):
            return self.prompts.menu_choice("Choose: ")

    def test_global_key_runs_in_place_then_asks_again(self):
        action = mock.Mock()
        self.prompts.register_global_key("j", action)

        # j, Enter once its output is read, then the menu's own option
        self.assertEqual(self._choose(["j", "", "1"]), "1")
        action.assert_called_once()

    def test_menu_is_drawn_again_after_each_use_of_the_key(self):
        import io

        prompts = self.prompts
        prompts.register_global_key("j", lambda: print("QUEUE TABLE"))
        answers = iter(["j", "", "j", "", "1"])
        clears = []

        def ask(message=""):
            prompts._stop_recording()  # as the real ask does
            return next(answers)

        out = io.StringIO()
        with mock.patch.object(prompts, "ask", side_effect=ask),                 mock.patch.object(prompts, "_clear", side_effect=lambda: clears.append(out.tell())),                 mock.patch.object(prompts, "tprint", lambda *a, **k: print("BANNER")),                 mock.patch.object(sys, "stdout", out):
            # a menu loop: clear, draw, ask
            prompts.clear_screen()
            prompts.menu_title("Test menu")
            prompts.item("1. First")
            self.assertEqual(prompts.menu_choice("Choose: "), "1")
        text = out.getvalue()

        # cleared before the first draw, after each queue display, and once
        # the option is chosen
        self.assertEqual(len(clears), 4)
        # each redraw is the whole menu, banner included, and nothing else
        after_second = text[clears[2]:clears[3]]
        first_draw = text[:text.index("\nQUEUE TABLE")]
        self.assertEqual(after_second, first_draw)
        self.assertIn("1. First", after_second)
        self.assertNotIn("QUEUE TABLE", after_second)
        self.assertEqual(text.count("QUEUE TABLE"), 2)
        # recording stopped: stdout is the real one again
        self.assertNotIsInstance(sys.stdout, prompts._ScreenRecorder)

    def test_another_menus_screen_is_never_redrawn(self):
        prompts = self.prompts
        prompts._last_screen = ("Some other menu", "OTHER MENU")
        prompts.register_global_key("j", mock.Mock())
        with mock.patch.object(prompts, "ask", side_effect=["j", "", "1"]),                 mock.patch.object(prompts, "_clear") as clear,                 mock.patch.object(prompts, "clear_screen"),                 mock.patch("builtins.print"):
            self.assertEqual(prompts.menu_choice("Choose: "), "1")
        clear.assert_not_called()

    def test_a_menu_that_uses_the_key_keeps_it(self):
        action = mock.Mock()
        self.prompts.register_global_key("j", action)
        self.prompts.register("j", "Menu's own j")

        self.assertEqual(self._choose(["j"]), "j")
        action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
