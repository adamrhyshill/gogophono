"""Tests for running AMSET from its own environment (gogophono.tools.amset_cli).

AMSET is never imported: these check which command is run, with which
environment, and that the electrical stage goes through it.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.tools import amset_cli

SEPARATE = {"software": {"amset": {"executable_name": "~/envs/amset/bin/amset"}}}


class CommandTests(unittest.TestCase):
    def test_default_is_amset_on_the_path(self):
        self.assertEqual(amset_cli.command({}), ["amset"])
        self.assertIsNone(amset_cli.configured_command({"software": {}}))

    def test_configured_path_is_expanded(self):
        self.assertEqual(
            amset_cli.command(SEPARATE),
            [os.path.expanduser("~/envs/amset/bin/amset")],
        )

    def test_command_with_arguments(self):
        config = {"software": {"amset": {"executable_name": "conda run -n amset amset"}}}
        self.assertEqual(amset_cli.command(config), ["conda", "run", "-n", "amset", "amset"])

    def test_blank_entry_falls_back(self):
        config = {"software": {"amset": {"executable_name": "  "}}}
        self.assertEqual(amset_cli.command(config), ["amset"])

    def test_no_detected_system_falls_back(self):
        with mock.patch(
            "gogophono.io_menu.config.get_config", side_effect=RuntimeError("no system")
        ):
            self.assertEqual(amset_cli.command(), ["amset"])


class EnvironmentTests(unittest.TestCase):
    def test_same_environment_is_inherited(self):
        self.assertIsNone(amset_cli.environment({}))
        env = amset_cli.environment({}, {"MPLBACKEND": "Agg"})
        self.assertEqual(env["MPLBACKEND"], "Agg")

    def test_separate_environment_drops_gogophonos_python_settings(self):
        with mock.patch.dict(
            os.environ, {"PYTHONPATH": "/gogophono/site", "PYTHONHOME": "/x"}
        ):
            env = amset_cli.environment(SEPARATE, {"MPLBACKEND": "Agg"})
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PYTHONHOME", env)
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertEqual(env["MPLBACKEND"], "Agg")
        self.assertIn("PATH", env)

    def test_run_uses_command_and_environment(self):
        with mock.patch.object(amset_cli.sp, "run") as run:
            amset_cli.run(["wave"], cwd="here", config=SEPARATE)
        args, kwargs = run.call_args
        self.assertEqual(args[0], [os.path.expanduser("~/envs/amset/bin/amset"), "wave"])
        self.assertEqual(kwargs["cwd"], "here")
        self.assertEqual(kwargs["env"]["PYTHONNOUSERSITE"], "1")


class CheckTests(unittest.TestCase):
    def test_missing_command_explains_the_setting(self):
        with mock.patch.object(amset_cli.sp, "run", side_effect=FileNotFoundError):
            ok, message = amset_cli.check(SEPARATE)
        self.assertFalse(ok)
        self.assertIn("executable_name", message)

    def test_broken_environment_reports_the_last_line(self):
        error = subprocess.CalledProcessError(
            1, ["amset"], output="", stderr="Traceback...\nImportError: numpy\n"
        )
        with mock.patch.object(amset_cli.sp, "run", side_effect=error):
            ok, message = amset_cli.check(SEPARATE)
        self.assertFalse(ok)
        self.assertIn("ImportError: numpy", message)

    def test_working_command(self):
        with mock.patch.object(amset_cli.sp, "run"):
            ok, _ = amset_cli.check(SEPARATE)
        self.assertTrue(ok)

    def test_describe_flags_a_missing_path(self):
        config = {"software": {"amset": {"executable_name": "/no/such/env/bin/amset"}}}
        self.assertIn("NOT FOUND", amset_cli.describe(config))
        self.assertIn("on the PATH", amset_cli.describe({}))


class ElectricalStageTests(unittest.TestCase):
    """The deformation read goes through the configured command."""

    def test_deform_read_runs_the_configured_amset(self):
        from gogophono.tensors import electrical

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        opt = tmp / "STO" / "1_structure_optimisation"
        opt.mkdir(parents=True)
        folder = tmp / "STO" / electrical.ELEC_DIR_NAME / electrical.DEFORM_DIR
        done = " Voluntary context switches: 1\n"
        for n in ("00", "01"):
            (folder / f"disp-{n}").mkdir(parents=True)
            (folder / f"disp-{n}" / "OUTCAR").write_text(done)
            (folder / f"POSCAR-{n}").write_text("x")
        calls = []

        def run(args, cwd=None, env=None, **kw):
            calls.append((args, env))
            (Path(cwd) / "deformation.h5").write_text("h5")
            return mock.Mock(stdout="ok")

        with mock.patch("gogophono.io_menu.config.get_config", return_value=SEPARATE), \
                mock.patch.object(amset_cli.sp, "run", run), \
                mock.patch.dict(os.environ, {"PYTHONPATH": "/gogophono/site"}):
            self.assertIsNotNone(electrical.deformation_collect(opt))
        args, env = calls[0]
        self.assertEqual(args[0], os.path.expanduser("~/envs/amset/bin/amset"))
        self.assertEqual(args[1:3], ["deform", "read"])
        self.assertNotIn("PYTHONPATH", env)


class SettingsDisplayTests(unittest.TestCase):
    def test_amset_row_in_the_summary(self):
        from gogophono.io_menu import config_tools

        lines = config_tools.settings_summary(
            {"type": "SLURM", **SEPARATE}, "csf3", settings_path="x", template_dir="y"
        )
        text = "\n".join(lines)
        self.assertIn("~/envs/amset/bin/amset", text)
        self.assertIn("its own environment", text)


if __name__ == "__main__":
    unittest.main()
