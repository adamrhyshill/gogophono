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


def _fake_exe(prefix):
    exe = amset_cli.env_executable(prefix)
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("#!/bin/sh\n")
    return exe


class Isolated(unittest.TestCase):
    """Every test gets an empty home folder, no conda and no ``amset`` on the
    PATH, so the real machine's installs and saved settings are never seen."""

    on_path = ()

    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        which = lambda name, *a, **k: (
            f"/usr/bin/{name}" if name in self.on_path else None
        )
        for patcher in (
            mock.patch.object(Path, "home", return_value=self.home),
            mock.patch.object(amset_cli.shutil, "which", side_effect=which),
            mock.patch.object(amset_cli, "_conda_env_list", return_value=[]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)


class CommandTests(Isolated):
    def test_default_is_plain_amset(self):
        self.assertEqual(amset_cli.command({}), ["amset"])
        self.assertIsNone(amset_cli.configured_command({"software": {}}))
        self.assertEqual(amset_cli.source({}), "none")

    def test_configured_path_is_expanded(self):
        self.assertEqual(
            amset_cli.command(SEPARATE),
            [os.path.expanduser("~/envs/amset/bin/amset")],
        )
        self.assertEqual(amset_cli.source(SEPARATE), "config")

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


class SavedSettingsTests(Isolated):
    def test_saved_command_is_used_and_config_wins(self):
        exe = _fake_exe(self.home / "amset-env")
        path = amset_cli.save(exe, "test")
        self.assertTrue(path.is_relative_to(self.home))
        self.assertTrue(path.read_text().startswith("# Written by gogophono"))
        self.assertEqual(amset_cli.command({}), [str(exe)])
        self.assertEqual(amset_cli.source({}), "saved")
        self.assertTrue(amset_cli.available({}))
        self.assertIn("set up by gogophono", amset_cli.describe({}))
        # an entry in workflow_config.yaml overrides the saved one
        self.assertEqual(amset_cli.source(SEPARATE), "config")

    def test_saved_path_with_spaces_is_kept_whole(self):
        exe = _fake_exe(self.home / "My Programs" / "amset env")
        amset_cli.save(exe, "test")
        self.assertEqual(amset_cli.command({}), [str(exe)])
        self.assertIn("[found]", amset_cli.describe({}))

    def test_saved_command_runs_isolated(self):
        amset_cli.save(_fake_exe(self.home / "env"), "test")
        self.assertTrue(amset_cli.isolated({}))
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/x"}):
            self.assertNotIn("PYTHONPATH", amset_cli.environment({}))

    def test_damaged_file_is_ignored(self):
        path = amset_cli.saved_settings_path()
        path.parent.mkdir(parents=True)
        for text in ("not json at all", "[1, 2]", '{"executable_name": ""}'):
            path.write_text(text)
            self.assertIsNone(amset_cli.configured_command({}))


class DetectTests(Isolated):
    def test_finds_conda_style_env_and_saves_it(self):
        exe = _fake_exe(self.home / "miniconda3" / "envs" / "amset")
        _fake_exe(self.home / "miniconda3" / "envs" / "broken")
        with mock.patch.object(
            amset_cli, "check_command",
            side_effect=lambda cmd, timeout=120: ("amset" in cmd[0].split(os.sep)[-3], ""),
        ):
            self.assertEqual(amset_cli.candidates()[0], exe)
            self.assertEqual(amset_cli.command({}), [str(exe)])
        self.assertEqual(amset_cli.source({}), "saved")

    def test_no_search_when_amset_is_on_the_path(self):
        self.on_path = ("amset",)
        with mock.patch.object(amset_cli, "detect") as detect:
            self.assertEqual(amset_cli.command({}), ["amset"])
        detect.assert_not_called()
        self.assertEqual(amset_cli.source({}), "path")
        self.assertIn("on the PATH", amset_cli.describe({}))

    def test_nothing_found(self):
        self.assertIsNone(amset_cli.detect())
        self.assertFalse(amset_cli.available({}))
        self.assertIn("Set up AMSET", amset_cli.describe({}))


class InstallTests(Isolated):
    def test_conda_route_uses_conda_forge_prebuilt(self):
        self.on_path = ("mamba", "conda")
        route, steps = amset_cli.install_plan(self.home / "env")
        self.assertEqual(route, "conda")
        self.assertEqual(len(steps), 1)
        self.assertIn("mamba", steps[0][0])
        self.assertIn("conda-forge", steps[0])
        self.assertIn("--override-channels", steps[0])

    def test_pip_route_without_conda(self):
        route, steps = amset_cli.install_plan(self.home / "env")
        self.assertEqual(route, "pip")
        self.assertEqual(steps[0][1:3], ["-m", "venv"])
        self.assertEqual(steps[-1][-1], "amset")

    def test_diagnose(self):
        self.assertIn("internet", amset_cli.diagnose("CondaHTTPError: HTTP 000"))
        self.assertIn("space", amset_cli.diagnose("OSError: Disk quota exceeded"))
        self.assertIn("compiler", amset_cli.diagnose("Failed building wheel for BoltzTraP2"))
        self.assertIn("too old", amset_cli.diagnose("Requires-Python >=3.10"))
        self.assertIsNone(amset_cli.diagnose("something else"))

    def test_setup_success_checks_and_saves(self):
        self.on_path = ("conda",)
        prefix = self.home / "env"

        def stream(cmd, env=None):
            self.assertEqual(env["PYTHONNOUSERSITE"], "1")
            _fake_exe(prefix)
            return 0, "done"

        with mock.patch.object(amset_cli, "_stream", side_effect=stream), \
                mock.patch.object(amset_cli, "check_command", return_value=(True, "")):
            ok, message = amset_cli.setup_environment(prefix)
        self.assertTrue(ok, message)
        self.assertEqual(amset_cli.command({}), [str(amset_cli.env_executable(prefix))])
        self.assertIn("conda", amset_cli.read_saved_record()["how"])

    def test_setup_failure_explains_and_saves_nothing(self):
        self.on_path = ("conda",)
        with mock.patch.object(
            amset_cli, "_stream", return_value=(1, "Could not resolve host: conda.anaconda.org")
        ):
            ok, message = amset_cli.setup_environment(self.home / "env")
        self.assertFalse(ok)
        self.assertIn("login node", message)
        self.assertIsNone(amset_cli.read_saved_record())

    def test_setup_reuses_a_working_env(self):
        prefix = self.home / "env"
        _fake_exe(prefix)
        with mock.patch.object(amset_cli, "_stream") as stream, \
                mock.patch.object(amset_cli, "check_command", return_value=(True, "")):
            ok, _ = amset_cli.setup_environment(prefix)
        self.assertTrue(ok)
        stream.assert_not_called()

    def test_setup_refuses_a_folder_in_use(self):
        prefix = self.home / "data"
        prefix.mkdir()
        (prefix / "results.csv").write_text("x")
        with mock.patch.object(amset_cli, "_stream") as stream:
            ok, message = amset_cli.setup_environment(prefix)
        self.assertFalse(ok)
        self.assertIn("not an AMSET environment", message)
        stream.assert_not_called()


class EnvironmentTests(Isolated):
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


class CheckTests(Isolated):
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


class ElectricalStageTests(Isolated):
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


class SettingsDisplayTests(Isolated):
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
