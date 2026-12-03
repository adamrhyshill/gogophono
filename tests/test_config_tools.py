import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from gogophono.io_menu import config_tools as ct
from gogophono.io_menu.config import _merge_defaults


def _old_style_config():
    """A user config as an older version wrote it, then edited by the user."""
    text = ct.default_config_path().read_text(encoding="utf-8")
    # drop the newer optional-setting comments, as an older copy would lack them
    text = "\n".join(
        line for line in text.splitlines()
        if "pot_set" not in line and "pot_functional" not in line
    ) + "\n"
    text = text.replace('account: "pp01"', 'account: "my_acct"  # my project', 1)
    text = text.replace("    max_nodes: 1\n", "", 1)  # a setting the user lacks
    text = text.replace(
        'pot_dir: "/opt/apps/apps/intel-19.1/vasp/5.4.4/pseudopotentials/potpaw_PBE.54"',
        'pot_dir: "/home/me/potpaw_PBE.64"\n  pot_overrides:\n    Sn: Sn_d_GW',
        1,
    )
    return text + (
        "\n# my own cluster\n"
        "mycluster:\n"
        '  type: "SLURM"\n'
        "  job:\n"
        '    account: "abc"\n'
        '  pot_dir: "/data/potpaw_PBE.54"\n'
    )


class ConfigToolsTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user = Path(self.tmp.name) / "workflow_config.yaml"
        self.user.write_text(_old_style_config(), encoding="utf-8")
        patcher = mock.patch.object(
            ct, "ensure_user_workflow_config", return_value=self.user
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _settings(self, path):
        return yaml.safe_load(path.read_text(encoding="utf-8"))


class UpdateTests(ConfigToolsTestCase):
    def test_plan_keeps_every_setting_and_adds_missing(self):
        before = self._settings(self.user)
        defaults = self._settings(ct.default_config_path())
        plan = ct.plan_update()
        after = yaml.safe_load(plan.text)
        self.assertEqual(after, _merge_defaults(defaults, before))
        self.assertIn(("csf3", "resources", "max_nodes"), plan.added)
        self.assertIn(("csf3", "pot_overrides"), plan.custom)
        self.assertIn(("mycluster",), plan.custom)
        self.assertIn(("csf3", "job", "account"), plan.changed)
        # values kept
        self.assertEqual(after["csf3"]["job"]["account"], "my_acct")
        self.assertEqual(after["csf3"]["pot_overrides"], {"Sn": "Sn_d_GW"})
        self.assertEqual(after["mycluster"]["pot_dir"], "/data/potpaw_PBE.54")
        # comments: the new option docs arrive, the user's own survive
        self.assertIn("# pot_set: 64", plan.text)
        self.assertIn('account: "my_acct"  # my project', plan.text)
        self.assertIn("\n# my own cluster\nmycluster:", plan.text)
        # planning writes nothing
        self.assertEqual(self.user.read_text(encoding="utf-8"), _old_style_config())

    def test_apply_backs_up_and_is_then_up_to_date(self):
        plan = ct.plan_update()
        backup = ct.apply_update(plan)
        self.assertEqual(backup.read_text(encoding="utf-8"), _old_style_config())
        self.assertEqual(self.user.read_text(encoding="utf-8"), plan.text)
        again = ct.plan_update()
        self.assertTrue(again.unchanged)
        self.assertEqual(again.added, [])

    def test_packaged_default_is_already_up_to_date(self):
        self.user.write_text(
            ct.default_config_path().read_text(encoding="utf-8"), encoding="utf-8"
        )
        self.assertTrue(ct.plan_update().unchanged)

    def test_refuses_when_settings_would_change(self):
        with mock.patch.object(ct, "_merge_defaults", return_value={"other": 1}):
            with self.assertRaises(RuntimeError):
                ct.plan_update()
        self.assertEqual(self.user.read_text(encoding="utf-8"), _old_style_config())


class RestoreTests(ConfigToolsTestCase):
    def test_restore_defaults(self):
        backup = ct.restore_defaults()
        self.assertEqual(
            self.user.read_text(encoding="utf-8"),
            ct.default_config_path().read_text(encoding="utf-8"),
        )
        self.assertEqual(backup.read_text(encoding="utf-8"), _old_style_config())
        self.assertTrue(backup.name.startswith("workflow_config.yaml.bak-"))

    def test_backups_never_overwrite(self):
        first = ct.backup_user_config()
        second = ct.backup_user_config()
        self.assertNotEqual(first, second)
        self.assertTrue(first.exists() and second.exists())

    def test_menu_needs_yes_typed(self):
        import gogophono.main as main

        for answer, restored in (("y", False), ("", False), ("yes", True)):
            with self.subTest(answer=answer):
                self.user.write_text(_old_style_config(), encoding="utf-8")
                with mock.patch.object(main, "ensure_user_workflow_config", return_value=self.user), \
                        mock.patch.object(main, "ask", return_value=answer), \
                        mock.patch("sys.stdout", io.StringIO()):
                    main.restore_config_menu()
                is_default = self.user.read_text(encoding="utf-8") == ct.default_config_path().read_text(encoding="utf-8")
                self.assertEqual(is_default, restored)


class TemplateRefreshTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        home = mock.patch("pathlib.Path.home", return_value=Path(self.tmp.name))
        home.start()
        self.addCleanup(home.stop)
        self.user_dir = Path(self.tmp.name) / ".config" / "gogophono" / "templates" / "vasp_inputs"
        self.packaged = sorted(
            f.name for f in ct.packaged_template_dir().iterdir() if f.is_file()
        )

    def _edit(self, name, extra="ENCUT = 999\n"):
        path = self.user_dir / name
        path.write_text(path.read_text(encoding="utf-8") + extra, encoding="utf-8")

    def test_fresh_copies_all_match(self):
        status = ct.template_status()
        self.assertEqual(status.user_dir, self.user_dir)
        self.assertEqual(status.same, self.packaged)
        self.assertEqual(status.differs, [])

    def test_line_endings_alone_do_not_count_as_a_difference(self):
        ct.template_status()
        name = self.packaged[0]
        path = self.user_dir / name
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        self.assertNotIn(name, ct.template_status().differs)

    def test_edited_and_custom_templates_are_reported(self):
        ct.template_status()
        self._edit("INCAR_phon_mat")
        (self.user_dir / "INCAR_my_own").write_text("ISMEAR = 0\n", encoding="utf-8")
        status = ct.template_status()
        self.assertEqual(status.differs, ["INCAR_phon_mat"])
        self.assertEqual(status.custom, ["INCAR_my_own"])
        diff = ct.template_diff("INCAR_phon_mat", self.user_dir)
        self.assertIn("-ENCUT = 999", diff)

    def test_refresh_backs_up_then_replaces_only_the_chosen(self):
        ct.template_status()
        self._edit("INCAR_phon_mat")
        self._edit("INCAR_opt_mat")
        edited_phon = (self.user_dir / "INCAR_phon_mat").read_text(encoding="utf-8")
        backup = ct.refresh_templates(["INCAR_phon_mat"], self.user_dir)

        self.assertEqual(ct.template_status().differs, ["INCAR_opt_mat"])
        self.assertEqual((backup / "INCAR_phon_mat").read_text(encoding="utf-8"), edited_phon)
        self.assertFalse((backup / "INCAR_opt_mat").exists())
        # backups live outside the template folder, so they are never read as templates
        self.assertNotEqual(backup.parent, self.user_dir)
        self.assertNotIn(backup.name, [f.name for f in self.user_dir.iterdir()])

    def test_repeated_refreshes_never_share_a_backup(self):
        ct.template_status()
        self._edit("INCAR_phon_mat")
        first = ct.refresh_templates(["INCAR_phon_mat"], self.user_dir)
        self._edit("INCAR_phon_mat")
        second = ct.refresh_templates(["INCAR_phon_mat"], self.user_dir)
        self.assertNotEqual(first, second)

    def test_choice_parsing(self):
        import gogophono.main as main

        names = ["A", "B", "C"]
        self.assertEqual(main._parse_template_choice("all", names), names)
        self.assertEqual(main._parse_template_choice("3, 1 3", names), ["C", "A"])
        for bad in ("0", "4", "x", "1 x"):
            with self.subTest(answer=bad):
                self.assertIsNone(main._parse_template_choice(bad, names))

    def test_menu_refreshes_the_picked_template(self):
        import gogophono.main as main

        ct.template_status()
        self._edit("INCAR_phon_mat")
        self._edit("INCAR_opt_mat")
        out = io.StringIO()
        # an invalid answer is asked again; then pick only INCAR_phon_mat
        differs = ct.template_status().differs
        pick = str(differs.index("INCAR_phon_mat") + 1)
        with mock.patch.object(main, "ask", side_effect=["9", pick]), \
                mock.patch("sys.stdout", out):
            main.refresh_templates_menu()
        self.assertIn("-ENCUT = 999", out.getvalue())
        self.assertIn("Refreshed: INCAR_phon_mat", out.getvalue())
        self.assertEqual(ct.template_status().differs, ["INCAR_opt_mat"])

    def test_menu_cancel_changes_nothing(self):
        import gogophono.main as main

        ct.template_status()
        self._edit("INCAR_phon_mat")
        with mock.patch.object(main, "ask", return_value=""), \
                mock.patch("sys.stdout", io.StringIO()):
            main.refresh_templates_menu()
        self.assertEqual(ct.template_status().differs, ["INCAR_phon_mat"])
        self.assertFalse((self.user_dir.parent / "backups").exists())


class SettingsSummaryTestCase(unittest.TestCase):
    def setUp(self):
        self.defaults = yaml.safe_load(ct.default_config_path().read_text(encoding="utf-8"))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _text(self, config, name="csf3", **kwargs):
        return "\n".join(ct.settings_summary(config, name, **kwargs))

    def test_main_settings_are_listed(self):
        text = self._text(self.defaults["csf3"])
        for expected in (
            "account:             pp01",
            "partition:           multicore",
            "vasp_std_par",
            "apps/intel-19.1/vasp/5.4.4",
            "mpirun --bind-to none -n",
            "potpaw_PBE.54",
            "potpaw.54 / PBE",
            "cores per node:      168",
            "profile:             none - base settings  (available: vasp661)",
        ):
            self.assertIn(expected, text)

    def test_selected_profile_is_shown_with_its_settings(self):
        from gogophono.io_menu.config import apply_profile

        raw = dict(self.defaults["csf3"], profile="vasp661")
        text = self._text(apply_profile(raw, "csf3"), raw_system=raw)
        self.assertIn("profile:             vasp661", text)
        self.assertIn("vasp.6.6.1/csf3_bin/vasp_std", text)
        self.assertIn("potpaw.64 / PBE", text)
        self.assertIn("module purge:        yes", text)
        self.assertIn("export LD_LIBRARY_PATH", text)

    def test_paths_are_checked_on_this_machine(self):
        pot_dir = Path(self.tmp.name) / "potpaw_PBE.64"
        pot_dir.mkdir()
        vasp = Path(self.tmp.name) / "vasp_std"
        vasp.write_text("")
        config = dict(self.defaults["GENERIC_SLURM"], pot_dir=str(pot_dir))
        config["software"] = dict(config["software"], vasp_std={
            "executable_name": str(vasp), "modules": ["PATH"],
        })
        config["software"]["vasp_gam"] = dict(
            config["software"]["vasp_gam"], executable_name=str(vasp) + "_missing"
        )
        text = self._text(config, "GENERIC_SLURM")
        self.assertIn(f"{pot_dir}  [found]", text)
        self.assertIn(f"{vasp}  [found]", text)
        self.assertIn(f"{vasp}_missing  [NOT FOUND on this machine]", text)
        self.assertIn("none - already on PATH", text)

    def test_unset_values_are_flagged(self):
        text = self._text(self.defaults["GENERIC_SGE"], "GENERIC_SGE")
        self.assertIn("pot_dir:             (not set) - POTCARs cannot be built", text)
        self.assertIn("launched with:     (not set)", text)
        self.assertIn("parallel env (-pe):  SGE_QUEUE_NAME", text)
        self.assertNotIn("qos:", text)
        self.assertIn("built-in defaults are used", text)

    def test_menu_reports_an_undetected_system(self):
        import gogophono.main as main
        from gogophono.io_menu import config as cfg

        out = io.StringIO()
        with mock.patch.object(cfg, "get_all_configs", return_value=self.defaults), \
                mock.patch.object(cfg, "get_system_name", side_effect=RuntimeError("Could not detect system")), \
                mock.patch.object(main, "ensure_user_workflow_config", return_value=Path("cfg.yaml")), \
                mock.patch("sys.stdout", out):
            main.show_settings_menu()
        self.assertIn("ERROR: Could not detect system", out.getvalue())

    def test_menu_prints_the_detected_system(self):
        import gogophono.main as main
        from gogophono.io_menu import config as cfg

        out = io.StringIO()
        with mock.patch.object(cfg, "get_all_configs", return_value=self.defaults), \
                mock.patch.object(cfg, "get_system_name", return_value="csf4"), \
                mock.patch.object(cfg, "get_template_dir", return_value=Path("templates")), \
                mock.patch.object(main, "ensure_user_workflow_config", return_value=Path("cfg.yaml")), \
                mock.patch("sys.stdout", out):
            main.show_settings_menu()
        text = out.getvalue()
        self.assertIn("System: csf4", text)
        self.assertIn("vasp/5.4.4-iomkl-2020.02", text)
        self.assertIn("other systems:       csf3, ARCHER", text)


if __name__ == "__main__":
    unittest.main()
