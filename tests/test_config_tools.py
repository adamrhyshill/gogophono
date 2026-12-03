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


if __name__ == "__main__":
    unittest.main()
