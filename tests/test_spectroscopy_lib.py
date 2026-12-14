"""Fetching Phonopy-Spectroscopy and putting it on the import path."""

import io
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from gogophono.tools import spectroscopy_lib as sl

# the modules gogophono imports, as files of a clone
_MODULES = (
    "lib/spectroscopy/__init__.py",
    "lib/spectroscopy/interfaces/__init__.py",
    "lib/spectroscopy/interfaces/phonopy_interface.py",
    "lib/spectroscopy/ir.py",
    "lib/spectroscopy/utilities.py",
)


def make_clone(root):
    for rel in _MODULES:
        path = Path(root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("MARK = 'gogophono test clone'\n")
    return Path(root)


class _Home(unittest.TestCase):
    """A fresh home folder, sys.path and module table for each test."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        home = mock.patch.object(sl.Path, "home", return_value=self.tmp)
        home.start()
        self.addCleanup(home.stop)
        saved_path = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved_path))
        modules = mock.patch.dict(sys.modules)
        modules.start()
        self.addCleanup(modules.stop)
        for name in [n for n in sys.modules if n.split(".")[0] == "spectroscopy"]:
            del sys.modules[name]


class ActivateTests(_Home):
    def test_nothing_set_up(self):
        with mock.patch.object(sl, "_importable", return_value=False):
            self.assertFalse(sl.activate())
            self.assertEqual(sl.describe(), "not set up - needed for the POP frequency")
        self.assertIsNone(sl.configured_root())

    def test_the_default_clone_goes_first_on_the_path(self):
        make_clone(sl.managed_path())
        self.assertTrue(sl.activate())
        lib = str(sl.lib_dir(sl.managed_path()).resolve())
        self.assertEqual(sys.path[0], lib)
        import spectroscopy.ir

        self.assertEqual(spectroscopy.ir.MARK, "gogophono test clone")
        sl.activate()
        self.assertEqual(sys.path.count(lib), 1)  # not added twice

    def test_a_recorded_clone_wins_over_the_default(self):
        make_clone(sl.managed_path())
        other = make_clone(self.tmp / "work" / "Phonopy-Spectroscopy")
        sl.save(other, "chosen by hand", "0123456789abcdef")
        self.assertEqual(sl.configured_root(), other)
        self.assertEqual(sl.describe(), f"{other} (commit 0123456)")
        self.assertTrue(sl.activate())
        self.assertEqual(sys.path[0], str(sl.lib_dir(other).resolve()))

    def test_another_package_called_spectroscopy_is_replaced(self):
        sys.modules["spectroscopy"] = mock.MagicMock(__file__="/elsewhere/x.py")
        make_clone(sl.managed_path())
        self.assertTrue(sl.activate())
        import spectroscopy.utilities

        self.assertEqual(spectroscopy.utilities.MARK, "gogophono test clone")


class FetchTests(_Home):
    def test_clone_with_git(self):
        def clone(dest):
            make_clone(dest)

        with mock.patch.object(sl, "_git", return_value="/usr/bin/git"), \
                mock.patch.object(sl, "_clone", side_effect=clone), \
                mock.patch.object(sl, "_commit", return_value="abcdef0123"):
            ok, message = sl.fetch()
        self.assertTrue(ok, message)
        self.assertIn(f"cloned from {sl.REPO_URL}", message)
        record = sl.read_saved_record()
        self.assertEqual(record["path"], str(sl.managed_path().resolve()))
        self.assertEqual(record["commit"], "abcdef0123")

    def test_download_without_git(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for rel in _MODULES:
                archive.writestr(f"Phonopy-Spectroscopy-master/{rel}", "MARK = 1\n")
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = buffer.getvalue()
        dest = self.tmp / "dl"
        with mock.patch.object(sl, "_git", return_value=None), \
                mock.patch.object(sl.urllib.request, "urlopen", return_value=response):
            ok, message = sl.fetch(dest)
        self.assertTrue(ok, message)
        self.assertIn("git not found", message)
        self.assertTrue(sl.is_clone(dest))
        self.assertFalse((self.tmp / ".dl-download").exists())

    def test_an_existing_clone_is_reused(self):
        make_clone(sl.managed_path())
        with mock.patch.object(sl, "_clone") as clone:
            ok, message = sl.fetch()
        self.assertTrue(ok)
        clone.assert_not_called()
        self.assertIn("existing clone", message)

    def test_a_folder_with_other_files_is_left_alone(self):
        dest = self.tmp / "busy"
        dest.mkdir()
        (dest / "thesis.tex").write_text("x")
        ok, message = sl.fetch(dest)
        self.assertFalse(ok)
        self.assertIn("is not a Phonopy-Spectroscopy clone", message)
        self.assertTrue((dest / "thesis.tex").is_file())

    def test_a_failed_clone_is_reported(self):
        with mock.patch.object(sl, "_git", return_value="/usr/bin/git"), \
                mock.patch.object(sl, "_clone",
                                  side_effect=RuntimeError("git clone failed: offline")):
            ok, message = sl.fetch()
        self.assertFalse(ok)
        self.assertIn("offline", message)
        self.assertIsNone(sl.read_saved_record())


if __name__ == "__main__":
    unittest.main()
