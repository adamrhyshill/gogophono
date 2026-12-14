"""Phonopy-Spectroscopy, fetched by gogophono and put on the import path.

The POP frequency AMSET needs is computed with Phonopy-Spectroscopy
(https://github.com/skelton-group/Phonopy-Spectroscopy, MIT licence), which
reads phonopy's Gamma-point modes and Born charges. It has no setup.py and is
not on PyPI: its README installs it by cloning the repository and adding its
``lib`` folder to PYTHONPATH. gogophono does that itself, so there is nothing
to install or export by hand.

Where the package comes from, first match wins:

1. a clone gogophono has recorded, in ``~/.config/gogophono/spectroscopy.yaml``
   (written by :func:`fetch`, or when a clone is chosen by hand);
2. the clone gogophono makes by default,
   ``~/.local/share/gogophono/Phonopy-Spectroscopy``;
3. a ``spectroscopy`` package Python can already import (PYTHONPATH set by
   the user, as the package's README describes).

1 and 2 are put first on ``sys.path`` when :func:`activate` is called. Its
dependencies (numpy, PyYAML, h5py, phonopy) come with phonopy, which gogophono
already needs. :func:`fetch` clones the repository with git, or downloads its
archive where git is not available.

Kept free of heavy imports so the settings display can use it.
"""

import datetime
import importlib
import importlib.util
import io
import json
import shutil
import subprocess as sp
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_URL = "https://github.com/skelton-group/Phonopy-Spectroscopy"
BRANCH = "master"
ARCHIVE_URL = f"{REPO_URL}/archive/refs/heads/{BRANCH}.zip"
# the modules gogophono uses; their presence is what "set up" means
REQUIRED_MODULES = (
    "spectroscopy.interfaces.phonopy_interface",
    "spectroscopy.ir",
    "spectroscopy.utilities",
)

HOW_TO_SET_UP = (
    "Use Tools -> 'Set up Phonopy-Spectroscopy' to fetch it (it needs internet "
    "access, so run it on a login node), or clone "
    f"{REPO_URL} yourself and add its lib folder to PYTHONPATH."
)


# ---------------------------------------------------------------------------
# where gogophono keeps its clone and the record of it


def saved_settings_path():
    return Path.home() / ".config" / "gogophono" / "spectroscopy.yaml"


def managed_path():
    """The default folder for the clone gogophono makes."""
    return Path.home() / ".local" / "share" / "gogophono" / "Phonopy-Spectroscopy"


def lib_dir(root):
    """The folder to put on the import path: the clone's ``lib``."""
    return Path(root) / "lib"


def is_clone(root):
    """True when ``root`` holds the package (``lib/spectroscopy``)."""
    return (lib_dir(root) / "spectroscopy" / "__init__.py").is_file()


def save(root, how, commit=None):
    """Remember ``root`` as the clone to use (``how`` is for the record)."""
    path = saved_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "path": str(Path(root).resolve()),
        "how": how,
        "commit": commit,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    # JSON is valid YAML; a header says what the file is for
    path.write_text(
        "# Written by gogophono (Tools -> Set up Phonopy-Spectroscopy).\n"
        "# The Phonopy-Spectroscopy clone whose lib folder gogophono imports.\n"
        + json.dumps(record, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_saved_record():
    """The saved record, or None (the file is JSON after its comment lines)."""
    try:
        text = saved_settings_path().read_text(encoding="utf-8")
        return json.loads("\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        ))
    except (OSError, ValueError):
        return None


def configured_root():
    """The clone gogophono will use (recorded, else the default), or None."""
    record = read_saved_record() or {}
    for candidate in (record.get("path"), managed_path()):
        if candidate and is_clone(candidate):
            return Path(candidate)
    return None


# ---------------------------------------------------------------------------
# making it importable


def _importable():
    try:
        return all(importlib.util.find_spec(name) is not None
                   for name in REQUIRED_MODULES)
    except (ImportError, ValueError):
        # a different package called "spectroscopy", without these modules
        return False


def activate():
    """Put the clone on the import path; True when the modules import.

    The clone gogophono knows about goes first on ``sys.path``, ahead of any
    other package called ``spectroscopy``; without one, whatever Python can
    already import is used.
    """
    root = configured_root()
    if root is not None:
        lib = str(lib_dir(root).resolve())
        if lib not in sys.path:
            sys.path.insert(0, lib)
            # forget a different "spectroscopy" imported before the clone
            # was on the path, so the next import finds the clone's
            loaded = sys.modules.get("spectroscopy")
            if loaded is not None and not str(
                getattr(loaded, "__file__", "") or ""
            ).startswith(lib):
                for name in [n for n in sys.modules
                             if n == "spectroscopy" or n.startswith("spectroscopy.")]:
                    del sys.modules[name]
            importlib.invalidate_caches()
    return _importable()


def available():
    return activate()


def describe():
    """One line for the settings display."""
    root = configured_root()
    if root is not None:
        record = read_saved_record() or {}
        commit = record.get("commit") if record.get("path") == str(root.resolve()) else None
        return f"{root}" + (f" (commit {commit[:7]})" if commit else "")
    if _importable():
        spec = importlib.util.find_spec("spectroscopy")
        where = Path(spec.origin).parent if spec and spec.origin else "the Python path"
        return f"from {where} (PYTHONPATH)"
    return "not set up - needed for the POP frequency"


# ---------------------------------------------------------------------------
# fetching it


def _git():
    return shutil.which("git")


def _commit(root):
    if not _git() or not (Path(root) / ".git").exists():
        return None
    result = sp.run([_git(), "-C", str(root), "rev-parse", "HEAD"],
                    capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _clone(dest):
    result = sp.run(
        [_git(), "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, str(dest)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "git clone failed: " + (result.stderr.strip() or result.stdout.strip())
        )


def _download(dest, timeout=120):
    """Download and unpack the repository archive into ``dest``."""
    with urllib.request.urlopen(ARCHIVE_URL, timeout=timeout) as response:
        data = response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        top = archive.namelist()[0].split("/")[0]  # Phonopy-Spectroscopy-master
        staging = Path(dest).parent / f".{Path(dest).name}-download"
        if staging.exists():
            shutil.rmtree(staging)
        archive.extractall(staging)
    shutil.move(str(staging / top), str(dest))
    shutil.rmtree(staging, ignore_errors=True)


def update(root):
    """``git pull`` an existing clone; returns (ok, message)."""
    if not _git() or not (Path(root) / ".git").exists():
        return False, "not a git clone - fetch it again to update it"
    result = sp.run([_git(), "-C", str(root), "pull", "--ff-only"],
                    capture_output=True, text=True)
    if result.returncode != 0:
        return False, result.stderr.strip() or result.stdout.strip()
    save(root, "updated with git pull", _commit(root))
    return True, result.stdout.strip() or "up to date"


def fetch(dest=None):
    """Clone (or download) Phonopy-Spectroscopy into ``dest`` and record it.

    ``dest`` defaults to :func:`managed_path`. An existing clone there is
    reused. Returns ``(ok, message)``.
    """
    dest = Path(dest or managed_path()).expanduser()
    if is_clone(dest):
        how = "existing clone"
    else:
        if dest.exists() and any(dest.iterdir()):
            return False, f"{dest} exists and is not a Phonopy-Spectroscopy clone"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.rmdir()
        try:
            if _git():
                _clone(dest)
                how = f"cloned from {REPO_URL}"
            else:
                _download(dest)
                how = f"downloaded from {ARCHIVE_URL} (git not found)"
        except Exception as exc:  # network, permissions, a bad archive
            return False, f"could not fetch Phonopy-Spectroscopy: {exc}"
        if not is_clone(dest):
            return False, f"fetched into {dest}, but lib/spectroscopy is missing"
    commit = _commit(dest)
    save(dest, how, commit)
    if not activate():
        return False, (
            f"fetched into {dest}, but its modules do not import - "
            "check that phonopy, h5py and PyYAML are installed"
        )
    return True, f"{how} into {dest}" + (f" (commit {commit[:7]})" if commit else "")
