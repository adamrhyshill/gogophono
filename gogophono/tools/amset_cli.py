"""Running AMSET, which may live in a Python environment of its own.

AMSET and phonopy often cannot share one environment: they pull in
incompatible versions of the same libraries (numpy, pymatgen, spglib, ...).
gogophono never imports amset - every AMSET step is the ``amset`` command run
as a separate process, and its results come back as files - so AMSET can be
installed in its own environment and gogophono only needs to know the command.

Where the command comes from, first match wins:

1. ``software: amset: executable_name`` in workflow_config.yaml, for users who
   want to set it by hand. The full path to an environment's ``amset`` script
   is the reliable form: it names that environment's own Python, so no
   ``conda activate`` is needed (activation does not work from a subprocess or
   a non-interactive job). A command with arguments, such as
   ``conda run -n amset amset``, also works.
2. ``~/.config/gogophono/amset.yaml``, written by gogophono itself: by
   :func:`setup_environment` (Tools -> Set up AMSET), by choosing a found
   install, or when :func:`command` finds one on its own.
3. ``amset`` on the PATH - right when one environment holds everything.
4. A search of the usual places for an existing install (conda environments,
   ``~/miniconda3/envs`` and the like, and the environment gogophono makes);
   the first that runs is saved as in 2, so the search happens once.

When the command is not plain ``amset`` from the PATH, it runs with
gogophono's own Python settings taken out of the environment (PYTHONPATH,
PYTHONHOME, and the user site-packages in ~/.local), so nothing from
gogophono's environment can leak into AMSET's and re-create the conflict the
separate environment avoids.

Installing (:func:`setup_environment`) prefers conda-forge, where AMSET and
its compiled dependency BoltzTraP2 come prebuilt; without conda it uses a
virtual environment and pip, which has to compile BoltzTraP2 (a C++ compiler
is needed, and recent BoltzTraP2 needs Python 3.12+).

Kept free of heavy imports so the settings display can use it.
"""

import datetime
import json
import os
import shlex
import shutil
import subprocess as sp
import sys
from collections import deque
from pathlib import Path

DEFAULT_COMMAND = "amset"
CONDA_CHANNEL = "conda-forge"

# Python settings that would carry gogophono's packages into AMSET's interpreter
_LEAKY_VARIABLES = ("PYTHONPATH", "PYTHONHOME")

# free space (GB) to ask for before installing: AMSET pulls in pymatgen,
# numba, scipy, matplotlib and more, typically a few GB once installed
MIN_FREE_GB = 3.0

# where conda-style environments usually live, relative to the home folder
_ENV_ROOTS = (
    ".conda/envs",
    "miniconda3/envs",
    "anaconda3/envs",
    "miniforge3/envs",
    "mambaforge/envs",
    "micromamba/envs",
    ".local/share/mamba/envs",
)

HOW_TO_CONFIGURE = (
    "Use Tools -> 'Set up AMSET' to find an existing install or make one, or "
    "set software: amset: executable_name in "
    "~/.config/gogophono/workflow_config.yaml to its command, e.g. "
    "~/.conda/envs/amset/bin/amset."
)


# ---------------------------------------------------------------------------
# where gogophono keeps its own AMSET settings and environment


def saved_settings_path():
    return Path.home() / ".config" / "gogophono" / "amset.yaml"


def managed_env_path():
    """The default folder for the environment gogophono makes."""
    return Path.home() / ".local" / "share" / "gogophono" / "amset-env"


def env_executable(prefix):
    """The ``amset`` script inside an environment folder."""
    prefix = Path(prefix)
    if os.name == "nt":
        return prefix / "Scripts" / "amset.exe"
    return prefix / "bin" / "amset"


def env_python(prefix):
    prefix = Path(prefix)
    if os.name == "nt":
        return prefix / "Scripts" / "python.exe"
    return prefix / "bin" / "python"


def save(executable, how):
    """Remember ``executable`` as the AMSET command (``how`` is for the record)."""
    path = saved_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "executable_name": str(executable),
        "how": how,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    # JSON is valid YAML; a header says what the file is for
    path.write_text(
        "# Written by gogophono (Tools -> Set up AMSET). The AMSET command to run.\n"
        "# An 'amset' entry under software: in workflow_config.yaml overrides it.\n"
        + json.dumps(record, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_saved_record():
    """The saved record, or None. The file is JSON (valid YAML) after its
    comment lines, so it is read without importing yaml."""
    try:
        text = saved_settings_path().read_text(encoding="utf-8")
        return json.loads("\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        ))
    except (OSError, ValueError):
        return None


def _saved_name():
    record = read_saved_record()
    if not isinstance(record, dict):
        return None
    name = str(record.get("executable_name") or "").strip()
    return name or None


# ---------------------------------------------------------------------------
# resolving the command


def configured_entry(config=None):
    """The system's ``software: amset`` block, or {} (also when no system is
    detected, e.g. off the cluster)."""
    if config is None:
        try:
            from gogophono.io_menu.config import get_config

            config = get_config() or {}
        except Exception:
            config = {}
    entry = (config.get("software") or {}).get("amset")
    return entry if isinstance(entry, dict) else {}


def configured_command(config=None):
    """The command set in workflow_config.yaml or saved by gogophono, or None."""
    name = str(configured_entry(config).get("executable_name") or "").strip()
    return name or _saved_name()


def source(config=None):
    """Where the command comes from: "config", "saved", "path" or "none"."""
    if str(configured_entry(config).get("executable_name") or "").strip():
        return "config"
    if _saved_name():
        return "saved"
    if shutil.which(DEFAULT_COMMAND):
        return "path"
    return "none"


def _split(name):
    """``name`` as an argument list. A name that is one existing file (the
    saved setting always is) is kept whole, so paths with spaces or Windows
    backslashes survive; anything else is split like a shell command."""
    whole = os.path.expanduser(name.strip())
    if Path(whole).is_file():
        return [whole]
    parts = shlex.split(name, posix=os.name != "nt")
    if os.name == "nt":
        parts = [p[1:-1] if len(p) > 1 and p[0] == p[-1] == '"' else p for p in parts]
    parts[0] = os.path.expanduser(parts[0])
    return parts


def command(config=None, search=True):
    """The command that runs AMSET, as an argument list (``~`` expanded).

    With nothing configured and no ``amset`` on the PATH, the usual install
    places are searched (``search``) and a working find is saved, so the
    search happens once. Falls back to plain ``amset``, which then fails with
    a message pointing at the setup.
    """
    name = configured_command(config)
    if name is not None:
        return _split(name)
    if search and not shutil.which(DEFAULT_COMMAND):
        found = detect()
        if found is not None:
            save(found, "found automatically")
            print(f"NOTE: using the AMSET found at {found} (saved for next time).")
            return [str(found)]
    return [DEFAULT_COMMAND]


def isolated(config=None):
    """True when AMSET runs from its own environment rather than the PATH."""
    return configured_command(config) is not None


def environment(config=None, extra=None, force_isolated=False):
    """The environment to run AMSET in.

    Unchanged (None, i.e. inherited) when AMSET comes from the PATH of this
    environment; isolated from gogophono's Python settings when it is run
    from an environment of its own. ``extra`` adds variables (e.g. MPLBACKEND).
    """
    if not (force_isolated or isolated(config)):
        return {**os.environ, **extra} if extra else None
    env = dict(os.environ)
    for name in _LEAKY_VARIABLES:
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    if extra:
        env.update(extra)
    return env


def run(args, cwd, config=None, extra_env=None, timeout=None):
    """Run ``amset <args>`` in ``cwd``; raises as :func:`subprocess.run` does
    (FileNotFoundError when the command is missing, CalledProcessError when it
    fails)."""
    cmd = command(config)
    return sp.run(
        [*cmd, *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env=environment(config, extra_env, force_isolated=cmd[0] != DEFAULT_COMMAND),
        timeout=timeout,
    )


def available(config=None):
    """Cheap test (nothing is run): is there an AMSET command to try?"""
    name = configured_command(config)
    if name is None:
        return shutil.which(DEFAULT_COMMAND) is not None
    first = _split(name)[0]
    if "/" in first or os.sep in first:
        return Path(first).is_file()
    return shutil.which(first) is not None


def describe(config=None):
    """One line for the settings display: the command, where it is set, and
    whether it exists."""
    origin = source(config)
    if origin == "path":
        return f"'{DEFAULT_COMMAND}' on the PATH"
    if origin == "none":
        return "not set up (Tools -> Set up AMSET)"
    name = configured_command(config)
    raw = _split(name)[0]
    first = Path(raw)
    note = ""
    # a path (not a bare command looked up on the PATH) can be checked here
    if "/" in raw or os.sep in raw:
        note = "  [found]" if first.is_file() else "  [NOT FOUND on this machine]"
    where = "workflow_config.yaml" if origin == "config" else "set up by gogophono"
    return f"{name}{note}  ({where})"


def check_command(cmd, timeout=120):
    """``(ok, message)`` from running ``<cmd> --help`` (cmd: argument list)."""
    shown = " ".join(str(c) for c in cmd)
    try:
        sp.run(
            [*map(str, cmd), "--help"], cwd=os.getcwd(), check=True,
            capture_output=True, text=True, timeout=timeout,
            env=environment(force_isolated=str(cmd[0]) != DEFAULT_COMMAND),
        )
    except FileNotFoundError:
        return False, f"'{shown}' was not found. {HOW_TO_CONFIGURE}"
    except PermissionError:
        return False, f"'{shown}' is not executable."
    except sp.CalledProcessError as exc:
        detail = ((exc.stderr or "") + (exc.stdout or "")).strip().splitlines()
        tail = detail[-1] if detail else f"exit code {exc.returncode}"
        return False, f"'{shown} --help' failed: {tail}"
    except sp.TimeoutExpired:
        return False, f"'{shown} --help' did not finish in {timeout} s."
    return True, f"'{shown}' runs."


def check(config=None, timeout=120):
    """``(ok, message)`` for the AMSET command gogophono would use."""
    return check_command(command(config), timeout)


# ---------------------------------------------------------------------------
# finding an existing install


def _conda_tool():
    for tool in ("mamba", "micromamba", "conda"):
        found = shutil.which(tool)
        if found:
            return tool, found
    return None, None


def _conda_env_list():
    """Environment folders conda reports (empty when conda is not available)."""
    found = shutil.which("conda")
    if not found:
        return []
    try:
        result = sp.run(
            [found, "env", "list", "--json"], capture_output=True, text=True,
            timeout=60, check=True,
        )
        return [Path(p) for p in json.loads(result.stdout).get("envs", [])]
    except Exception:
        return []


def candidates():
    """Existing ``amset`` scripts in the usual places (not yet run)."""
    home = Path.home()
    envs = [managed_env_path()]
    envs += _conda_env_list()
    for root in _ENV_ROOTS:
        folder = home / root
        if folder.is_dir():
            envs += sorted(p for p in folder.iterdir() if p.is_dir())
    seen, found = set(), []
    for env in envs:
        exe = env_executable(env)
        key = str(exe.resolve()) if exe.exists() else None
        if key and key not in seen and exe.is_file():
            seen.add(key)
            found.append(exe)
    return found


def detect(verbose=False):
    """The first existing ``amset`` that runs, or None."""
    for exe in candidates():
        ok, message = check_command([str(exe)])
        if verbose:
            print(f"  {'works' if ok else 'does not run'}: {exe}")
        if ok:
            return exe
    return None


# ---------------------------------------------------------------------------
# making a new environment


# what a failed install's output usually means, and what to do about it
_DIAGNOSES = (
    (
        ("Could not resolve host", "NewConnectionError", "CondaHTTPError",
         "Temporary failure in name resolution", "Network is unreachable",
         "ConnectionError"),
        "it could not download the packages - this computer has no internet "
        "access. Run the setup on a login node, which usually has it.",
    ),
    (
        ("Disk quota exceeded", "No space left on device"),
        "the folder ran out of space. Choose a folder in your work or scratch "
        "space, which usually has more room than home.",
    ),
    (
        ("Failed building wheel", "failed with exit status", "command 'g++'",
         "command 'gcc'", "c++: not found", "Microsoft Visual C++",
         "error: command", "Python.h: No such file"),
        "a package (BoltzTraP2) has to be compiled and no working C++ compiler "
        "was found. Load a compiler module first (e.g. 'module load gcc', "
        "'module avail gcc' lists them) and try again - or load an anaconda / "
        "miniforge module, so the setup can use prebuilt packages instead.",
    ),
    (
        ("requires a different Python", "Requires-Python",
         "No matching distribution found for amset"),
        "this Python is too old for AMSET (it needs 3.10 or newer; compiling "
        "BoltzTraP2 needs 3.12 or newer). Load a newer Python or an anaconda / "
        "miniforge module and try again.",
    ),
)


def diagnose(output):
    """A plain-language reason for a failed install, from its output."""
    for markers, advice in _DIAGNOSES:
        if any(m in output for m in markers):
            return advice
    return None


def _stream(cmd, env=None, tail_lines=200):
    """Run ``cmd`` showing its output as it comes; ``(returncode, tail)``."""
    tail = deque(maxlen=tail_lines)
    try:
        proc = sp.Popen(
            [str(c) for c in cmd], stdout=sp.PIPE, stderr=sp.STDOUT, text=True,
            env=env, bufsize=1,
        )
    except FileNotFoundError as exc:
        return 127, str(exc)
    for line in proc.stdout:
        print("    " + line.rstrip())
        tail.append(line)
    return proc.wait(), "".join(tail)


def free_gb(folder):
    """Free space (GB) where ``folder`` would be made, or None."""
    folder = Path(folder)
    probe = folder
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / 1e9
    except OSError:
        return None


def install_plan(prefix):
    """``(route, steps)`` for making an AMSET environment in ``prefix``.

    ``route`` is "conda" (prebuilt packages from conda-forge - preferred) or
    "pip" (a virtual environment from this Python; BoltzTraP2 is compiled).
    ``steps`` are the commands, in order.
    """
    prefix = Path(prefix)
    tool, found = _conda_tool()
    if tool:
        return "conda", [[
            found, "create", "--yes", "--prefix", str(prefix),
            "--channel", CONDA_CHANNEL, "--override-channels", "amset",
        ]]
    python = env_python(prefix)
    return "pip", [
        [sys.executable, "-m", "venv", str(prefix)],
        [str(python), "-m", "pip", "install", "--upgrade", "pip"],
        [str(python), "-m", "pip", "install", "amset"],
    ]


def setup_environment(prefix=None):
    """Make an environment with AMSET in ``prefix``, check it and save it.

    Returns ``(ok, message)``; the message says what to do next when it failed.
    The caller asks the user first (this downloads several GB).
    """
    prefix = Path(prefix or managed_env_path()).expanduser()
    if env_executable(prefix).is_file():
        ok, message = check_command([str(env_executable(prefix))])
        if ok:
            save(env_executable(prefix), f"set up in {prefix}")
            return True, f"AMSET already installed in {prefix} - using it."
    elif prefix.exists() and any(prefix.iterdir()):
        return False, (
            f"{prefix} already exists and is not an AMSET environment. Choose an "
            "empty or new folder."
        )

    route, steps = install_plan(prefix)
    if route == "pip" and sys.version_info < (3, 10):
        return False, (
            f"no conda was found and this Python ({sys.version.split()[0]}) is "
            "too old for AMSET (3.10+). Load an anaconda / miniforge module (so "
            "prebuilt packages can be used) and try again."
        )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    clean_env = environment(force_isolated=True)
    for step in steps:
        print(f"\n  $ {' '.join(str(s) for s in step)}")
        code, output = _stream(step, env=clean_env)
        if code != 0:
            reason = diagnose(output) or (
                "see the messages above for the reason."
            )
            return False, f"The AMSET install stopped: {reason}"

    exe = env_executable(prefix)
    ok, message = check_command([str(exe)])
    if not ok:
        return False, f"AMSET was installed but does not run: {message}"
    save(exe, f"set up in {prefix} ({route})")
    return True, f"AMSET is ready: {exe}"
