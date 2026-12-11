"""Running AMSET, which may live in a Python environment of its own.

AMSET and phonopy often cannot share one environment: they pull in
incompatible versions of the same libraries (numpy, pymatgen, spglib, ...).
gogophono never imports amset - every AMSET step is the ``amset`` command run
as a separate process, and its results come back as files - so AMSET can be
installed in its own environment and gogophono only needs to know the command.

Set it per system in workflow_config.yaml::

    software:
      amset:
        executable_name: "~/.conda/envs/amset/bin/amset"

The full path to the environment's ``amset`` script is the reliable form: the
script names that environment's own Python, so no ``conda activate`` is needed
(activation does not work from a subprocess or a non-interactive job). A
command with arguments, such as ``conda run -n amset amset``, also works. With
no entry, ``amset`` is looked up on the PATH - right when one environment
holds everything.

When a command is configured, it runs with gogophono's own Python settings
taken out of the environment (PYTHONPATH, PYTHONHOME, and the user
site-packages in ~/.local), so nothing from gogophono's environment can leak
into AMSET's and re-create the conflict the separate environment avoids.

Kept free of heavy imports so the settings display can use it.
"""

import os
import shlex
import subprocess as sp
from pathlib import Path

DEFAULT_COMMAND = "amset"

# Python settings that would carry gogophono's packages into AMSET's interpreter
_LEAKY_VARIABLES = ("PYTHONPATH", "PYTHONHOME")

HOW_TO_CONFIGURE = (
    "Install AMSET in an environment of its own (e.g. conda create -n amset "
    "python, then pip install amset there) and set software: amset: "
    "executable_name in ~/.config/gogophono/workflow_config.yaml to its "
    "command, e.g. ~/.conda/envs/amset/bin/amset."
)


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
    """The configured command string, or None when AMSET is taken from PATH."""
    name = str(configured_entry(config).get("executable_name") or "").strip()
    return name or None


def command(config=None):
    """The command that runs AMSET, as an argument list (``~`` expanded)."""
    name = configured_command(config)
    if name is None:
        return [DEFAULT_COMMAND]
    parts = shlex.split(name)
    parts[0] = os.path.expanduser(parts[0])
    return parts


def environment(config=None, extra=None):
    """The environment to run AMSET in.

    Unchanged (None, i.e. inherited) when AMSET comes from the PATH of this
    environment; isolated from gogophono's Python settings when a separate
    command is configured. ``extra`` adds variables (e.g. MPLBACKEND).
    """
    if configured_command(config) is None:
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
    return sp.run(
        [*command(config), *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env=environment(config, extra_env),
        timeout=timeout,
    )


def describe(config=None):
    """One line for the settings display: the command and whether it exists."""
    name = configured_command(config)
    if name is None:
        return f"'{DEFAULT_COMMAND}' on the PATH (no software: amset entry)"
    raw = shlex.split(name)[0]
    first = Path(os.path.expanduser(raw))
    # a path (not a bare command looked up on the PATH) can be checked here
    if "/" in raw or os.sep in raw:
        note = "  [found]" if first.is_file() else "  [NOT FOUND on this machine]"
    else:
        note = ""
    return name + note


def check(config=None, timeout=120):
    """``(ok, message)`` from running ``amset --help`` with the configured command."""
    shown = " ".join(command(config))
    try:
        run(["--help"], cwd=os.getcwd(), config=config, timeout=timeout)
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
