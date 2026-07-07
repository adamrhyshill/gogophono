import yaml
import shutil
from pathlib import Path
from importlib.resources import files

## methods to find system name
import socket

# Manual fallback mapping
HOST_MAP = {
    "ln02": "ARCHER",
    "ln03": "ARCHER",
    "ln04": "ARCHER",
    # add more as needed
}


def ensure_user_templates():
    # User directory
    user_dir = Path.home() / ".config" / "gogophono" / "templates" / "vasp_inputs"
    user_dir.mkdir(parents=True, exist_ok=True)

    # Package default templates
    pkg_dir = files("gogophono") / "templates" / "vasp_inputs"

    # Copy across any packaged template the user does not already have. This is
    # per-file (not all-or-nothing) so newly shipped templates - e.g. the
    # INCAR_phon_* force-calc templates - reach existing installs, while a
    # user's edited copies are never overwritten.
    for f in pkg_dir.iterdir():
        if f.is_file() and not (user_dir / f.name).exists():
            shutil.copy(f, user_dir)

    return user_dir


# find user config dir and check it is populated
def get_template_dir():
    user_dir = ensure_user_templates()

    # If user has modified or added templates, use them
    if any(user_dir.iterdir()):
        return user_dir

    # Fallback to package templates
    return files("gogophono") / "templates" / "vasp_inputs"


def ensure_user_workflow_config():
    # User config directory
    user_dir = Path.home() / ".config" / "gogophono"
    user_dir.mkdir(parents=True, exist_ok=True)

    # User config file
    user_config = user_dir / "workflow_config.yaml"

    # Package default config (lives in the package root, one level up from io_menu)
    default_config = Path(__file__).parent.parent / "workflow_config.yaml"

    # Copy default only if user does not have one
    if not user_config.exists():
        shutil.copy(default_config, user_config)

    return user_config


def load_workflow_config():
    user_config = ensure_user_workflow_config()

    # Always load the user config
    with open(user_config, "r") as f:
        return yaml.safe_load(f)


def detect_system(all_configs):
    hostname = socket.gethostname()
    parts = hostname.split(".")

    # 1. Try to match any hostname component to a YAML key
    for part in parts:
        if part in all_configs:
            return part

    # 2. ARCHER2 detection (login nodes or compute nodes)
    short = parts[0]  # e.g. "ln02" or "nid001234"
    if short.startswith("ln") or short.startswith("nid"):
        if "ARCHER" in all_configs:
            return "ARCHER"

    # 3. Try manual hostname → system mapping
    if short in HOST_MAP:
        return HOST_MAP[short]

    # 4. Nothing matched
    raise RuntimeError(
        f"Could not detect system from hostname '{hostname}'. "
        f"Available YAML systems: {list(all_configs.keys())}"
    )


# System detection is deferred and cached rather than run at import time, so
# that importing this module (and the package) does not fail on hosts that are
# not registered in the YAML. Package code should call the accessor functions;
# the module-level ``all_configs`` / ``system_name`` / ``config`` names remain
# available (computed on first access) via __getattr__ for backward
# compatibility with the standalone job templates.
_all_configs = None
_system_name = None
_config = None


def get_all_configs():
    global _all_configs
    if _all_configs is None:
        _all_configs = load_workflow_config()
    return _all_configs


def get_system_name():
    global _system_name
    if _system_name is None:
        _system_name = detect_system(get_all_configs())
    return _system_name


def get_config():
    global _config
    if _config is None:
        _config = get_all_configs().get(get_system_name())
    return _config


def __getattr__(name):
    if name == "all_configs":
        return get_all_configs()
    if name == "system_name":
        return get_system_name()
    if name == "config":
        return get_config()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
