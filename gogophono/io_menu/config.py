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


def _merge_defaults(default, user):
    """Recursively overlay ``user`` onto ``default``, with the user's values winning.

    Returns a new mapping holding every key from both: the user's value wherever
    they set one (including whole systems of their own the package knows nothing
    about), the packaged default wherever they did not.
    """
    merged = dict(default)
    for key, user_value in user.items():
        default_value = merged.get(key)
        if isinstance(default_value, dict) and isinstance(user_value, dict):
            merged[key] = _merge_defaults(default_value, user_value)
        else:
            merged[key] = user_value
    return merged


def load_workflow_config():
    """The workflow config: the user's file overlaid on the packaged defaults.

    The user's copy is made once (see :func:`ensure_user_workflow_config`) and is
    never rewritten afterwards, so a config created by an older version keeps
    working but would otherwise be missing every key added since - which is a
    KeyError at the point of use, not a graceful default. Merging the packaged
    defaults underneath it means newly shipped keys (a new 'qos', the 'resources'
    auto-sizing block, a whole new system) reach existing installs, while
    anything the user has set still wins. To override a new key, add just that
    key to the user file; there is no need to keep it in step otherwise.
    """
    user_config = ensure_user_workflow_config()

    with open(user_config, "r") as f:
        user_data = yaml.safe_load(f) or {}

    default_config = Path(__file__).parent.parent / "workflow_config.yaml"
    try:
        with open(default_config, "r") as f:
            default_data = yaml.safe_load(f) or {}
    except OSError:
        # no packaged default to fall back on - the user's file is all there is
        return user_data

    return _merge_defaults(default_data, user_data)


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


def apply_profile(system_config, system_name="system"):
    """Overlay the system's selected profile, if any, onto its settings.

    A system may hold named variants under ``profiles:`` - e.g. a locally built
    VASP alongside the cluster's module - and pick one with ``profile: <name>``.
    The chosen profile is laid over the system's own settings (its values win,
    lists replace lists), so a profile only needs the keys it changes. An empty
    or missing ``profile`` leaves the system as it is. A name with no matching
    profile is an error rather than a silent fallback, which would run a
    different VASP than the one asked for.
    """
    if not isinstance(system_config, dict):
        return system_config
    name = system_config.get("profile")
    if not name:
        return system_config
    profiles = system_config.get("profiles") or {}
    if name not in profiles:
        raise RuntimeError(
            f"{system_name}: profile {name!r} is not defined under 'profiles' in "
            f"workflow_config.yaml (available: {list(profiles) or 'none'})."
        )
    return _merge_defaults(system_config, profiles[name] or {})


def get_config():
    global _config
    if _config is None:
        system_name = get_system_name()
        _config = apply_profile(get_all_configs().get(system_name), system_name)
    return _config


def __getattr__(name):
    if name == "all_configs":
        return get_all_configs()
    if name == "system_name":
        return get_system_name()
    if name == "config":
        return get_config()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
