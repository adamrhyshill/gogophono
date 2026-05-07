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
    pkg_dir = files("phonopy_workflow") / "templates" / "vasp_inputs"

    # Populate only if empty
    if not any(user_dir.iterdir()):
        for f in pkg_dir.iterdir():
            if f.is_file():
                shutil.copy(f, user_dir)

    return user_dir


# find user config dir and check it is populated
def get_template_dir():
    user_dir = ensure_user_templates()

    # If user has modified or added templates, use them
    if any(user_dir.iterdir()):
        return user_dir

    # Fallback to package templates
    return files("phonopy_workflow") / "templates" / "vasp_inputs"


def ensure_user_workflow_config():
    # User config directory
    user_dir = Path.home() / ".config" / "gogophono"
    user_dir.mkdir(parents=True, exist_ok=True)

    # User config file
    user_config = user_dir / "workflow_config.yaml"

    # Package default config
    default_config = Path(__file__).parent / "workflow_config.yaml"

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


# override yaml with user yaml if found
all_configs = load_workflow_config()


system_name = detect_system(all_configs)
config = all_configs.get(system_name)
