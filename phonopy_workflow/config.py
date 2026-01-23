import yaml
from pathlib import Path

## methods to find system name
import socket

# Manual fallback mapping
HOST_MAP = {
    "ln02": "ARCHER",
    "ln03": "ARCHER",
    "ln04": "ARCHER",
    # add more as needed
}


def load_workflow_config():
    # 1. User override in home directory
    user_config = Path("~").expanduser() / "workflow_config.yaml"
    if user_config.exists():
        with open(user_config, "r") as f:
            return yaml.safe_load(f)

    # 2. Fallback to package default
    default_config = Path(__file__).parent / "workflow_config.yaml"
    with open(default_config, "r") as f:
        return yaml.safe_load(f)


def detect_system(all_configs):
    hostname = socket.gethostname()
    parts = hostname.split(".")

    # 1. Try to match any hostname component to a YAML key
    for part in parts:
        if part in all_configs:
            return part

    # 2. Try manual hostname → system mapping
    short = parts[0]  # e.g. "ln02"
    if short in HOST_MAP:
        return HOST_MAP[short]

    # 3. Nothing matched
    raise RuntimeError(
        f"Could not detect system from hostname '{hostname}'. "
        f"Available YAML systems: {list(all_configs.keys())}"
    )


# override yaml with user yaml if found
all_configs = load_workflow_config()


system_name = detect_system(all_configs)
config = all_configs.get(system_name)
