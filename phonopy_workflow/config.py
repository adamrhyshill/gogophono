import socket
import yaml
from pathlib import Path

HOST_MAP = {
    "ln03": "ARCHER",
    "ln04": "ARCHER",
    # add more as needed
}


## methods to find system name
import socket

# Manual fallback mapping
HOST_MAP = {
    "ln02": "ARCHER",
    "ln03": "ARCHER2",
    # add more as needed
}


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


# read yaml config file
CONFIG_PATH = Path(__file__).parent / "workflow_config.yaml"

with open(CONFIG_PATH, "r") as f:
    all_configs = yaml.safe_load(f)

system_name = detect_system(all_configs)
config = all_configs.get(system_name)
