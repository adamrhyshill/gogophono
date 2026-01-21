import os
import socket
import yaml
from pathlib import Path

HOST_MAP = {
    "ln03": "ARCHER",
    "ln04": "ARCHER",
    # add more as needed
}


## methods to find system name
def detect_system():
    # 1. Scheduler variable (if available)
    if "SLURM_CLUSTER_NAME" in os.environ:
        return os.environ["SLURM_CLUSTER_NAME"]

    # 2. Hostname mapping
    hostname = socket.gethostname().split(".")[0]
    if hostname in HOST_MAP:
        return HOST_MAP[hostname]

    # 3. Fallback: hostname prefix
    return hostname.split("-")[0]


# read yaml config file
CONFIG_PATH = Path(__file__).parent / "workflow_config.yaml"

with open(CONFIG_PATH, "r") as f:
    all_configs = yaml.safe_load(f)

system_name = detect_system()

if system_name not in all_configs:
    raise KeyError(f"Unknown system '{system_name}' in workflow_config.yaml")

config = all_configs[system_name]
