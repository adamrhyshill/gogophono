from pathlib import Path
from typing import NamedTuple
import os
import sys
import subprocess as sp
from gogophono.config import get_config, get_system_name
from gogophono.output import say
import re


class JobResources(NamedTuple):
    """HPC job resources gathered once and threaded through setup functions."""

    cores: int
    time: str
    nodes: int


def detect_python_environment():
    virtual_env = os.environ.get("VIRTUAL_ENV")
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    conda_prefix = os.environ.get("CONDA_PREFIX")
    python_exe = sys.executable

    # If a virtual environment is active, it takes priority
    if virtual_env:
        return {
            "env_type": "virtualenv",
            "env_name": Path(virtual_env).name,
            "env_path": virtual_env,
            "python_exe": python_exe,
        }

    # Otherwise fall back to conda
    if conda_env and conda_prefix:
        return {
            "env_type": "conda",
            "env_name": conda_env,
            "env_path": conda_prefix,
            "python_exe": python_exe,
        }

    # Last fallback: system Python
    return {
        "env_type": "system",
        "env_name": None,
        "env_path": None,
        "python_exe": python_exe,
    }


def validate_walltime(w):
    # Accepts:
    #   HH:MM:SS
    #   D-HH:MM:SS
    pattern = r"^(\d+-)?([0-1]?\d|2[0-3]):[0-5]\d:[0-5]\d$"
    return bool(re.match(pattern, w))


def prompt_job_resources():
    # --- walltime ---
    print("\n\n")
    while True:
        walltime = input("Enter walltime (HH:MM:SS or D-HH:MM:SS): ").strip()
        if validate_walltime(walltime):
            break
        print("Invalid format. Examples: 02:00:00 or 1-12:00:00")

    # --- cores ---
    while True:
        cores = input("Enter number of cores: ").strip()
        if cores.isdigit() and int(cores) > 0:
            cores = int(cores)
            break
        print("Cores must be a positive integer")

    # --- nodes ---
    while True:
        nodes = input("Enter number of nodes: ").strip()
        if nodes.isdigit() and int(nodes) > 0:
            nodes = int(nodes)
            break
        print("Nodes must be a positive integer")

    return JobResources(cores, walltime, nodes)


def write_job_script(job_type, job_name, cores, walltime, nodes):
    config = get_config()
    system_name = get_system_name()
    if config["type"] == "SLURM":
        if system_name == "ARCHER":
            # Extract values from YAML
            account_name = config["job"]["account"]
            pe_name = config["hpc"]["parallel_environments"]
            qos = config["hpc"]["qos"]
            anaconda_mod = config["software"]["anaconda"]["modules"][0]
            vasp_mod = config["software"]["vasp_std"]["modules"][0]

            # Detect active Python environment
            env_info = detect_python_environment()
            say(env_info)
            python_exe = env_info["python_exe"]
            if env_info["env_type"] == "virtualenv":
                activate_cmd = f"source {env_info['env_path']}/bin/activate"
            elif env_info["env_type"] == "conda":
                activate_cmd = f"conda activate {env_info['env_name']}"
            else:
                activate_cmd = ""

            # Build the script text
            script = f"""#!/bin/bash --login
#SBATCH --job-name={job_name}
#SBATCH --nodes={nodes}
#SBATCH --tasks-per-node={cores}
#SBATCH --time={walltime}
#SBATCH --account={account_name}
#SBATCH --partition={pe_name}
{f"#SBATCH --qos={qos}" if qos else ""}

# Setup the job environment (this module needs to be loaded before any other modules).

module load epcc-job-env

export LD_LIBRARY_PATH=${{LD_LIBRARY_PATH}}:/work/e05/e05/shared/ske/VASP-6.2.0/lib

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Activate the environment
{activate_cmd}
# Run the workflow
{python_exe} {job_type}
# Optional cleanup
conda deactivate
"""
        else:
            say("Making job script for SLURM systems")

            # Extract values from YAML
            account_name = config["job"]["account"]
            pe_name = config["hpc"]["parallel_environments"]
            qos = config["hpc"]["qos"]
            anaconda_mod = config["software"]["anaconda"]["modules"][0]
            vasp_mod = config["software"]["vasp_std"]["modules"][0]

            # Detect active Python environment
            env_info = detect_python_environment()
            say(env_info)
            python_exe = env_info["python_exe"]
            if env_info["env_type"] == "virtualenv":
                activate_cmd = f"source {env_info['env_path']}/bin/activate"
            elif env_info["env_type"] == "conda":
                activate_cmd = f"source activate {env_info['env_name']}"
            else:
                activate_cmd = ""

            # Build the script text
            script = f"""#!/bin/bash --login
#SBATCH -n {cores}
#SBATCH -t {walltime}
#SBATCH -p {pe_name}
#SBATCH -J {job_name}
#SBATCH -A {account_name}
{f"#SBATCH --qos={qos}" if qos else ""}

module load {anaconda_mod}
module load {vasp_mod}

# Activate the environment
{activate_cmd}
# Run the workflow
{python_exe} {job_type} {cores}

# Optional cleanup
source deactivate
"""
        return script
    elif config["type"] == "SGE":
        say("Making job script for SGE")
        ### NEED TO POPULATE THIS FOR SGE ###


def submit_job(job_path):
    # absolute path to job folder
    abs_path = Path(job_path).parent.absolute()
    # go into folder
    os.chdir(abs_path)
    # find job script name
    job_name = Path(job_path).name
    # Run sbatch command
    try:
        result = sp.run(
            ["sbatch", job_name], check=True, capture_output=True, text=True
        )
        say(f"Job {job_path} submitted successfully:")
        say(result.stdout)
    except sp.CalledProcessError as e:
        print("Error submitting job:")
        print(e.stderr)
