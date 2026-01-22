from pathlib import Path
import os
import sys
import subprocess as sp
from phonopy_workflow.config import config, system_name


import sys
import os
from pathlib import Path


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


def write_job_script(job_type, job_name, cores, walltime):
    if config["type"] == "SLURM":
        if system_name == "ARCHER":
            print("Making job script for ARCHER")
            print("Define environs")
            print("Load modules")
            print("Run calc command")
        else:
            print("Making job script for SLURM systems")

            # Extract values from YAML
            account_name = config["job"]["account"]
            pe_name = config["hpc"]["parallel_environments"]
            anaconda_mod = config["software"]["anaconda"]["modules"][0]
            vasp_mod = config["software"]["vasp_std"]["modules"][0]

            # Detect active Python environment
            env_info = detect_python_environment()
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
        print("Making job script for SGE")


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
        print("Job submitted successfully:")
        print(result.stdout)
    except sp.CalledProcessError as e:
        print("Error submitting job:")
        print(e.stderr)
