from pathlib import Path
import os
import sys
import subprocess as sp
from phonopy_workflow.config import config, system_name


def detect_python_environment():
    # Conda environment name (e.g. "Phono3py")
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")

    # Full conda prefix path (e.g. /home/user/miniconda3/envs/Phono3py)
    conda_prefix = os.environ.get("CONDA_PREFIX")

    # Virtualenv / venv path
    virtual_env = os.environ.get("VIRTUAL_ENV")

    # Python executable path
    python_exe = sys.executable

    return {
        "conda_env": conda_env,
        "conda_prefix": conda_prefix,
        "virtual_env": virtual_env,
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
            print(account_name)
            pe_name = config["hpc"]["parallel_environments"]
            print(account_name)
            anaconda_mod = config["software"]["anaconda"]["modules"][0]
            print(account_name)
            vasp_mod = config["software"]["vasp_std"]["modules"][0]
            print(account_name)

            # Detect active Python environment
            env_info = detect_python_environment()
            conda_env = env_info["conda_env"]
            python_exe = env_info["python_exe"]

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
source activate {conda_env}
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
