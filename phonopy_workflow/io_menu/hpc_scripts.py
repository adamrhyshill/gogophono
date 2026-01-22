from pathlib import Path
import os
import subprocess as sp
from phonopy_workflow.config import config, system_name


def write_SGE_script(partition_name, num_tasks, array, job_name, modules, env, command):
    print("do something")


def write_SLURM_script(
    partition_name, num_tasks, array, job_name, modules, env, command
):
    if system_name == "ARCHER":
        print("Making job script for ARCHER")
        print("Define environs")
        print("Load modules")
        print("Run calc command")
    else:
        print("Making job script for other systems")
        print("Define environs")
        print("Load modules")
        print("Run calc command")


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
