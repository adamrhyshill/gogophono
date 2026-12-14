# AMSET transport runs, one per folder.
#
# The runs, the AMSET command and the band structure (vasprun.xml) are read from
# the job file named on the command line (amset_jobs_<k>.json), written by
# gogophono.transport.amset_runs. Each run folder already holds its
# settings.yaml; AMSET writes amset.log, transport_<mesh>.json and
# mesh_<mesh>.h5 there. vasprun.xml is linked in for the run and removed after
# it (wavefunction.h5 and deformation.h5 are named by absolute path in the
# settings, so they are not copied).
#
#   python run_amset.py amset_jobs_1.json [--offset=N] [n_workers]
#
# AMSET parallelises with worker processes on one node; n_workers is the job's
# core count when the job script passes one, else the scheduler's per-node
# count.
#
# Submitted as a job array (one task per run) so the independent runs execute
# concurrently; outside an array it runs them all one after another. A run that
# has already written its transport json is skipped, so the job (or one array
# task) can be resubmitted after a timeout without repeating finished work. An
# array bigger than the scheduler allows is split in parts; each later part
# passes --offset, so its task i runs run N + i.
import glob
import json
import os
import shutil
import subprocess
import sys


def parse_args(argv):
    """(job file, offset, worker count or None) from the command line."""
    job, offset, workers = None, 0, None
    for arg in argv[1:]:
        if arg.endswith(".json"):
            job = arg
        elif arg.startswith("--offset="):
            offset = int(arg.split("=", 1)[1])
        elif arg.isdigit() and int(arg) > 0:
            workers = int(arg)
    return job, offset, workers


def worker_count(requested):
    """Workers for AMSET: as requested, else what the scheduler allocated."""
    if requested:
        return requested
    for name in ("SLURM_NTASKS_PER_NODE", "NSLOTS", "SLURM_CPUS_ON_NODE"):
        value = os.environ.get(name, "")
        digits = value.split("(")[0].split(",")[0]
        if digits.isdigit() and int(digits) > 0:
            return int(digits)
    return None


def amset_environment(isolated):
    """The environment AMSET runs in. AMSET from an environment of its own must
    not pick up gogophono's Python packages."""
    env = dict(os.environ)
    if isolated:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PYTHONNOUSERSITE"] = "1"
    return env


def finished(run_dir):
    return bool(glob.glob(os.path.join(run_dir, "transport_*.json")))


def link_vasprun(source, run_dir):
    target = os.path.join(run_dir, "vasprun.xml")
    if os.path.lexists(target):
        os.remove(target)
    try:
        os.symlink(source, target)
    except (OSError, NotImplementedError):
        shutil.copy(source, target)
    return target


def run_one(run_dir, job, workers, env):
    """Run AMSET in ``run_dir``; True when it wrote its transport json."""
    if finished(run_dir):
        print("INFO: {0} already finished - skipping.".format(run_dir))
        return True
    if not os.path.isfile(os.path.join(run_dir, "settings.yaml")):
        print("ERROR: no settings.yaml in {0}.".format(run_dir))
        return False
    if not os.path.isfile(job["vasprun"]):
        print("ERROR: the band structure {0} is missing.".format(job["vasprun"]))
        return False

    target = link_vasprun(job["vasprun"], run_dir)
    cmd = list(job["command"]) + ["run", "-s", "settings.yaml"]
    if workers:
        cmd += ["--nworkers", str(workers)]
    print("INFO: running {0} in {1}".format(" ".join(cmd), run_dir))
    sys.stdout.flush()
    try:
        code = subprocess.run(cmd, cwd=run_dir, env=env).returncode
    except OSError as exc:
        print("ERROR: could not start AMSET ({0}): {1}".format(cmd[0], exc))
        code = 127
    finally:
        try:
            os.remove(target)
        except OSError:
            pass
    if code == 0 and finished(run_dir):
        print("INFO: {0} finished.".format(run_dir))
        return True
    print(
        "ERROR: AMSET failed in {0} (exit {1}) - see its amset.log.".format(
            run_dir, code
        )
    )
    return False


if __name__ == "__main__":
    job_file, offset, requested = parse_args(sys.argv)
    if not job_file or not os.path.isfile(job_file):
        print("Error: job file '{0}' not found.".format(job_file))
        sys.exit(1)
    with open(job_file) as handle:
        job = json.load(handle)
    runs = job.get("runs") or []
    if not runs:
        print("Error: no runs listed in {0}.".format(job_file))
        sys.exit(1)

    workers = worker_count(requested)
    env = amset_environment(job.get("isolated"))

    # Job-array mode: each task handles exactly one run, chosen by its 1-based
    # array index (SLURM --array=1-N, or SGE -t 1-N) plus this part's offset.
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get("SGE_TASK_ID")
    if task_id is not None and task_id.isdigit():
        idx = offset + int(task_id)
        if idx < 1 or idx > len(runs):
            print("Error: array task {0} out of range 1-{1}.".format(idx, len(runs)))
            sys.exit(1)
        print("INFO: array task {0}/{1} -> {2}".format(idx, len(runs), runs[idx - 1]))
        sys.exit(0 if run_one(runs[idx - 1], job, workers, env) else 1)

    failures = [run for run in runs if not run_one(run, job, workers, env)]
    if failures:
        print("ERROR: {0} of {1} run(s) failed: {2}".format(
            len(failures), len(runs), ", ".join(failures)))
        sys.exit(1)
    print("INFO: all {0} run(s) finished.".format(len(runs)))
    sys.exit(0)
