# Lattice thermal conductivity runs for a set of q-point meshes.
#
# Every mesh reads the SAME fc2.hdf5 / fc3.hdf5, so none of this repeats any VASP
# work - it is the post-processing sweep that shows whether the q-point sampling
# is converged. phono3py names its output after the mesh (kappa-mNNN.hdf5), so
# the meshes do not overwrite each other and can be collected afterwards; a
# treatment other than RTA adds its own name ('-o lbte' -> kappa-mNNN.lbte.hdf5)
# so treatments do not overwrite each other either.
#
# The meshes and the command to run them are read from the job config named on
# the command line (kappa_job_<mode>.json), written by
# gogophono.phono3py_calcs.phono3py_process.phono3py_kappa_submit - keeping the
# phono3py version differences (phono3py on v4, phono3py-load before it, or
# the older explicit form,
# RTA/LBTE/Wigner flags) in the module that can be tested rather than in this
# script.
#
#   python run_phon3_kappa.py kappa_job_rta.json [n_threads]
#
# phono3py parallelises with OpenMP threads inside one process (not MPI), so the
# job's cores are handed to it as OMP_NUM_THREADS. The count is the second
# argument when the job script passes one, else the scheduler's per-node count.
#
# Submitted as a job array (one task per mesh) so the independent meshes run
# concurrently; outside an array it falls back to running them all serially.
import json
import os
import subprocess
import sys

DEFAULT_CONFIG = "kappa_job.json"


def kappa_filename(mesh, suffix=None):
    """phono3py's output name for a mesh, e.g. [11, 11, 11] -> kappa-m111111.hdf5.

    An '-o NAME' run appends '.NAME' before the extension.
    """
    base = "kappa-m%d%d%d" % tuple(mesh)
    return "{0}.{1}.hdf5".format(base, suffix) if suffix else base + ".hdf5"


def parse_args(argv):
    """(config filename, thread count or None) from the command line."""
    config = DEFAULT_CONFIG
    threads = None
    for arg in argv[1:]:
        if arg.endswith(".json"):
            config = arg
        elif arg.isdigit() and int(arg) > 0:
            threads = int(arg)
    return config, threads


def thread_count(requested):
    """Threads for phono3py: as requested, else what the scheduler allocated."""
    if requested:
        return requested
    # tasks-per-node first: it is what the job asked for, whereas
    # SLURM_CPUS_ON_NODE can count hyperthreads (256 on a 128-core ARCHER2 node)
    for name in ("SLURM_NTASKS_PER_NODE", "NSLOTS", "SLURM_CPUS_ON_NODE"):
        value = os.environ.get(name, "")
        # SLURM can report per-node lists such as "128(x2)"; take the first count
        digits = value.split("(")[0].split(",")[0]
        if digits.isdigit() and int(digits) > 0:
            return int(digits)
    return None


def run_mesh(mesh, config, env):
    """Run one mesh, returning True on success.

    A mesh whose kappa file is already present is skipped, so the job (or a
    single array task) can be resubmitted after a timeout without repeating
    finished work. The primary form is 'phono3py phono3py_disp.yaml' on v4 and
    'phono3py-load phono3py_disp.yaml' before; the explicit older form
    (--fc2 --fc3 [--nac]) is tried only if that is missing or fails, so a mixed
    cluster does not need configuring up front.
    """
    suffix = config.get("output_suffix")
    out_file = kappa_filename(mesh, suffix)
    if os.path.isfile(out_file):
        print("INFO: {0} already present - skipping.".format(out_file))
        return True

    mesh_args = ["--mesh"] + [str(n) for n in mesh]
    output_args = ["-o", suffix] if suffix else []
    forms = [config["primary"]]
    if config.get("fallback"):
        forms.append(config["fallback"])

    for form in forms:
        cmd = (
            list(form)
            + list(config.get("mode_args", []))
            + output_args
            + list(config.get("temperature_args", []))
            + mesh_args
        )
        print("INFO: running {0}".format(" ".join(cmd)))
        try:
            result = subprocess.run(cmd, env=env)
        except OSError:
            # an install without this entry point (phono3py-load is missing on some
            # clusters' modules) - move on to the next form instead of crashing
            print("INFO: '{0}' is not available here.".format(cmd[0]))
            continue
        if result.returncode == 0 and os.path.isfile(out_file):
            print("INFO: {0} written.".format(out_file))
            return True
        print(
            "WARNING: command failed (exit {0}) for mesh {1}.".format(
                result.returncode, mesh
            )
        )

    print("ERROR: no command form produced {0}.".format(out_file))
    return False


if __name__ == "__main__":
    config_name, requested_threads = parse_args(sys.argv)
    if not os.path.isfile(config_name):
        print("Error: Required file '{0}' not found.".format(config_name))
        sys.exit(1)

    with open(config_name) as handle:
        config = json.load(handle)

    meshes = config.get("meshes") or []
    if not meshes:
        print("Error: no meshes listed in {0}.".format(config_name))
        sys.exit(1)

    # the job script exports OMP_NUM_THREADS=1 on some systems (it suits the
    # MPI VASP runs); phono3py needs the opposite, so it is overridden here
    env = dict(os.environ)
    threads = thread_count(requested_threads)
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
        print("INFO: phono3py will use {0} OpenMP thread(s).".format(threads))

    # Job-array mode: each task handles exactly one mesh, chosen by its 1-based
    # array index (SLURM --array=1-N, or SGE -t 1-N). Outside an array both are
    # unset and every mesh runs serially in this one job.
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get("SGE_TASK_ID")
    if task_id is not None:
        idx = int(task_id)
        if idx < 1 or idx > len(meshes):
            print(
                "Error: array task {0} out of range 1-{1}.".format(idx, len(meshes))
            )
            sys.exit(1)
        mesh = meshes[idx - 1]
        print("INFO: array task {0}/{1} -> mesh {2}".format(idx, len(meshes), mesh))
        sys.exit(0 if run_mesh(mesh, config, env) else 1)

    failures = [mesh for mesh in meshes if not run_mesh(mesh, config, env)]

    if failures:
        print(
            "ERROR: {0} of {1} mesh(es) failed: {2}".format(
                len(failures), len(meshes), failures
            )
        )
        sys.exit(1)

    print("INFO: all {0} mesh(es) complete.".format(len(meshes)))
    sys.exit(0)
