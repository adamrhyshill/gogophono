# Lattice thermal conductivity runs for a set of q-point meshes.
#
# Every mesh reads the SAME fc2.hdf5 / fc3.hdf5, so none of this repeats any VASP
# work - it is the post-processing sweep that shows whether the q-point sampling
# is converged. phono3py names its output after the mesh (kappa-mNNN.hdf5), so
# the meshes do not overwrite each other and can be collected afterwards; a
# treatment other than RTA is stored under its own name (kappa-mNNN.lbte.hdf5)
# so treatments do not overwrite each other either.
#
# Each mesh runs in its own work folder, kappa_work/<mode>-m<NNN>/, holding links
# to the shared inputs, and its kappa file is moved up under that name when it is
# done. phono3py's own '-o NAME' cannot do the renaming: up to v3 it added
# '.NAME' to the kappa file, but from v4 it only renames phono3py.yaml. The work
# folder also gives each array task its own phono3py.yaml (phono3py writes it
# last, every run), so concurrent tasks - or a leftover phono3py.yaml that cannot
# be overwritten - cannot fail a run whose kappa file was already written.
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
import glob
import json
import os
import shutil
import subprocess
import sys

DEFAULT_CONFIG = "kappa_job.json"

# where each mesh runs (see the header), relative to the phono3py folder
WORK_ROOT = "kappa_work"

# the files any of the command forms may read from the phono3py folder
KAPPA_INPUTS = (
    "phono3py_disp.yaml",
    "fc2.hdf5",
    "fc3.hdf5",
    "BORN",
    "POSCAR",
    "FORCES_FC3",
    "FORCES_FC2",
)


def kappa_filename(mesh, suffix=None):
    """The stored name for a mesh, e.g. [11, 11, 11] -> kappa-m111111.hdf5.

    A treatment other than RTA has '.NAME' before the extension.
    """
    base = "kappa-m%d%d%d" % tuple(mesh)
    return "{0}.{1}.hdf5".format(base, suffix) if suffix else base + ".hdf5"


def work_dir(mesh, config):
    """This mesh's work folder, e.g. kappa_work/lbte-m111111."""
    mode = config.get("mode") or config.get("output_suffix") or "rta"
    return os.path.join(WORK_ROOT, "{0}-m{1}".format(mode, "%d%d%d" % tuple(mesh)))


def prepare_work_dir(work):
    """Create the work folder, linking (or, failing that, copying) the inputs."""
    if not os.path.isdir(work):
        os.makedirs(work)
    for name in KAPPA_INPUTS:
        if not os.path.isfile(name):
            continue
        target = os.path.join(work, name)
        if os.path.lexists(target):
            os.remove(target)
        try:
            os.symlink(os.path.abspath(name), target)
        except (OSError, NotImplementedError, AttributeError):
            shutil.copy2(name, target)


def clear_outputs(work):
    """Remove kappa files left in the work folder by an earlier attempt, so a
    part-written one is never taken for this attempt's result."""
    for path in glob.glob(os.path.join(work, "kappa-m*.hdf5")):
        os.remove(path)


def find_output(work, mesh):
    """The kappa file phono3py wrote for this mesh in the work folder, or None.

    phono3py's plain name first; otherwise a single other kappa-mNNN*.hdf5 (a
    plugin solver may add its own tag), never a per-grid-point '-gp' file.
    """
    base = "kappa-m%d%d%d" % tuple(mesh)
    plain = os.path.join(work, base + ".hdf5")
    if os.path.isfile(plain):
        return plain
    found = [
        path
        for path in glob.glob(os.path.join(work, base + "*.hdf5"))
        if "-gp" not in os.path.basename(path)
    ]
    return found[0] if len(found) == 1 else None


def kappa_complete(path):
    """True when path is a readable HDF5 kappa file (not one cut off part-way).

    Only needed when phono3py exits non-zero; without h5py the file cannot be
    checked, and is not trusted.
    """
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            keys = list(handle.keys())
    except Exception:
        return False
    return "temperature" in keys and any(k.startswith("kappa") for k in keys)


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

    The run happens in the mesh's work folder (see the header). A non-zero exit
    still counts when the kappa file it left is complete: phono3py writes
    phono3py.yaml after the kappa file, and a failure there loses nothing. The
    work folder is removed on success and kept on failure, for inspection.
    """
    suffix = config.get("output_suffix")
    out_file = kappa_filename(mesh, suffix)
    if os.path.isfile(out_file):
        print("INFO: {0} already present - skipping.".format(out_file))
        return True

    work = work_dir(mesh, config)
    prepare_work_dir(work)

    mesh_args = ["--mesh"] + [str(n) for n in mesh]
    forms = [config["primary"]]
    if config.get("fallback"):
        forms.append(config["fallback"])

    for form in forms:
        cmd = (
            list(form)
            + list(config.get("mode_args", []))
            + list(config.get("temperature_args", []))
            + mesh_args
        )
        clear_outputs(work)
        print("INFO: running {0} (in {1})".format(" ".join(cmd), work))
        try:
            result = subprocess.run(cmd, env=env, cwd=work)
        except OSError:
            # an install without this entry point (phono3py-load is missing on some
            # clusters' modules) - move on to the next form instead of crashing
            print("INFO: '{0}' is not available here.".format(cmd[0]))
            continue
        produced = find_output(work, mesh)
        if produced and (result.returncode == 0 or kappa_complete(produced)):
            if result.returncode != 0:
                print(
                    "WARNING: phono3py exited {0} for mesh {1} after writing a "
                    "complete kappa file - keeping it (the error came after; see "
                    "the traceback above).".format(result.returncode, mesh)
                )
            os.replace(produced, out_file)
            shutil.rmtree(work, ignore_errors=True)
            print("INFO: {0} written.".format(out_file))
            return True
        print(
            "WARNING: command failed (exit {0}) for mesh {1}{2}.".format(
                result.returncode,
                mesh,
                " - its kappa file is incomplete" if produced else "",
            )
        )

    clear_outputs(work)
    print(
        "ERROR: no command form produced {0}. The work folder {1} is kept for "
        "inspection.".format(out_file, work)
    )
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
