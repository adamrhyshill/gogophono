# Lattice thermal conductivity runs for a set of q-point meshes.
#
# Every mesh reads the SAME fc2.hdf5 / fc3.hdf5, so none of this repeats any VASP
# work - it is the post-processing sweep that shows whether the q-point sampling
# is converged. phono3py names its output after the mesh (kappa-mNNN.hdf5), so
# the meshes do not overwrite each other and can be collected afterwards.
#
# The meshes and the command to run them are read from kappa_job.json, written by
# gogophono.phono3py_calcs.phono3py_process.phono3py_kappa_submit - keeping the
# phono3py version differences (v3 vs v4 command forms, RTA/LBTE/Wigner flags) in
# the module that can be tested rather than in this script.
#
# Submitted as a job array (one task per mesh) so the independent meshes run
# concurrently; outside an array it falls back to running them all serially.
import json
import os
import subprocess
import sys

CONFIG = "kappa_job.json"


def kappa_filename(mesh):
    """phono3py's output name for a mesh, e.g. [11, 11, 11] -> kappa-m111111.hdf5."""
    return "kappa-m%d%d%d.hdf5" % tuple(mesh)


def run_mesh(mesh, config):
    """Run one mesh, returning True on success.

    A mesh whose kappa file is already present is skipped, so the job (or a
    single array task) can be resubmitted after a timeout without repeating
    finished work. The v3 command form is tried only if the primary one fails,
    so a mixed cluster does not need configuring up front.
    """
    out_file = kappa_filename(mesh)
    if os.path.isfile(out_file):
        print("INFO: {0} already present - skipping.".format(out_file))
        return True

    mesh_args = ["--mesh"] + [str(n) for n in mesh]
    forms = [config["primary"]]
    if config.get("fallback"):
        forms.append(config["fallback"])

    for form in forms:
        cmd = list(form) + list(config.get("mode_args", [])) + mesh_args
        print("INFO: running {0}".format(" ".join(cmd)))
        result = subprocess.run(cmd)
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
    if not os.path.isfile(CONFIG):
        print("Error: Required file '{0}' not found.".format(CONFIG))
        sys.exit(1)

    with open(CONFIG) as handle:
        config = json.load(handle)

    meshes = config.get("meshes") or []
    if not meshes:
        print("Error: no meshes listed in {0}.".format(CONFIG))
        sys.exit(1)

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
        sys.exit(0 if run_mesh(mesh, config) else 1)

    failures = [mesh for mesh in meshes if not run_mesh(mesh, config)]

    if failures:
        print(
            "ERROR: {0} of {1} mesh(es) failed: {2}".format(
                len(failures), len(meshes), failures
            )
        )
        sys.exit(1)

    print("INFO: all {0} mesh(es) complete.".format(len(meshes)))
    sys.exit(0)
