# Single-point force calculations for phonopy displacements.
# Runs one static VASP calculation per displaced supercell (POSCAR-XXX), each
# in its own disp-XXX subfolder, so the forces can be collected into FORCE_SETS
# afterwards. The displacements must NOT be relaxed (the INCAR is written with
# IBRION=-1, NSW=0 by the setup step) or the forces would no longer correspond
# to the intended displacement.
#
# Submitted as a SLURM job array (one array task per displacement) so the
# independent runs execute concurrently; when run outside an array (no
# SLURM_ARRAY_TASK_ID) it falls back to running every displacement serially in
# the one job.
#
#   python run_phon_sp.py [--offset=N] [n_cores]
#
# A displacement set bigger than the scheduler's array limit is submitted as
# several arrays; each later part passes --offset, so its task i runs
# displacement N + i. n_cores is the MPI rank count for VASP (absent on systems
# whose launcher works it out, e.g. srun on ARCHER).
import glob
import os
import shutil
import sys
import time

import gogophono.tools.vasp_parse as vp
from gogophono.io_menu.config import config


def parse_args(argv):
    """(offset, n_cores or None) from the command line."""
    offset, cores = 0, None
    for arg in argv[1:]:
        if arg.startswith("--offset="):
            offset = int(arg.split("=", 1)[1])
        elif arg.isdigit():
            cores = arg
    return offset, cores


OFFSET, CORES = parse_args(sys.argv)

if CORES is not None:
    RunVASP = f'{config["software"]["vasp_std"]["executable_cmd"]} {CORES} {config["software"]["vasp_std"]["executable_name"]}'
else:
    RunVASP = f'{config["software"]["vasp_std"]["executable_cmd"]} {config["software"]["vasp_std"]["executable_name"]}'


def run_displacement(disp):
    """Run one displaced supercell (POSCAR-XXX) in its own disp-XXX folder.

    Returns True on a clean VASP finish, False on failure. A displacement whose
    disp-XXX/OUTCAR already shows a completed run is skipped, so the job (or a
    single array task) can be resubmitted after a timeout without repeating
    finished work.
    """
    num = disp.split("-")[-1]
    job_dir = "disp-{0}".format(num)
    outcar = os.path.join(job_dir, "OUTCAR")

    if os.path.isfile(outcar) and vp.check_complete(outcar) != -1:
        print("INFO: {0} already complete - skipping.".format(job_dir))
        return True

    os.makedirs(job_dir, exist_ok=True)

    # Copy shared inputs into the displacement folder.
    for input_file in "INCAR", "POTCAR":
        shutil.copy(input_file, os.path.join(job_dir, input_file))

    if os.path.isfile("KPOINTS"):
        shutil.copy("KPOINTS", os.path.join(job_dir, "KPOINTS"))

    # This displacement's supercell becomes the POSCAR for the run.
    shutil.copy(disp, os.path.join(job_dir, "POSCAR"))

    # Run a single static VASP calculation.
    os.chdir(job_dir)
    os.system('{0} | tee "../{1}.out"'.format(RunVASP, job_dir))
    time.sleep(10)
    os.chdir("..")

    # Confirm the run finished cleanly.
    if vp.check_complete(outcar) == -1:
        print("Error: VASP run failed in {0}.".format(job_dir))
        return False
    print("INFO: {0} complete.".format(job_dir))
    return True


if __name__ == "__main__":
    # Shared VASP inputs must be present in the phonopy folder.
    for req_file in "INCAR", "POTCAR":
        if not os.path.isfile(req_file):
            print("Error: Required file '{0}' not found.".format(req_file))
            sys.exit(1)

    # Displacement supercells written by 'phonopy -d' (POSCAR-001, POSCAR-002, ...).
    disp_files = sorted(
        f for f in glob.glob("POSCAR-*") if f.split("-")[-1].isdigit()
    )

    if not disp_files:
        print("Error: no displacement files (POSCAR-XXX) found.")
        sys.exit(1)

    # Job-array mode: each task handles exactly one displacement, chosen by its
    # 1-based array index (SLURM --array=1-N, or SGE -t 1-N). Outside an array
    # both are unset and we run every displacement serially instead.
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID") or os.environ.get(
        "SGE_TASK_ID"
    )
    if task_id is not None:
        # this part of a split submission starts after OFFSET displacements
        idx = OFFSET + int(task_id)
        if idx < 1 or idx > len(disp_files):
            print(
                "Error: array task {0} (offset {1}) out of range 1-{2}.".format(
                    task_id, OFFSET, len(disp_files)
                )
            )
            sys.exit(1)
        disp = disp_files[idx - 1]
        print("INFO: array task {0}/{1} -> {2}".format(idx, len(disp_files), disp))
        sys.exit(0 if run_displacement(disp) else 1)

    # Serial fallback: run all displacements one after another in this job.
    failures = [
        "disp-{0}".format(disp.split("-")[-1])
        for disp in disp_files
        if not run_displacement(disp)
    ]

    if failures:
        print(
            "ERROR: {0} of {1} displacement run(s) failed: {2}".format(
                len(failures), len(disp_files), failures
            )
        )
        sys.exit(1)

    print(
        "INFO: all {0} displacement single-points complete.".format(len(disp_files))
    )
    sys.exit(0)
