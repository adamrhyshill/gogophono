# Single-point force calculations for phonopy displacements.
# Runs one static VASP calculation per displaced supercell (POSCAR-XXX), each
# in its own disp-XXX subfolder, so the forces can be collected into FORCE_SETS
# afterwards. The displacements must NOT be relaxed (the INCAR is written with
# IBRION=-1, NSW=0 by the setup step) or the forces would no longer correspond
# to the intended displacement.
import glob
import os
import shutil
import sys
import time

import gogophono.tools.vasp_parse as vp
from gogophono.io_menu.config import config

if len(sys.argv) > 1:
    RunVASP = f'{config["software"]["vasp_std"]["executable_cmd"]} {sys.argv[1]} {config["software"]["vasp_std"]["executable_name"]}'
else:
    RunVASP = f'{config["software"]["vasp_std"]["executable_cmd"]} {config["software"]["vasp_std"]["executable_name"]}'

if __name__ == "__main__":
    # Shared VASP inputs must be present in the phonopy folder.

    for req_file in r"INCAR", r"POTCAR":
        if not os.path.isfile(req_file):
            print(r"Error: Required file '{0}' not found.".format(req_file))
            sys.exit(1)

    # Displacement supercells written by 'phonopy -d' (POSCAR-001, POSCAR-002, ...).

    disp_files = sorted(
        f for f in glob.glob(r"POSCAR-*") if f.split("-")[-1].isdigit()
    )

    if not disp_files:
        print("Error: no displacement files (POSCAR-XXX) found.")
        sys.exit(1)

    failures = []

    for disp in disp_files:
        num = disp.split("-")[-1]
        job_dir = r"disp-{0}".format(num)

        # Skip displacements that already have a completed run, so the job can be
        # resubmitted after a timeout without repeating finished work.

        outcar = os.path.join(job_dir, r"OUTCAR")

        if os.path.isfile(outcar) and vp.check_complete(outcar) != -1:
            print("INFO: {0} already complete - skipping.".format(job_dir))
            continue

        os.makedirs(job_dir, exist_ok=True)

        # Copy shared inputs into the displacement folder.

        for input_file in r"INCAR", r"POTCAR":
            shutil.copy(input_file, os.path.join(job_dir, input_file))

        if os.path.isfile(r"KPOINTS"):
            shutil.copy(r"KPOINTS", os.path.join(job_dir, r"KPOINTS"))

        # This displacement's supercell becomes the POSCAR for the run.

        shutil.copy(disp, os.path.join(job_dir, r"POSCAR"))

        # Run a single static VASP calculation.

        os.chdir(job_dir)

        os.system('{0} | tee "../{1}.out"'.format(RunVASP, job_dir))
        time.sleep(10)

        os.chdir("..")

        # Confirm the run finished cleanly.

        if vp.check_complete(outcar) == -1:
            print("Error: VASP run failed in {0}.".format(job_dir))
            failures.append(job_dir)
        else:
            print("INFO: {0} complete.".format(job_dir))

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
