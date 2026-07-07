# DFPT dielectric tensor + Born effective charge calculation for a phonopy
# BORN file. A single static VASP run (LEPSILON=.TRUE.) on the phonon unit cell;
# the BORN file is generated from the resulting vasprun.xml afterwards with
# phonopy-vasp-born.
import os
import sys
import time

import gogophono.tools.vasp_parse as vp
from gogophono.io_menu.config import config

if len(sys.argv) > 1:
    RunVASP = f'{config["software"]["vasp_std"]["executable_cmd"]} {sys.argv[1]} {config["software"]["vasp_std"]["executable_name"]}'
else:
    RunVASP = f'{config["software"]["vasp_std"]["executable_cmd"]} {config["software"]["vasp_std"]["executable_name"]}'

if __name__ == "__main__":
    # Required VASP input files must be present.

    for req_file in r"INCAR", r"POSCAR", r"POTCAR":
        if not os.path.isfile(req_file):
            print(r"Error: Required file '{0}' not found.".format(req_file))
            sys.exit(1)

    # Run the single DFPT calculation in place.

    os.system('{0} | tee "born.out"'.format(RunVASP))
    time.sleep(10)

    # Confirm the run finished cleanly.

    if vp.check_complete(r"OUTCAR") == -1:
        print("Error: DFPT dielectric/Born-charge calculation failed to complete.")
        sys.exit(1)

    print("INFO: DFPT dielectric/Born-charge calculation complete.")
    sys.exit(0)
