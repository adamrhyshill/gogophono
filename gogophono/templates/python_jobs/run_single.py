# A single VASP run with whatever INCAR is present in the folder. Used by the
# QHA volume calculations for the static single-point case (an ISIF=4
# fixed-volume relaxation uses run_opt.py instead, which restarts until the
# relaxation converges). Checks the run completed cleanly.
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

    # Run VASP once in place.

    os.system('{0} | tee "vasp.out"'.format(RunVASP))
    time.sleep(10)

    # Confirm the run finished cleanly.

    if vp.check_complete(r"OUTCAR") == -1:
        print("Error: VASP run failed to complete.")
        sys.exit(1)

    print("INFO: VASP run complete.")
    sys.exit(0)
