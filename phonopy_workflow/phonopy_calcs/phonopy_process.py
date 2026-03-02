import os
import shutil

from pathlib import Path
from phonopy_workflow.io_menu.file_validation import validate_file, get_file_path
import phonopy_workflow.tools.vasp_parse as vp
import phonopy_workflow.io_menu.hpc_scripts as hpc
import pandas as pd
import os
import subprocess as sp

from importlib_resources import files


def phonopy_setup(disp_values, opt_folder_path, exists, silent=True):
    # template directory for scripts to copy
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"
    parent_folder = Path(opt_folder_path).parent

    # make opt folder
    phon_folder_path = Path(parent_folder / "2_phonopy_calcs")
    os.makedirs(phon_folder_path, exist_ok=True)

    # copy files to simulation folder if optimisation exists
    if exists:
        # copy POSCAR from conv
        new_poscar_path = Path(opt_folder_path / "POSCAR.Opt")
        shutil.copy(new_poscar_path, phon_folder_path)
        # copy POTCAR from conv
        potcar_path = Path(opt_folder_path / "POTCAR")
        shutil.copy(potcar_path, phon_folder_path)
    else:
        print("Choose own POSCAR - risky if not optimised")
        poscar_path = get_file_path("POSCAR for optimisation calc")
        if validate_file(poscar_path, silent):
            shutil.copy(poscar_path, opt_folder_path / "POSCAR")
            new_poscar_path = Path(opt_folder_path / "POSCAR")
            if not vp.create_potcar(new_poscar_path):
                print("CANNOT CREATE COMPLETE POTCAR. ABORTING")
                return
        else:
            print("POSCAR does not exist. Optimisation cannot continue.")
            return

    # needs INCAR and KPOINTS
    # then needs to run phonopy command to make the displaced cells
    # then needs to actually run phonopy calc on single points
    # then extract data
