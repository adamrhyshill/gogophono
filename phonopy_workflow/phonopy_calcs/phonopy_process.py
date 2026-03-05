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
    phon_kpoints = []
    # template directory for scripts to copy
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"
    parent_folder = Path(opt_folder_path).parent

    # make opt folder
    phon_folder_path = Path(parent_folder / "2_phonopy_calcs")
    os.makedirs(phon_folder_path, exist_ok=True)

    # copy files to simulation folder if optimisation exists
    if exists:
        # copy POSCAR from opt
        opt_poscar_path = Path(opt_folder_path / "POSCAR.Opt")
        phon_poscar_path = Path(phon_folder_path / "POSCAR")
        shutil.copy(opt_poscar_path, phon_poscar_path)
        # copy POTCAR from opt
        potcar_path = Path(opt_folder_path / "POTCAR")
        shutil.copy(potcar_path, phon_folder_path)
        # copy INCAR from opt
        incar_path = Path(opt_folder_path / "INCAR")
        phon_incar_path = Path(phon_folder_path / "INCAR")
        shutil.copy(incar_path, phon_incar_path)
        # change to single point
        vp.incar_change(phon_incar_path, ["NSW"], [1])
        # copy KPOINTS from opt - divide by supercell multipliers
        kpoints_path = Path(opt_folder_path / "KPOINTS")
        phon_kpoints_path = Path(phon_folder_path / "KPOINTS")
        # original kpoints
        original_kpoints = vp.parse_k_points(kpoints_path)
        # divide by supercell multipliers (rounded to int)
        for i in range(3):
            k_val = int(original_kpoints[i] / disp_values[i])
            # round to 1 if needed
            if k_val == 0:
                k_val = 1
            # append to list
            phon_kpoints.append(k_val)
        # write new kpoints file
        vp.write_k_points(phon_kpoints_path, phon_kpoints, "KPOINTS")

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

    #### CHANGE NCORE!
    ## NSW change will be needed for both methods - add outside if statement
    # needs INCAR and KPOINTS for run without opt
    # then needs to run phonopy command to make the displaced cells
    # then needs to actually run phonopy calc on single points
    # run within same job script?
    # then extract data
