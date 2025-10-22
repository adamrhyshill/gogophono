import os
import shutil

from pathlib import Path
from phonopy_workflow.io_menu.file_validation import get_file_path, validate_file
from phonopy_workflow.tools.vasp_parse import check_poscar, create_potcar
from importlib_resources import files

import phonopy_workflow.tools.vasp_parse as vp

silent = True

def opt_setup(conv_folder_path, conv_data, override, exists):
    # template directory for scripts to copy
    template_dir = files("phonopy_workflow") / "templates" / "vasp_inputs"
    job_template_dir = files("phonopy_workflow") / "templates" / "job_scripts"
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"

    parent_folder = Path(conv_folder_path).parent
    # make opt folder
    opt_folder_path = Path(parent_folder / "1_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # copy files to simulation folder if convergence exists
    if exists:
        # copy POSCAR from conv
        new_poscar_path = Path(conv_folder_path / "POSCAR")
        shutil.copy(new_poscar_path, opt_folder_path)
         # copy POTCAR from conv
        potcar_path = Path(conv_folder_path / "POTCAR")
        shutil.copy(potcar_path, opt_folder_path)
        if not override:
            # copy conv INCAR
            incar_path = Path(conv_folder_path / "INCAR_CONV")
            shutil.copy(incar_path, opt_folder_path / "INCAR")
            # copy conv KPOINTS
            kpoints_path = Path(conv_folder_path / "KPOINTS_CONV")
            shutil.copy(kpoints_path, opt_folder_path / "KPOINTS")
    
    if override:
        opt_data_path = Path(opt_folder_path / "INCAR")
        # overwrite with new cutoff value
        vp.write_incar(opt_data_path,conv_data[3],"INCAR")
        # make new KPOINTS file
        vp.write_k_points(opt_data_path,conv_data[:3],"KPOINTS")
        
        # new POSCAR file needs to be defined because the program doesn't know where it is
        if not exists:
            print("User inputs chosen, a POSCAR is needed for atom positions.")
            poscar_path = get_file_path("POSCAR for optimisation calc")
            if validate_file(poscar_path, silent):
                shutil.copy(poscar_path, opt_folder_path / "POSCAR")
                new_poscar_path = Path(opt_folder_path / "POSCAR")
                vp.create_potcar(new_poscar_path)
            else:
                print("POSCAR does not exist. Optimisation cannot continue.")
                return


    # copy opt job file (OR MAKE ONE - LESS TEMPLATES)
    opt_job_path = Path(job_template_dir / "opt_python_CSF4.sub")
    shutil.copy(opt_job_path, opt_folder_path)

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)
    
    # check if folder contains POSCAR, POTCAR
    if check_poscar(new_poscar_path):
        print("FOLDER SET UP FOR OPTIMISATION")
        ## submit job here - issues with paths need to be resolved first
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
