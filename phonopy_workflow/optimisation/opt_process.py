import os
import shutil

from pathlib import Path
from phonopy_workflow.io_menu.file_validation import validate_file
from phonopy_workflow.tools.vasp_parse import check_poscar, create_potcar
from phonopy_workflow.main import silent

from importlib_resources import files


def opt_setup(conv_folder_path):
    # template directory for scripts to copy
    template_dir = files("phonopy_workflow") / "templates" 
    job_template_dir = files("phonopy_workflow") / "templates" / "job_scripts"
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"

    parent_folder = Path(conv_folder_path).parent
    # make opt folder
    opt_folder_path = Path(parent_folder / "1_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # copy files to simulation folder
    # copy opt POSCAR from conv
    new_poscar_path = Path(conv_folder_path / "POSCAR")
    shutil.copy(new_poscar_path, opt_folder_path)

    # copy opt INCAR from conv
    incar_path = Path(conv_folder_path / "INCAR")
    shutil.copy(incar_path, opt_folder_path)

    # copy opt KPOINTS from conv
    kpoints_path = Path(conv_folder_path / "KPOINTS")
    shutil.copy(kpoints_path, opt_folder_path)

    # copy opt job file (OR MAKE ONE - LESS TEMPLATES)
    opt_job_path = Path(job_template_dir / "opt_python_CSF4.sub")
    shutil.copy(opt_job_path, opt_folder_path)

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)
    
    # check if folder contains POSCAR, POTCAR
    if check_poscar(new_poscar_path):
        if not validate_file(new_poscar_path.with_name("POTCAR"), silent):
            create_potcar(new_poscar_path)
            print("CREATED POTCAR IN CONVERGENCE DIRECTORY")
        ## submit job here - issues with paths need to be resolved first
    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")
