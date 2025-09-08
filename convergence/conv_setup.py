import os
import shutil

from pathlib import Path
from io_menu.file_validation import validate_file
from tools.VASP_parse import check_POSCAR


def conv_setup(POSCAR_path):
    # template directory for scripts to copy
    template_dir = Path("./templates").absolute()

    parent_folder = Path(POSCAR_path).parent
    # make convergence folder
    conv_folder_path = Path(parent_folder / "Convergence_Test")
    os.makedirs(conv_folder_path, exist_ok=True)

    # copy files to simulation folder
    # copy POSCAR
    new_poscar_path = Path(conv_folder_path / "POSCAR")
    shutil.copy(POSCAR_path, conv_folder_path)
    # copy initial INCAR
    incar_path = Path(template_dir / "INCAR")
    shutil.copy(incar_path, conv_folder_path)
    # copy job file
    conv_job_path = Path(template_dir / "convergence_python_CSF4.sub")
    shutil.copy(conv_job_path, conv_folder_path)
    # copy python script
    shutil.copy("./convergence/run_conv.py", conv_folder_path)

    # check if folder contains POSCAR, POTCAR and KPOINTS
    if check_POSCAR(new_poscar_path):
        validate_file(new_poscar_path.with_name("POTCAR"))
        validate_file(new_poscar_path.with_name("KPOINTS"))
    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")
