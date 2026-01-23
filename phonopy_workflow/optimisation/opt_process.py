import os
import shutil
import re

from pathlib import Path
from phonopy_workflow.io_menu.file_validation import (
    get_file_path,
    validate_file,
    max_label,
    increment_label,
)
from importlib_resources import files

import phonopy_workflow.tools.vasp_parse as vp
import phonopy_workflow.io_menu.hpc_scripts as hpc


def find_opt_dirs(parent_folder):
    # search folder for all folders with optimisation in the name
    opt_dirs_list = [
        opt_dir
        for opt_dir in parent_folder.iterdir()
        if opt_dir.is_dir() and "optimisation" in opt_dir.name.lower()
    ]
    return opt_dirs_list


def extract_label(dir_path):
    # Match: digits + optional letters, followed by "_optimisation"
    folder_name = Path(dir_path).name
    # print(folder_name)
    match = re.match(r"^(\d+[A-Za-z]?)_", folder_name)
    # print(match)
    return match.group(1) if match else None


def opt_setup(
    conv_folder_path,
    conv_data,
    override,
    exists,
    struct_mode,
    silent,
    user_cores=12,
    user_time="1-0",
    user_nodes=1,
):
    # template directory for scripts to copy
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

    ## write new INCAR
    opt_data_path = Path(opt_folder_path / "INCAR")
    # overwrite with new cutoff value
    vp.write_incar(opt_data_path, conv_data[3], "INCAR", "opt", struct_mode, user_cores)

    # make new KPOINTS file from converged data
    vp.write_k_points(opt_data_path, conv_data[:3], "KPOINTS")

    if override:
        # new POSCAR file needs to be defined because the program doesn't know where it is
        if not exists:
            print("User inputs chosen, a POSCAR is needed for atom positions.")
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

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        if not silent:
            print("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py", "VASP_opt", user_cores, user_time, user_nodes
        )
        # write jobscript
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        # submit job
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)


def reopt_setup(
    opt_folder_path,
    incar_tag_change,
    incar_value_change,
    struct_mode,
    silent,
    user_cores=12,
    user_time="1-0",
    user_nodes=1,
):
    # template directory for scripts to copy
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"

    # find parent folder
    parent_folder = Path(opt_folder_path).parent
    opt_dirs_list = find_opt_dirs(parent_folder)

    if not silent:
        print(opt_dirs_list)

    # find labels from folder names
    labels = [extract_label(opt_dir) for opt_dir in opt_dirs_list]

    if not silent:
        print(labels)
    # parse label to find max one
    max_label_folder = max_label(labels)

    # increment label
    new_label = increment_label(max_label_folder)

    # make opt folder
    opt_folder_path = Path(parent_folder / f"{new_label}_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # prev folder
    prev_folder_path = Path(
        parent_folder / f"{max_label_folder}_structure_optimisation"
    )

    # copy INCAR from previous opt stage
    incar_path = prev_folder_path / "INCAR"
    shutil.copy(incar_path, opt_folder_path)
    new_incar_path = opt_folder_path / "INCAR"

    if incar_tag_change is not None and incar_value_change is not None:
        # function to edit value in INCAR
        vp.incar_change(new_incar_path, incar_tag_change, incar_value_change)

    # copy KPOINTS from previous opt stage
    kpoints_path = prev_folder_path / "KPOINTS"
    shutil.copy(kpoints_path, opt_folder_path)
    # copy POTCAR from previous opt stage
    potcar_path = prev_folder_path / "POTCAR"
    shutil.copy(potcar_path, opt_folder_path)
    # copy POSCAR.Opt from previous opt stage - rename to POSCAR to run calc
    poscar_path = prev_folder_path / "POSCAR.Opt"
    new_poscar_path = opt_folder_path / "POSCAR"
    shutil.copy(poscar_path, new_poscar_path)

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        if not silent:
            print("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py", "VASP_opt", user_cores, user_time, user_nodes
        )
        # write jobscript
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        # submit job
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)


def opt_gas_setup(
    gas_file_path,
    conv_parent,
    conv_values,
    struct_mode,
    silent,
    user_cores=12,
    user_time="1-0",
    user_nodes=1,
):
    mol = gas_file_path.stem
    # template directory for scripts to copy
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"
    # find parent folder
    parent_folder = Path(conv_parent).parent

    # make opt folder
    opt_folder_path = Path(parent_folder / "Gas_mols" / f"1_{mol}_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)
    # copy files to simulation folder if convergence exists
    # don't want to copy POSCAR from conv - just use gas but rename
    new_poscar_path = Path(opt_folder_path / "POSCAR")
    shutil.copy(gas_file_path, new_poscar_path)
    # create potcar for gas mol
    vp.create_potcar(new_poscar_path)

    ## write new INCAR
    opt_data_path = Path(opt_folder_path / "INCAR")
    # overwrite with new cutoff value
    vp.write_incar(
        opt_data_path, conv_values[3], "INCAR", "opt", struct_mode, user_cores
    )
    # fix cell size for gas
    vp.incar_change(opt_data_path, ["ISIF"], [1])
    # make new KPOINTS file from converged data
    vp.write_k_points(opt_data_path, conv_values[:3], "KPOINTS")

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        if not silent:
            print("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py", "VASP_opt", user_cores, user_time, user_nodes
        )
        # write jobscript
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        # submit job
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)
