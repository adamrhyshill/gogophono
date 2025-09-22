import os
import shutil

from pathlib import Path
from io_menu.file_validation import validate_file
from tools.vasp_parse import check_poscar, create_potcar, read_poscar_coords

import numpy as np
import pandas as pd


def conv_setup(poscar_path):
    # template directory for scripts to copy
    template_dir = Path("./templates").absolute()

    parent_folder = Path(poscar_path).parent
    # make convergence folder
    conv_folder_path = Path(parent_folder / "0_convergence_test")
    os.makedirs(conv_folder_path, exist_ok=True)

    # copy files to simulation folder
    # copy POSCAR
    new_poscar_path = Path(conv_folder_path / "POSCAR")
    shutil.copy(poscar_path, conv_folder_path)
    # copy initial INCAR
    incar_path = Path(template_dir / "INCAR")
    shutil.copy(incar_path, conv_folder_path)
    # copy job file
    conv_job_path = Path(template_dir / "convergence_python_CSF4.sub")
    shutil.copy(conv_job_path, conv_folder_path)
    # copy python script
    ### OTHER OPTION IS JUST PASS PATHS TO RUN PY FILE
    shutil.copy("./convergence/run_conv.py", conv_folder_path)

    # check if folder contains POSCAR, POTCAR
    if check_poscar(new_poscar_path):
        if not validate_file(new_poscar_path.with_name("POTCAR")):
            create_potcar(new_poscar_path)
            print("CREATED POTCAR IN CONVERGENCE DIRECTORY")
        ## submit job here - issues with paths need to be resolved first
    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")


def find_convergence_path():
    print("Function to find existing convergence folder")
    return "path"


def process_conv(poscar_path, conv_csv_path):
    ## Count number of atoms in POSCAR
    num_atoms = len(read_poscar_coords(poscar_path))

    # conv_path = find_convergence_path()
    conv_path = Path(conv_csv_path)
    conv_df = pd.read_csv(conv_path)
    
    min_cut = max_cut = conv_df["Cutoff [eV]"].min()
    conv_df_kpoints = conv_df.loc[conv_df["Cutoff [eV]"] == min_cut]
    conv_df_kpoint_const = conv_df_kpoints["p_ext [kbar]"].iloc[-1]
    conv_df_kpoint_vol = conv_df_kpoints["p_ext [kbar]"]
    conv_df_kpoints = conv_df_kpoint_vol - conv_df_kpoint_const
    conv_df_kpoints.rename(columns={"p_ext [kbar]": "relative_p_ext [kbar]"})
    ## some code for deciding threshold
    ## then select k points and make KPOINTS file

    max_cut = conv_df["Cutoff [eV]"].max()
    min_kx = conv_df["nk_1"].min()
    min_ky = conv_df["nk_2"].min()
    min_kz = conv_df["nk_3"].min()

    conv_df_cutoff = conv_df[
        (conv_df["nk_1"] == min_kx)
        & (conv_df["nk_2"] == min_ky)
        & (conv_df["nk_3"] == min_kz)
    ]

    conv_df_cutoff_const = conv_df.loc[conv_df["Cutoff [eV]"] == max_cut]
    cutoff_value = conv_df_cutoff_const["E_0 [eV]"].values
    conv_df_subtracted = (
        (conv_df_cutoff["E_0 [eV]"] - cutoff_value) * 1000
    ) / num_atoms

    conv_df_subtracted.rename(columns={"E_0 [eV]": "relative E_0 [eV / atom]"})

    ## code to find below threshold
    ## make INCAR

    combine_df = pd.merge(conv_df, conv_df_kpoints, left_index=True, right_index=True)
    full_df = pd.merge(combine_df, conv_df_subtracted, left_index=True, right_index=True)
    full_df_path = Path(conv_csv_path).with_name("full_conv.csv")
    full_df.to_csv(full_df_path)
    print(full_df)
