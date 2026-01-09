import pathlib
from pathlib import Path
from phonopy_workflow.tools import common_file_conversion
import os
import shutil


def find_files(dir_read, string_search):
    if string_search == "cif":
        CIF_list = list(pathlib.Path(dir_read).glob("*.cif"))
        if len(CIF_list) > 0:
            return CIF_list
        else:
            print("NO CIFs FOUND")
            # search subfolders instead?
    elif string_search == "POSCAR":
        print("SEARCHING FOR POSCARS")
        # search subfolders for POSCARs


def cif_convert_batch(CIF_dir):
    # search for cifs
    print("scanning all CIFs")
    file_list = find_files(CIF_dir, "cif")

    for i in range(len(file_list)):
        file_name = Path(file_list[i].name)
        dir_name = Path(file_list[i].stem)
        dest_name = Path(dir_name / file_name)
        # make folder
        os.mkdir(dir_name)
        # copy cif into folder
        shutil.copy(file_name, dest_name)
        common_file_conversion.conversion(batch=False, file_path=dest_name)

    # make subfolders
    # make POSCARs


def POSCAR_convert_batch(POSCAR_dir):
    print("Setting up POSCAR dirs")
    # either - read POSCARs with names
    # make subfolder
    # OR
    # read POSCARs from subfolders
    # make POTCARs etc


def convergence_batch(conv_parent_folder):
    print("Submitting convergence calcs")
    # override convergence criteria?
    # make POTCARS etc.
    # submit calcs with job script


def process_converge_batch(conv_parent_folder):
    print("Convergence calculation batch")
    # run through folders of completed jobs
    # run convergence calculation
    # allow user to specify safe mode or override?


def optimise_batch():
    print("Running batch optimisation calculation")
    # copy converged values to new folders etc.
    # submit optimisation calcs
