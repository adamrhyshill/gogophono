import pathlib
from pathlib import Path
from phonopy_workflow.tools import common_file_conversion
from phonopy_workflow.convergence import conv_process
from phonopy_workflow.optimisation import opt_process
from phonopy_workflow.io_menu.file_validation import validate_conv_dir, validate_opt_dir
import os
from tqdm import tqdm
import shutil


def find_files(dir_read, string_search):
    dir_path = pathlib.Path(dir_read)
    if string_search == "cif":
        CIF_list = list(dir_path.rglob("*.cif"))
        if len(CIF_list) > 0:
            return CIF_list
        else:
            print("NO CIFS FOUND")
            # search subfolders instead?
    elif string_search == "poscar":
        print("SEARCHING FOR POSCARS")
        POSCAR_list = list(dir_path.rglob("*POSCAR*")) + list(
            dir_path.rglob("*poscar*")
        )
        if len(POSCAR_list) > 0:
            return POSCAR_list
        else:
            print("NO POSCARS FOUND")
    elif string_search == "converge":
        print("SEARCHING FOR CONVERGENCE TESTS")
        conv_list = list(dir_path.rglob("convergence_test.csv"))
        if len(conv_list) > 0:
            return conv_list
        else:
            print("NO CONVERGENCE TESTS FOUND")
    elif string_search == "converge_full":
        print("SEARCHING FOR CONVERGENCE TESTS")
        full_conv_list = list(dir_path.rglob("full_conv.csv"))
        if len(full_conv_list) > 0:
            return full_conv_list
        else:
            print("NO COMPLETED CONVERGENCE TESTS FOUND")
    elif string_search == "opt":
        full_opt_list = list(dir_path.rglob("POSCAR.Opt"))
        if len(full_opt_list) > 0:
            return full_opt_list
        else:
            print("NO COMPLETE OPTIMISATIONS FOUND")
    elif string_search == "gas":
        full_gas_list = list(dir_path.rglob("*.poscar"))
        if len(full_gas_list) > 0:
            return full_gas_list
        else:
            print("NO GAS POSCARS FOUND")


def cif_convert_batch(CIF_dir):
    # search for cifs
    print("scanning all CIFs")
    file_list = find_files(CIF_dir, "cif")

    for i in tqdm(range(len(file_list))):
        print(f"Running path {file_list[i]}")
        # find file name
        file_name = Path(file_list[i].name)
        # path relative to gogophono
        file_path = Path(CIF_dir / file_name)
        # same for dir name and path
        dir_name = Path(file_list[i].stem)
        dir_path = Path(CIF_dir / dir_name)
        # path to copy cif
        dest_name = Path(dir_path / file_name)
        # make folder
        os.makedirs(dir_path, exist_ok=True)
        # copy cif into folder
        shutil.copy(file_path, dest_name)
        common_file_conversion.conversion(
            batch=True, file_path=dest_name, fmt_in="cif", fmt_out="vasp"
        )
        # add tracker for failed or successful calc


def POSCAR_convert_batch(
    POSCAR_dir,
    struct_mode,
    silent,
    user_cores,
    user_time,
    user_nodes,
):
    # search for POSCARS
    print("Scanning for POSCARs")
    file_list = find_files(POSCAR_dir, "poscar")
    print("Setting up convergence folders")
    for i in tqdm(range(len(file_list))):
        print(f"Running path {file_list[i]}")
        conv_process.conv_setup(
            file_list[i],
            struct_mode,
            silent,
            user_cores,
            user_time,
            user_nodes,
        )
    # add tracker for failed or successful calc


def batch_convergence_param_calc(
    parent_dir, safe_mode, threshold_cut, threshold_k, struct_mode
):
    print("Convergence calculation batch")
    conv_file_list = find_files(parent_dir, "converge")
    print("Processing converged simulations")
    for i in tqdm(range(len(conv_file_list))):
        print(f"Running path {conv_file_list[i]}")
        conv_file_path = conv_file_list[i]
        poscar_file_path = conv_file_list[i].with_name("POSCAR")
        conv_process.process_conv(
            poscar_file_path,
            conv_file_path,
            threshold_k,
            threshold_cut,
            safe_mode,
            struct_mode,
        )

    # run through folders of completed jobs
    # run convergence calculation
    # allow user to specify safe mode or override?


def batch_optimise_calc(
    parent_dir,
    override,
    conv_values,
    struct_mode,
    silent,
    user_cores,
    user_time,
    user_nodes,
):
    print("Running batch optimisation calculation")
    conv_file_list = find_files(parent_dir, "converge_full")
    print("Setting up optimisation simulations")
    for i in tqdm(range(len(conv_file_list))):
        print(f"Running path {conv_file_list[i]}")
        # converged csv file
        conv_file_path = Path(conv_file_list[i])
        # parent folder
        conv_parent = conv_file_path.parent

        if validate_conv_dir(conv_parent):
            if not override:
                # find convergence values from prior calc
                conv_values = conv_process.get_conv_val(conv_parent)
            exists = True
        else:
            exists = False
            print(f"NO CONVERGENCE DATA FOR {conv_file_path}! SKIPPING FILE")
            continue
        ### something to check if folder is missing

        opt_process.opt_setup(
            conv_parent,
            conv_values,
            override,
            exists,
            struct_mode,
            silent,
            user_cores,
            user_time,
            user_nodes,
        )
    # copy converged values to new folders etc.
    # submit optimisation calcs


def batch_reopt_calc(
    parent_dir,
    incar_tag_change,
    incar_value_change,
    struct_mode,
    silent,
    user_cores,
    user_time,
    user_nodes,
):
    print("Running batch reoptimisation calculation")
    print("Finding all completed optimisation simulations")
    opt_file_list = find_files(parent_dir, "opt")
    opt_parents = list({Path(f).parent.parent for f in opt_file_list})

    for i in tqdm(range(len(opt_parents))):
        print(f"Running path {opt_parents[i]}")
        opt_path = Path(opt_parents[i] / "1_structure_optimisation")
        if validate_opt_dir(opt_path, silent):
            # print("Optimised calculation folder selected.")
            opt_process.reopt_setup(
                opt_path,
                incar_tag_change,
                incar_value_change,
                struct_mode,
                silent,
                user_cores,
                user_time,
                user_nodes,
            )
        else:
            print(f"NO OPTIMISATION DATA FOR {opt_path}! SKIPPING FILE")
            continue


def batch_gas_optimise_calc(
    parent_dir,
    override,
    conv_values,
    struct_mode,
    silent,
    user_cores,
    user_time,
    user_nodes,
):
    print("Running batch gas optimisation calculation")
    gas_file_list = find_files(parent_dir, "gas")
    print("Setting up gas optimisation simulations")
    for i in tqdm(range(len(gas_file_list))):
        print(f"Running path {gas_file_list[i]}")
        # gas poscars
        gas_file_path = Path(gas_file_list[i])
        # "grandparent" folder for structure
        struct_parent = gas_file_path.parent.parent
        conv_parent = struct_parent / "0_convergence_test"

        if validate_conv_dir(conv_parent):
            if not override:
                # find convergence values from prior calc
                conv_values = conv_process.get_conv_val(conv_parent)
        else:
            if not override:
                print(
                    f"NO CONVERGENCE DATA AVAILABLE FOR {gas_file_path}! SKIPPING FILE"
                )
                continue

        opt_process.opt_gas_setup(
            gas_file_path,
            conv_parent,
            conv_values,
            struct_mode,
            silent,
            user_cores,
            user_time,
            user_nodes,
        )
