from pathlib import Path
from gogophono.tools import common_file_conversion
from gogophono.tools.file_search import find_files
from gogophono.convergence import conv_process
from gogophono.optimisation import opt_process
from gogophono.io_menu.file_validation import validate_conv_dir, validate_opt_dir
import os
from tqdm import tqdm
import shutil

# find_files is re-exported here so existing ``workflow.find_files`` references
# keep working; it lives in tools.file_search to avoid a circular import with
# common_file_conversion.
__all__ = ["find_files"]


def cif_convert_batch(CIF_dir):
    # search for cifs
    print("scanning all CIFs")
    file_list = find_files(CIF_dir, "cif")
    if not file_list:
        return

    success, failed = 0, 0
    for src in tqdm(file_list):
        # skip copies made on a previous run: those already live inside a
        # folder named after the cif, so re-scanning would nest them further
        if src.parent.name == src.stem:
            continue
        print(f"Running path {src}")
        try:
            # structure folder sits next to the source cif so cifs with the
            # same name in different subfolders don't collide
            dir_path = src.parent / src.stem
            # path to copy cif into its own folder
            dest_name = dir_path / src.name
            # make folder
            os.makedirs(dir_path, exist_ok=True)
            # copy the cif that was actually found (not a reconstructed path)
            shutil.copy(src, dest_name)
            common_file_conversion.conversion(
                batch=True, file_path=dest_name, fmt_in="cif", fmt_out="vasp"
            )
            # remove the copied cif now the POSCAR has been generated, so a
            # rerun doesn't find a stray cif in the subfolder and process it a
            # second time (the original in the parent directory is untouched).
            # If the conversion above raised, this is skipped and the copy is
            # left for the rerun guard to skip instead.
            dest_name.unlink(missing_ok=True)
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {src}: {exc}")
    print(f"CIF conversion complete: {success} succeeded, {failed} failed.")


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
    if not file_list:
        return
    print("Setting up convergence folders")
    success, failed = 0, 0
    for poscar_path in tqdm(file_list):
        print(f"Running path {poscar_path}")
        try:
            conv_process.conv_setup(
                poscar_path,
                struct_mode,
                silent,
                user_cores,
                user_time,
                user_nodes,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {poscar_path}: {exc}")
    print(f"Convergence setup complete: {success} succeeded, {failed} failed.")


def batch_convergence_param_calc(
    parent_dir, safe_mode, threshold_cut, threshold_k, struct_mode
):
    print("Convergence calculation batch")
    conv_file_list = find_files(parent_dir, "converge")
    if not conv_file_list:
        return
    print("Processing converged simulations")
    success, failed = 0, 0
    for conv_file_path in tqdm(conv_file_list):
        print(f"Running path {conv_file_path}")
        try:
            poscar_file_path = conv_file_path.with_name("POSCAR")
            conv_process.process_conv(
                poscar_file_path,
                conv_file_path,
                threshold_k,
                threshold_cut,
                safe_mode,
                struct_mode,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {conv_file_path}: {exc}")
    print(f"Convergence processing complete: {success} succeeded, {failed} failed.")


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
    if not conv_file_list:
        return
    print("Setting up optimisation simulations")
    success, failed, skipped = 0, 0, 0
    for conv_file_path in tqdm(conv_file_list):
        conv_file_path = Path(conv_file_path)
        print(f"Running path {conv_file_path}")
        # parent folder
        conv_parent = conv_file_path.parent

        if not validate_conv_dir(conv_parent):
            skipped += 1
            print(f"NO CONVERGENCE DATA FOR {conv_file_path}! SKIPPING FILE")
            continue

        try:
            # use per-file converged values unless the user overrode them,
            # without mutating the shared conv_values passed in
            file_conv_values = conv_values
            if not override:
                file_conv_values = conv_process.get_conv_val(conv_parent)
            opt_process.opt_setup(
                conv_parent,
                file_conv_values,
                override,
                True,
                struct_mode,
                silent,
                user_cores,
                user_time,
                user_nodes,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {conv_file_path}: {exc}")
    print(
        f"Optimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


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
    if not opt_file_list:
        return
    opt_parents = list({Path(f).parent.parent for f in opt_file_list})

    success, failed, skipped = 0, 0, 0
    for opt_parent in tqdm(opt_parents):
        print(f"Running path {opt_parent}")
        opt_path = opt_parent / "1_structure_optimisation"
        if not validate_opt_dir(opt_path, silent):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {opt_path}! SKIPPING FILE")
            continue
        try:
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
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {opt_path}: {exc}")
    print(
        f"Reoptimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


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
    if not gas_file_list:
        return
    print("Setting up gas optimisation simulations")
    success, failed, skipped = 0, 0, 0
    for gas_file_path in tqdm(gas_file_list):
        gas_file_path = Path(gas_file_path)
        print(f"Running path {gas_file_path}")
        # "grandparent" folder for structure
        struct_parent = gas_file_path.parent.parent
        conv_parent = struct_parent / "0_convergence_test"

        # use per-file converged values unless overridden, without mutating
        # the shared conv_values passed in
        file_conv_values = conv_values
        if validate_conv_dir(conv_parent):
            if not override:
                file_conv_values = conv_process.get_conv_val(conv_parent)
        else:
            if not override:
                skipped += 1
                print(
                    f"NO CONVERGENCE DATA AVAILABLE FOR {gas_file_path}! SKIPPING FILE"
                )
                continue

        try:
            opt_process.opt_gas_setup(
                gas_file_path,
                conv_parent,
                file_conv_values,
                struct_mode,
                silent,
                user_cores,
                user_time,
                user_nodes,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {gas_file_path}: {exc}")
    print(
        f"Gas optimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
