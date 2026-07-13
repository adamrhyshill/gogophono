import os
import shutil

from pathlib import Path
from gogophono.io_menu.file_validation import validate_file
import gogophono.tools.vasp_parse as vp
import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.config import get_template_dir
from gogophono.io_menu.output import say
from gogophono.io_menu.mode import get_struct_mode
from gogophono.tools.mode_detect import resolve_auto_mode
import pandas as pd
import subprocess as sp
from importlib_resources import files


def conv_setup(poscar_path, resources=hpc.JobResources(12, "1-0", 1)):
    # operation mode ('mol'/'mat') comes from the central control point. When the
    # mode setting is "auto", refresh it from this structure first so the correct
    # mol/mat convergence template is copied (this path selects the template
    # directly rather than via write_incar).
    _mode, note, changed = resolve_auto_mode(poscar_path)
    if note:
        (print if changed else say)(note)
    struct_mode = get_struct_mode()
    # template directory for scripts to copy
    template_dir = get_template_dir()
    job_template_dir = files("gogophono") / "templates" / "job_scripts"
    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    parent_folder = Path(poscar_path).parent
    # make convergence folder
    conv_folder_path = Path(parent_folder / "0_convergence_test")
    os.makedirs(conv_folder_path, exist_ok=True)

    # copy files to simulation folder
    # copy POSCAR
    new_poscar_path = Path(conv_folder_path / "POSCAR")
    shutil.copy(poscar_path, conv_folder_path)
    # copy initial INCAR
    if struct_mode == "mol":
        incar_path = Path(template_dir / "INCAR_conv_mol")
    elif struct_mode == "mat":
        incar_path = Path(template_dir / "INCAR_conv_mat")
    else:
        print(f"Unknown struct_mode '{struct_mode}'. Expected 'mol' or 'mat'.")
        return
    shutil.copy(incar_path, conv_folder_path / "INCAR")
    # copy python script
    conv_python_path = Path(python_template_dir / "run_conv.py")
    shutil.copy(conv_python_path, conv_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        # ensure a POTCAR exists (create one only if not already present)
        potcar_ready = True
        if not validate_file(new_poscar_path.with_name("POTCAR")):
            potcar_ready = vp.create_potcar(new_poscar_path)

        if potcar_ready:
            # size cores/nodes from the structure (no-op unless auto-sizing was
            # requested)
            resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)
            # match NCORE in the copied template INCAR to the resolved cores so
            # it divides the total MPI ranks (cores * nodes), and drop any NPAR
            # (VASP honours only one of the two); otherwise VASP aborts with
            # "M_divide: can not subdivide N nodes by M".
            vp.incar_change(
                conv_folder_path / "INCAR",
                ["NCORE", "NPAR"],
                [hpc.compute_ncore(resources.cores, resources.nodes), None],
            )
            # define jobscript path
            sub_job_path = Path(conv_folder_path / "convergence_python_VASP.sub")
            # create jobscript contents
            script_contents = hpc.write_job_script(
                "run_conv.py",
                "VASP_conv",
                resources.cores,
                resources.time,
                resources.nodes,
            )
            # write jobscript
            with open(sub_job_path, "w") as jobscript:
                jobscript.write(script_contents)
            # submit job
            hpc.submit_job(sub_job_path)
        else:
            print("CANNOT CREATE POTCAR. Job not submitted.")

    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(conv_folder_path)


def find_conv_values(conv_df, threshold_cut, threshold_k, safe_mode):
    # process df to find lowest encut and kpoints with acceptable conv
    # Filter rows where column 'relative_p_ext [kbar]' or 'relative E_0 [meV / atom]' has negative values
    negative_values = conv_df[
        (conv_df["relative_p_ext [kbar]"] < 0)
        | (conv_df["relative E_0 [meV / atom]"] < 0)
    ]

    # count negative values
    count_neg = negative_values.shape[0]
    if count_neg > 0:
        print(
            "Warning!", count_neg, "negative values found compared to reference values."
        )
        print("Check convergence result carefully.")
        say(negative_values)

    # make columns absolute to check if within threshold value
    cols = ["relative_p_ext [kbar]", "relative E_0 [meV / atom]"]
    conv_df[cols] = conv_df[cols].abs()

    conv_df = conv_df.reset_index(drop=True)

    # defaults so the function still returns cleanly if nothing converges
    chosen_cutoff = None
    chosen_k_points = None

    if safe_mode:
        # Check if all values after each index are below the threshold
        # Check both encut and p_ext
        for i in range(len(conv_df)):
            if (
                conv_df.loc[i, "relative_p_ext [kbar]"] < threshold_k
                and (conv_df.loc[i + 1 :, "relative_p_ext [kbar]"] < threshold_k).all()
                and conv_df.loc[i, "relative E_0 [meV / atom]"] < threshold_cut
                and (
                    conv_df.loc[i + 1 :, "relative E_0 [meV / atom]"] < threshold_cut
                ).all()
            ):

                first_valid_row = conv_df.loc[[i]]
                say(first_valid_row)
                chosen_k_points = (
                    first_valid_row[["nk_1", "nk_2", "nk_3"]].iloc[0].tolist()
                )
                chosen_cutoff = float(first_valid_row.iloc[0]["Cutoff [eV]"])
                break
        else:
            print(
                "No value meets the condition. Check convergence achieved for reference, or run without safe_mode (risky)."
            )
    else:
        # Find the first row where column 'relative_p_ext [kbar]' is less than the threshold
        for i in range(len(conv_df)):
            if (
                conv_df.loc[i, "relative_p_ext [kbar]"] < threshold_k
                and conv_df.loc[i, "relative E_0 [meV / atom]"] < threshold_cut
            ):
                first_valid_row = conv_df.loc[[i]]
                say(first_valid_row)
                chosen_k_points = (
                    first_valid_row[["nk_1", "nk_2", "nk_3"]].iloc[0].tolist()
                )
                chosen_cutoff = float(first_valid_row.iloc[0]["Cutoff [eV]"])

    # print(chosen_cutoff)
    # print(chosen_k_points)
    return (chosen_cutoff, chosen_k_points)


def process_conv(
    poscar_path, conv_csv_path, threshold_k, threshold_cut, safe_mode
):
    # read POSCAR coordinates
    poscar_coords = vp.read_poscar_coords(poscar_path)
    # only proceed if no overlaps
    if vp.check_all_overlaps(poscar_coords):
        ## Count number of atoms in POSCAR
        num_atoms = len(poscar_coords)

        # Path to convergence output csv
        conv_path = Path(conv_csv_path)
        conv_df = pd.read_csv(conv_path)

        # find max cutoff for cutoff convergence and max k_points
        max_cut = conv_df["Cutoff [eV]"].max()
        max_kx = conv_df["nk_1"].max()
        max_ky = conv_df["nk_2"].max()
        max_kz = conv_df["nk_3"].max()
        # find min encut and kpoints
        min_cut = conv_df["Cutoff [eV]"].min()
        min_kx = conv_df["nk_1"].min()
        min_ky = conv_df["nk_2"].min()
        min_kz = conv_df["nk_3"].min()

        # find reference values for encut (max planewave cutoff)
        ev_ref_encut, pressure_ref_encut = conv_df.loc[
            conv_df["Cutoff [eV]"] == max_cut, ["E_0 [eV]", "p_ext [kbar]"]
        ].iloc[0]
        # print(ev_ref_encut, pressure_ref_encut)

        # find reference values for kpoints (max kpoints)
        mask = (
            (conv_df["nk_1"] == max_kx)
            & (conv_df["nk_2"] == max_ky)
            & (conv_df["nk_3"] == max_kz)
        )
        # save row with max k in all columns
        max_k_row = conv_df.loc[mask].iloc[0].copy()
        # save variables for reference
        ev_ref_k_points = max_k_row["E_0 [eV]"]
        pressure_ref_k_points = max_k_row["p_ext [kbar]"]

        # print(ev_ref_k_points, pressure_ref_k_points)

        # filter df to have only rows with minimum kpoints
        # use to find encut
        mask_encut = (
            (conv_df["nk_1"] == min_kx)
            & (conv_df["nk_2"] == min_ky)
            & (conv_df["nk_3"] == min_kz)
        )
        # filtered df
        filtered_encut_df = conv_df.loc[mask_encut].copy()
        # calculate relative E_0 as meV/atom
        filtered_encut_df["relative E_0 [meV / atom]"] = (
            (filtered_encut_df["E_0 [eV]"] - ev_ref_encut) * 1000
        ) / num_atoms
        # calculate relative pressure in kbar
        filtered_encut_df["relative_p_ext [kbar]"] = (
            filtered_encut_df["p_ext [kbar]"] - pressure_ref_encut
        )

        # filter df to have only rows with min encut
        # use to find kpoints
        mask_kpoints = conv_df["Cutoff [eV]"] == min_cut
        filtered_kpoints_df = conv_df.loc[mask_kpoints].copy()

        # calculate relative E_0 as meV/atom
        filtered_kpoints_df["relative E_0 [meV / atom]"] = (
            (filtered_kpoints_df["E_0 [eV]"] - ev_ref_k_points) * 1000
        ) / num_atoms
        # calculate relative pressure in kbar
        filtered_kpoints_df["relative_p_ext [kbar]"] = (
            filtered_kpoints_df["p_ext [kbar]"] - pressure_ref_k_points
        )

        # combine both dataframes for writing
        combined_df = pd.concat(
            [filtered_encut_df, filtered_kpoints_df], ignore_index=True
        )
        csv_file_path = Path(conv_csv_path).parent / "full_convergence_data.csv"
        combined_df.to_csv(csv_file_path, index=False)

        # Use filtered dataframes to find values for convergence
        say("\nDetermining planewave cutoff from convergence test \n")
        encut_select = find_conv_values(
            filtered_encut_df, threshold_cut, threshold_k, safe_mode
        )[0]
        say("\nDetermining k-points from convergence test \n")
        k_point_select = find_conv_values(
            filtered_kpoints_df, threshold_cut, threshold_k, safe_mode
        )[1]

        if encut_select is None or k_point_select is None:
            print(
                "Convergence not achieved for cutoff and/or k-points. "
                "INCAR/KPOINTS not written."
            )
            return

        say("\n Planewave cutoff selected = ", encut_select, " eV")
        say("\n k-points selected = ", k_point_select, "\n")
        print(
            f"\nConvergence processed: ENCUT = {encut_select} eV, "
            f"KPOINTS = {k_point_select[0]}x{k_point_select[1]}x{k_point_select[2]}\n"
        )
        # function to make INCAR...
        vp.write_incar(conv_path, encut_select, "INCAR_CONV", "conv")
        # function to write new KPOINTS file:
        vp.write_k_points(conv_path, k_point_select, "KPOINTS_CONV")

    else:
        print(
            "ERROR: Overlaps found in POSCAR, convergence thresholds will be incorrect."
        )
        print("Please check your POSCAR file is valid.")


# pull out data from convergence tests to populate menu
def get_conv_val(conv_path):
    param_list = []
    # find kpoints values first
    k_points_path = Path(conv_path) / "KPOINTS_CONV"
    k_points_data = vp.parse_k_points(k_points_path)
    # then encut value
    incar_path = Path(conv_path) / "INCAR_CONV"
    incar_data = vp.parse_incar(incar_path)
    encut = incar_data["ENCUT"]
    # combine into list
    param_list += k_points_data
    param_list.append(encut)
    # return to menu
    return param_list
