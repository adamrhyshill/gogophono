import os
import shutil

from pathlib import Path
from phonopy_workflow.io_menu.file_validation import validate_file
import phonopy_workflow.tools.vasp_parse as vp
import phonopy_workflow.io_menu.hpc_scripts as hpc
from phonopy_workflow.config import get_template_dir
import pandas as pd
import os
import subprocess as sp
from importlib_resources import files


def conv_setup(
    poscar_path, struct_mode, silent, user_cores=12, user_time="1-0", user_nodes=1
):
    # template directory for scripts to copy
    template_dir = get_template_dir()
    job_template_dir = files("phonopy_workflow") / "templates" / "job_scripts"
    python_template_dir = files("phonopy_workflow") / "templates" / "python_jobs"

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
    shutil.copy(incar_path, conv_folder_path / "INCAR")
    # copy python script
    conv_python_path = Path(python_template_dir / "run_conv.py")
    shutil.copy(conv_python_path, conv_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        if not validate_file(new_poscar_path.with_name("POTCAR"), silent):
            if vp.create_potcar(new_poscar_path):
                # print("CREATED POTCAR IN CONVERGENCE DIRECTORY")
                # define jobscript path
                sub_job_path = Path(conv_folder_path / "convergence_python_VASP.sub")
                # create jobscript contents
                script_contents = hpc.write_job_script(
                    "run_conv.py", "VASP_conv", user_cores, user_time, user_nodes
                )
                # write jobscript
                with open(sub_job_path, "w") as jobscript:
                    jobscript.write(script_contents)
                # submit job
                hpc.submit_job(sub_job_path)

    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(conv_folder_path)


def find_k_point_convergence(conv_df, threshold_k, safe_mode):
    # process df to find lowest kpoints with acceptable conv
    # Filter rows where column 'relative_p_ext [kbar]' has negative values
    negative_values = conv_df[conv_df["relative_p_ext [kbar]"] < 0]
    count_neg = negative_values.shape[0]
    print("Warning!", count_neg, "negative values found compared to max k-points.")
    print("Check convergence result carefully.")
    print(negative_values)

    if safe_mode:
        # Check if all values after each index are below the threshold
        for i in range(len(conv_df)):
            if (
                conv_df.loc[i, "relative_p_ext [kbar]"] < threshold_k
                and (conv_df.loc[i + 1 :, "relative_p_ext [kbar]"] < threshold_k).all()
            ):
                first_valid_k_points = conv_df.loc[[i]]
                print(first_valid_k_points)
                k_points = (
                    first_valid_k_points[["nk_1", "nk_2", "nk_3"]].iloc[0].tolist()
                )
                break
        else:
            print(
                "No value meets the condition. Check convergence achieved for reference, or run without safe_mode (risky)."
            )
    else:
        # Find the first row where column 'relative_p_ext [kbar]' is less than the threshold
        first_valid_k_points = conv_df[
            conv_df["relative_p_ext [kbar]"] < threshold_k
        ].head(1)
        print(first_valid_k_points)
        k_points = first_valid_k_points[["nk_1", "nk_2", "nk_3"]].iloc[0].tolist()

    print(k_points)
    return k_points


def find_cutoff_convergence(conv_df, threshold_cut, safe_mode):
    # process df to find lowest cutoff with acceptable conv
    # Filter rows where column 'relative E_0 [meV / atom]' has negative values
    negative_values = conv_df[conv_df["relative E_0 [meV / atom]"] < 0]
    count_neg = negative_values.shape[0]
    print("Warning!", count_neg, "negative values found compared to max cutoff.")
    print("Check convergence result carefully.")
    print(negative_values)

    if safe_mode:
        # Check if all values after each index are below the threshold
        clean_conv_df = conv_df.dropna(subset=["relative E_0 [meV / atom]"])

        for i in range(len(clean_conv_df)):
            if (
                clean_conv_df.loc[i, "relative E_0 [meV / atom]"] < threshold_cut
                and (
                    clean_conv_df.loc[i + 1 :, "relative E_0 [meV / atom]"]
                    < threshold_cut
                ).all()
            ):
                first_valid_cutoff = clean_conv_df.loc[[i]]
                print(first_valid_cutoff)
                # Extract the value from row 1, column 'relative E_0 [meV / atom]'
                cutoff = float(first_valid_cutoff.iloc[0]["Cutoff [eV]"])
                break
        else:
            print(
                "No value meets the condition. Check convergence achieved for reference, or run without safe_mode (risky)."
            )
    else:
        # Find the first row where column 'relative E_0 [meV / atom]' is less than the threshold
        first_valid_cutoff = conv_df[
            conv_df["relative E_0 [meV / atom]"] < threshold_cut
        ].head(1)
        print(first_valid_cutoff)
        # Extract the value from row 1, column 'relative E_0 [meV / atom]'
        cutoff = float(first_valid_cutoff.iloc[0]["Cutoff [eV]"])

    print(cutoff)
    return cutoff


def process_conv(
    poscar_path, conv_csv_path, threshold_k, threshold_cut, safe_mode, struct_mode
):
    # read POSCAR coordinates
    poscar_coords = vp.read_poscar_coords(poscar_path)
    # only proceed if no overlaps
    if vp.check_all_overlaps:
        ## Count number of atoms in POSCAR
        num_atoms = len(poscar_coords)

        # Path to convergence output csv
        conv_path = Path(conv_csv_path)
        conv_df = pd.read_csv(conv_path)

        # find minimum eV cutoff for k-point convergence
        min_cut = max_cut = conv_df["Cutoff [eV]"].min()
        conv_df_kpoints = conv_df.loc[conv_df["Cutoff [eV]"] == min_cut]
        # use only lowest cutoff to find pressure reference value
        conv_df_kpoint_const = conv_df_kpoints["p_ext [kbar]"].iloc[-1]
        # extract pressure for all of conv table (change back to conv_df_kpoints for constant encut)
        conv_df_kpoint_vol = conv_df["p_ext [kbar]"]
        # subtract from entire dataframe instead of just constant cutoff - better conv check
        # now kpoints df has all values for entire table
        conv_df_kpoints = conv_df_kpoint_vol - conv_df_kpoint_const

        # find max cutoff for cutoff convergence and min k_points
        max_cut = conv_df["Cutoff [eV]"].max()
        min_kx = conv_df["nk_1"].min()
        min_ky = conv_df["nk_2"].min()
        min_kz = conv_df["nk_3"].min()

        # filter by minimum k_points - only necessary if focussed on constant K
        conv_df_cutoff = conv_df[
            (conv_df["nk_1"] == min_kx)
            & (conv_df["nk_2"] == min_ky)
            & (conv_df["nk_3"] == min_kz)
        ]

        # find max encut value in eV from dataframe
        conv_df_cutoff_const = conv_df.loc[conv_df["Cutoff [eV]"] == max_cut]
        # convert to single value
        cutoff_value = conv_df_cutoff_const["E_0 [eV]"].values

        # subtract from entire table for better conv (change back to conv_df_cutoff for constant K only)
        conv_df_subtracted = ((conv_df["E_0 [eV]"] - cutoff_value) * 1000) / num_atoms

        # values relative to max k
        conv_df["relative_p_ext [kbar]"] = conv_df_kpoints
        # values relative to max cut
        conv_df["relative E_0 [meV / atom]"] = conv_df_subtracted

        # save as new dataframe
        full_df_path = Path(conv_path).with_name("full_conv.csv")
        conv_df.to_csv(full_df_path)

        # print full dataframe for debug
        # print(conv_df)

        # Use filtered dataframes to find values for convergence
        print("\nDetermining k-points from convergence test \n")
        k_point_select = find_k_point_convergence(conv_df, threshold_k, safe_mode)
        print("\nDetermining planewave cutoff from convergence test \n")
        cutoff_select = find_cutoff_convergence(conv_df, threshold_cut, safe_mode)

        print("\n k-points selected = ", k_point_select)
        print("\n Planewave cutoff selected = ", cutoff_select, " eV \n")
        # function to write new KPOINTS file:
        vp.write_k_points(conv_path, k_point_select, "KPOINTS_CONV")
        # function to make INCAR...
        vp.write_incar(conv_path, cutoff_select, "INCAR_CONV", "conv", struct_mode)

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
