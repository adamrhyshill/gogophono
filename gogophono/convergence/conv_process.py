import os
import shutil

from pathlib import Path
from gogophono.io_menu.file_validation import validate_file
import gogophono.tools.vasp_parse as vp
from gogophono.tools import symmetry
import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.config import get_template_dir
from gogophono.io_menu.output import say
from gogophono.io_menu.mode import get_struct_mode
from gogophono.tools.mode_detect import resolve_auto_mode
import pandas as pd
import subprocess as sp
from importlib_resources import files


def conv_setup(poscar_path, resources=hpc.JobResources(12, "1-0", 1)):
    # every structure is symmetrised before its first calculation; a structure
    # already standardised under its current settings is left as it is. Raises
    # symmetry.SymmetryError when it cannot be standardised.
    symmetry.prepare_structure(poscar_path)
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
            # the INCAR comes straight from the template, so check here that
            # its functional suits the POTCAR (a kept one included)
            vp.check_functional(conv_folder_path / "INCAR")
            # spin polarisation, MAGMOM and +U as for every other INCAR, so the
            # test converges the same Hamiltonian the later stages compute
            tags = dict(vp.magnetism_tags(new_poscar_path))
            template = vp.parse_incar(conv_folder_path / "INCAR")
            tags.update(vp.hubbard_tags(new_poscar_path, template))
            if tags.get("ISPIN") == 2 and "LORBIT" not in template:
                # per-ion moments in OUTCAR, so a moment that collapses to
                # zero is recognised afterwards (magnetic_screen)
                tags["LORBIT"] = 10
            if tags:
                vp.incar_change(
                    conv_folder_path / "INCAR", list(tags), list(tags.values()),
                    add_missing=True,
                )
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


def _split_convergence_sweeps(conv_df):
    """Split the combined convergence data into its two 1-D sweeps.

    ``process_conv`` writes ``full_convergence_data.csv`` as the concatenation of
    an ENCUT sweep (cutoff varied at the coarsest k-mesh) and a k-point sweep
    (k-mesh varied at the lowest cutoff). Recover each by selecting the rows at
    the minimum k-mesh and the minimum cutoff respectively. Returns
    ``(encut_sweep, kpoint_sweep)`` DataFrames sorted by the swept quantity.
    """
    min_cut = conv_df["Cutoff [eV]"].min()
    min_kx = conv_df["nk_1"].min()
    min_ky = conv_df["nk_2"].min()
    min_kz = conv_df["nk_3"].min()

    encut_sweep = conv_df[
        (conv_df["nk_1"] == min_kx)
        & (conv_df["nk_2"] == min_ky)
        & (conv_df["nk_3"] == min_kz)
    ].sort_values("Cutoff [eV]")
    kpoint_sweep = conv_df[conv_df["Cutoff [eV]"] == min_cut].sort_values("n_k")
    return encut_sweep, kpoint_sweep


def _focused_ylim(values, threshold=None, pad=1.3):
    """A symmetric y-range that shows the converged tail and the threshold band.

    The coarsest convergence points sit far from the converged value, so a full
    autoscale squashes the settled tail - and the threshold guides - into an
    unreadable sliver near zero. This bases the range on the converged tail (the
    second half of the sweep) and the threshold, so those large early points
    simply clip off the top/bottom and the region that actually matters fills the
    axes. Returns ``(-lim, lim)`` or None if there is nothing finite to plot.
    """
    import numpy as np

    y = np.asarray(list(values), dtype=float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    # the converged tail: roughly the last two-thirds of the sweep (at least the
    # last three points) - enough to show the approach to the threshold while the
    # far-from-converged coarse points at the start clip off
    tail = y[-max(3, (2 * y.size) // 3):]
    scale = float(np.max(np.abs(tail)))
    if threshold:
        # keep the +/- threshold guides comfortably inside the view
        scale = max(scale, abs(float(threshold)))
    if scale <= 0:
        scale = float(np.max(np.abs(y))) or 1.0
    lim = scale * pad
    return (-lim, lim)


def plot_convergence(conv_path, threshold_k=None, threshold_cut=None):
    """Plot the convergence curves from a processed convergence test.

    Reads ``full_convergence_data.csv`` (written by :func:`process_conv`) in
    ``conv_path`` and draws the relative energy (meV/atom) and relative external
    pressure (kbar) against the planewave cutoff and against the k-point count,
    with the convergence thresholds marked as horizontal guides. The figure is
    saved to ``convergence_curves.pdf`` in the same folder. Returns the pdf path,
    or None if the data are not available.
    """
    conv_path = Path(conv_path)
    data_csv = conv_path / "full_convergence_data.csv"
    if not validate_file(data_csv, silent=False):
        print(
            "No full_convergence_data.csv found. Run 'Check convergence reached' "
            "for this folder first to process the raw data."
        )
        return None

    # headless backend so the plot works over SSH without a display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conv_df = pd.read_csv(data_csv)
    encut_sweep, kpoint_sweep = _split_convergence_sweeps(conv_df)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    e_col = "relative E_0 [meV / atom]"
    p_col = "relative_p_ext [kbar]"

    # energy / pressure vs planewave cutoff
    axes[0, 0].plot(encut_sweep["Cutoff [eV]"], encut_sweep[e_col], "o-")
    axes[0, 0].set_xlabel("Planewave cutoff (eV)")
    axes[0, 0].set_ylabel("Relative energy (meV/atom)")
    axes[1, 0].plot(encut_sweep["Cutoff [eV]"], encut_sweep[p_col], "o-")
    axes[1, 0].set_xlabel("Planewave cutoff (eV)")
    axes[1, 0].set_ylabel("Relative pressure (kbar)")

    # energy / pressure vs number of k-points
    axes[0, 1].plot(kpoint_sweep["n_k"], kpoint_sweep[e_col], "s-")
    axes[0, 1].set_xlabel("Number of k-points")
    axes[0, 1].set_ylabel("Relative energy (meV/atom)")
    axes[1, 1].plot(kpoint_sweep["n_k"], kpoint_sweep[p_col], "s-")
    axes[1, 1].set_xlabel("Number of k-points")
    axes[1, 1].set_ylabel("Relative pressure (kbar)")

    # threshold guides (+/-) so the eye can see where each curve settles
    if threshold_cut is not None:
        for ax in (axes[0, 0], axes[0, 1]):
            ax.axhline(threshold_cut, color="grey", ls="--", lw=0.8)
            ax.axhline(-threshold_cut, color="grey", ls="--", lw=0.8)
    if threshold_k is not None:
        for ax in (axes[1, 0], axes[1, 1]):
            ax.axhline(threshold_k, color="grey", ls="--", lw=0.8)
            ax.axhline(-threshold_k, color="grey", ls="--", lw=0.8)

    # focus each y-axis on the convergence region so the large coarse-grid points
    # do not blow up the scale and hide where the curves settle
    for ax, vals, thr in (
        (axes[0, 0], encut_sweep[e_col], threshold_cut),
        (axes[1, 0], encut_sweep[p_col], threshold_k),
        (axes[0, 1], kpoint_sweep[e_col], threshold_cut),
        (axes[1, 1], kpoint_sweep[p_col], threshold_k),
    ):
        ylim = _focused_ylim(vals, thr)
        if ylim is not None:
            ax.set_ylim(ylim)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Convergence: {conv_path.parent.name}")
    fig.tight_layout()

    pdf_path = conv_path / "convergence_curves.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Convergence curves saved to {pdf_path}.")
    return pdf_path


def resume_convergence(conv_path):
    """Resubmit an incomplete convergence test so it picks up where it stopped.

    ``run_conv.py`` reuses any per-test subfolder whose VASP run already
    finished, so resubmitting the existing job script resumes the sweep rather
    than repeating completed points. Uses the progress reporter to decide whether
    there is anything left to do. Returns True if a job was resubmitted.
    """
    from gogophono.workflow import status_report as sr

    conv_path = Path(conv_path)
    text, done, total = sr.convergence_status(conv_path)
    print(f"Convergence status: {text}")

    if total is not None and done >= total:
        print("Convergence test already complete - nothing to resubmit.")
        return False

    sub_path = conv_path / "convergence_python_VASP.sub"
    if not validate_file(sub_path, silent=False):
        print(
            "No convergence job script (convergence_python_VASP.sub) found in "
            f"{conv_path}. Set up the convergence calculation first."
        )
        return False

    print(
        "Resubmitting - completed test folders are reused, so only the "
        "outstanding (cutoff, k-mesh) points will run."
    )
    hpc.submit_job(sub_path)
    return True


def export_convergence_summary(conv_path):
    """Write the chosen converged parameters for a structure to a CSV row.

    Reads the selected k-mesh and ENCUT from the processed convergence folder
    (``INCAR_CONV``/``KPOINTS_CONV``) and writes them to
    ``convergence_summary.csv`` in that folder, ready to collate across a batch.
    Returns the csv path, or None if the folder has not been processed yet.
    """
    from gogophono.io_menu.file_validation import validate_conv_dir

    conv_path = Path(conv_path)
    if not validate_conv_dir(conv_path, silent=False):
        print(
            "This folder has no processed convergence result "
            "(INCAR_CONV/KPOINTS_CONV missing). Run 'Check convergence reached' "
            "first."
        )
        return None

    kx, ky, kz, encut = get_conv_val(conv_path)
    summary = pd.DataFrame(
        [
            {
                "structure": conv_path.parent.name,
                "kx": kx,
                "ky": ky,
                "kz": kz,
                "ENCUT_eV": encut,
            }
        ]
    )
    csv_path = conv_path / "convergence_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Chosen convergence parameters written to {csv_path}:")
    print(f"  k-points {kx}x{ky}x{kz}, ENCUT {encut} eV")
    return csv_path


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
