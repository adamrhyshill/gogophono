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
from gogophono.tools import submission
from gogophono.convergence import conv_points
import pandas as pd
import subprocess as sp
from importlib_resources import files

CONV_SCRIPT_NAME = "convergence_python_VASP.sub"
# where the logs of a failed run are moved when the test is resubmitted, so the
# progress report judges the new run by its own output
FAILED_LOGS_DIR_NAME = "failed_logs"
# Cap on how many of one test's (cutoff, k-mesh) points run at once. Each point
# gets the test's full core request, so a batch of structures would otherwise
# put every point of every test in the queue's running set together.
CONV_ARRAY_MAX_CONCURRENT = 10

# A resubmitted test's walltime is sized from its finished points (see
# estimate_resubmit_walltime), so it asks for no more than it needs and waits
# less in the queue: the longest time predicted for a point still to run
# (scaled by cost from a finished point near it), times WALLTIME_SAFETY, plus
# the overhead of starting a task; at least WALLTIME_FLOOR_MIN, rounded up to
# WALLTIME_STEP_MIN.
WALLTIME_SAFETY = 2.0
WALLTIME_OVERHEAD_MIN = 10
WALLTIME_FLOOR_MIN = 30
WALLTIME_STEP_MIN = 15
# a point that ran out of time gets at least this many times what it had
TIMED_OUT_FACTOR = 2.0


def conv_setup(poscar_path, resources=hpc.JobResources(12, "1-0", 1)):
    """Set up and submit a convergence test beside ``poscar_path``.

    Returns True when the job was queued.
    """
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
        return False
    shutil.copy(incar_path, conv_folder_path / "INCAR")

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
            sub_job_path = write_conv_job(conv_folder_path, resources)
            if sub_job_path is None:
                return False
            return submit_conv_job(sub_job_path)
        else:
            print("CANNOT CREATE POTCAR. Job not submitted.")

    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(conv_folder_path)
    return False


def write_conv_job(conv_folder_path, resources):
    """Write the convergence job script in ``conv_folder_path`` for ``resources``.

    The (cutoff, k-mesh) points are planned here (conv_points) and the script
    is a job array with one task per point, each asking for ``resources`` -
    so the walltime is that of one point, not the whole sweep. The current
    run_conv.py driver is copied in beside it, and points that already
    finished (a test set up before the points were planned keeps its folders)
    are recorded so they are not run again.

    Also sets NCORE in the folder's INCAR to suit the cores, so a script
    rewritten with new resources (see :func:`resume_convergence`) still runs.
    Returns the script path, or None when no script could be written.
    """
    conv_folder_path = Path(conv_folder_path)
    try:
        points, skipped = conv_points.write_plan(conv_folder_path)
    except Exception as exc:
        print(
            f"Cannot plan the convergence points in {conv_folder_path}: {exc}. "
            "Job not written."
        )
        return None
    for n1, n2, n3 in skipped:
        say(
            f"Skipping {n1}x{n2}x{n3} k-mesh: fewer than "
            f"{vp.TETRAHEDRON_MIN_KPOINTS} irreducible k-points, which the "
            "tetrahedron method (ISMEAR = -5) cannot run."
        )
    if conv_points.adopt_finished_runs(conv_folder_path, points):
        conv_points.write_csv(conv_folder_path, points)
    driver = files("gogophono") / "templates" / "python_jobs" / "run_conv.py"
    shutil.copy(driver, conv_folder_path / "run_conv.py")
    # size cores/nodes from the structure (no-op unless auto-sizing was
    # requested)
    resources = hpc.resolve_resources_for_poscar(
        resources, conv_folder_path / "POSCAR", stage="convergence"
    )
    # match NCORE in the copied template INCAR to the resolved cores so
    # it divides the total MPI ranks (cores * nodes), and drop any NPAR
    # (VASP honours only one of the two); otherwise VASP aborts with
    # "M_divide: can not subdivide N nodes by M".
    vp.incar_change(
        conv_folder_path / "INCAR",
        ["NCORE", "NPAR"],
        [hpc.compute_ncore(resources.cores, resources.nodes), None],
    )
    script_contents = hpc.write_job_script(
        "run_conv.py",
        "VASP_conv",
        resources.cores,
        resources.time,
        resources.nodes,
        array_size=len(points),
        array_throttle=CONV_ARRAY_MAX_CONCURRENT,
    )
    if script_contents is None:
        return None
    sub_job_path = conv_folder_path / CONV_SCRIPT_NAME
    with open(sub_job_path, "w") as jobscript:
        jobscript.write(script_contents)
    return sub_job_path


def submit_conv_job(sub_job_path, indices=None):
    """Submit a convergence job script and record whether it was queued, so a
    later resubmission can tell a never-queued test from one in the queue.

    ``indices`` limits a job array to those points (the ones still to run);
    None runs the whole array.
    """
    args = (
        hpc.array_override_args(indices, CONV_ARRAY_MAX_CONCURRENT)
        if indices else ()
    )
    result = hpc.submit_job(sub_job_path, args)
    queued = result is not False
    submission.record_submission(sub_job_path, queued, job_id=hpc.job_id_of(result))
    return queued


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
        # the first (coarsest) row within both thresholds, whatever the finer
        # rows do. Stopping at it is the whole point: the reference row always
        # passes (it is compared with itself), so carrying on would always
        # end on the most expensive setting.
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
                break
        else:
            print(
                "No value meets the condition. Check convergence achieved for "
                "reference."
            )

    # print(chosen_cutoff)
    # print(chosen_k_points)
    return (chosen_cutoff, chosen_k_points)


def _refresh_conv_csv(conv_dir):
    """Rebuild a planned test's convergence_test.csv from its point results
    (points finishing together can race to write it), and warn when some
    points have not finished: the reference values are then taken from the
    finest point that did run.

    Returns the number of planned points, or None for a test set up before
    points were planned."""
    points = conv_points.read_plan(conv_dir)
    if points is None:
        return None
    conv_points.adopt_finished_runs(conv_dir, points)
    conv_points.write_csv(conv_dir, points)
    missing = conv_points.missing_indices(conv_dir, points)
    if missing:
        print(
            f"WARNING: {Path(conv_dir).parent.name}: {len(missing)} of "
            f"{len(points)} convergence points have not finished (array tasks "
            f"{hpc.index_ranges(missing)}). The thresholds are judged against "
            "the finest point that ran; resubmit the rest for a full sweep."
        )
    return len(points)


# Written beside INCAR_CONV / KPOINTS_CONV: how many of the test's points the
# thresholds were judged from, so the progress report can say when points
# finished after the thresholds were set (and they should be processed again).
PROCESSED_RECORD = "thresholds_processed.json"


def write_processed_record(conv_dir, points_used, points_total):
    import json

    try:
        (Path(conv_dir) / PROCESSED_RECORD).write_text(
            json.dumps(
                {"points_used": points_used, "points_total": points_total}, indent=2
            ),
            encoding="utf-8",
        )
    except OSError:
        pass  # only read by the progress report


def read_processed_record(conv_dir):
    """``{"points_used", "points_total"}`` from the last threshold processing,
    or None (not processed, or processed before this was recorded)."""
    import json

    try:
        record = json.loads(
            (Path(conv_dir) / PROCESSED_RECORD).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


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
        points_total = _refresh_conv_csv(conv_path.parent)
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
        write_processed_record(conv_path.parent, len(conv_df), points_total)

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


def set_aside_failure_logs(conv_path):
    """Move the logs of a failed run into ``failed_logs/<date-time>/``.

    The progress report calls a test FAILED while such a log sits in its folder,
    so they are moved before a resubmission; the new run is then reported by its
    own output, and the old logs are kept for reference. Returns the folder they
    went to, or None when there were none.
    """
    import datetime
    from gogophono.workflow import status_report as sr

    conv_path = Path(conv_path)
    logs = sr.failure_logs(conv_path)
    if not logs:
        return None
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    target = conv_path / FAILED_LOGS_DIR_NAME / stamp
    target.mkdir(parents=True, exist_ok=True)
    for log in logs:
        log.rename(target / log.name)
    return target


def _point_costs(conv_dir, points):
    """Relative cost of each point's run, by index: ENCUT^1.5 (plane waves per
    k-point) times its irreducible k-points (the full mesh when they cannot be
    counted - for every point alike, so the costs stay comparable)."""
    poscar = Path(conv_dir) / "POSCAR"
    counts = {
        p["index"]: vp.count_irreducible_kpoints(poscar, p["kmesh"]) for p in points
    }
    if any(n is None for n in counts.values()):
        counts = {
            p["index"]: p["kmesh"][0] * p["kmesh"][1] * p["kmesh"][2] for p in points
        }
    return {p["index"]: p["cutoff"] ** 1.5 * counts[p["index"]] for p in points}


def timed_out_indices(conv_dir):
    """The array tasks whose SLURM log (``slurm-<job>_<task>.out``) says they
    ran out of time."""
    found = set()
    for log in Path(conv_dir).glob("slurm-*_*.out"):
        task = log.stem.rsplit("_", 1)[-1]
        if task.isdigit() and "due to time limit" in _log_tail(log):
            found.add(int(task))
    return found


def _log_tail(path, n_bytes=65536):
    from gogophono.workflow import status_report as sr

    return sr._file_tail_lower(Path(path), n_bytes)


def estimate_resubmit_walltime(conv_dir, points, missing, current=None):
    """The walltime for resubmitting points ``missing`` of a test, from the
    run times of its finished points; None when none has a run time.

    Each point still to run is scaled from the finished point nearest below it
    in cost (:func:`_point_costs`), or the cheapest finished one when none is
    below: a nearby point's time holds the same start-up overhead and SCF
    behaviour, where the cheapest point's would be blown up by the whole cost
    range. The longest of these, then WALLTIME_SAFETY, WALLTIME_OVERHEAD_MIN,
    WALLTIME_FLOOR_MIN and WALLTIME_STEP_MIN. A point that ran out of time
    under ``current`` (the walltime its task had) gets at least
    TIMED_OUT_FACTOR times that. Never more than the walltime other jobs get.
    Returns ``(walltime, reason)``.
    """
    conv_dir = Path(conv_dir)
    timed = [
        (p, r["t [s]"])
        for p in points
        if (r := conv_points.point_result(conv_dir, p)) and r.get("t [s]")
    ]
    left = [p for p in points if p["index"] in set(missing)]
    if not timed or not left:
        return None
    costs = _point_costs(conv_dir, points)

    def predict(point):
        """(seconds, reference point, its time) for a point still to run."""
        cost = costs[point["index"]]
        below = [pt for pt in timed if costs[pt[0]["index"]] <= cost]
        above = [pt for pt in timed if costs[pt[0]["index"]] >= cost]
        # the nearest finished point above bounds it: a cheaper run should not
        # take longer than one that already finished
        nearest_above = (
            min(above, key=lambda pt: (costs[pt[0]["index"]], -pt[1])) if above else None
        )
        if below:
            ref, ref_time = max(below, key=lambda pt: (costs[pt[0]["index"]], pt[1]))
            seconds = ref_time * cost / costs[ref["index"]]
            if nearest_above is not None and nearest_above[1] < seconds:
                ref, ref_time = nearest_above
                seconds = ref_time
            return seconds, ref, ref_time
        ref, ref_time = nearest_above
        return ref_time * cost / costs[ref["index"]], ref, ref_time

    (need_s, ref, ref_time), costly = max(
        ((predict(p), p) for p in left), key=lambda item: item[0][0]
    )
    need_min = need_s / 60.0
    minutes = need_min * WALLTIME_SAFETY + WALLTIME_OVERHEAD_MIN
    reason = (
        f"{costly['dir']} should take about {need_min:.0f} min, scaled from "
        f"{ref['dir']} ({ref_time / 60:.0f} min)"
    )

    out_of_time = sorted(timed_out_indices(conv_dir) & set(missing))
    if out_of_time and current:
        try:
            floor = TIMED_OUT_FACTOR * hpc.walltime_minutes(current)
        except (ValueError, AttributeError):
            floor = 0
        if floor > minutes:
            minutes = floor
            reason += (
                f"; {len(out_of_time)} ran out of time at {current}, so "
                f"{TIMED_OUT_FACTOR:g}x that"
            )

    minutes = max(minutes, WALLTIME_FLOOR_MIN)
    minutes = WALLTIME_STEP_MIN * -(-minutes // WALLTIME_STEP_MIN)
    try:
        n_atoms = vp.count_atoms(conv_dir / "POSCAR")
    except Exception:
        n_atoms = None
    cap = hpc.estimate_walltime(n_atoms)
    if minutes > hpc.walltime_minutes(cap):
        return cap, reason + f"; capped at the job walltime {cap}"
    return hpc.format_walltime(minutes), reason


_QUERY_QUEUE = object()


def _size_walltime(conv_path, sub_path, points, indices, previous_walltime):
    """Set the job script's walltime from the finished points, and say so."""
    estimate = estimate_resubmit_walltime(
        conv_path, points, indices, previous_walltime
    )
    if estimate is None:
        return
    walltime, reason = estimate
    asked = hpc.script_walltime(sub_path)
    try:
        same = asked and hpc.walltime_minutes(asked) == hpc.walltime_minutes(walltime)
    except (ValueError, AttributeError):
        same = False
    if same or not hpc.set_script_walltime(sub_path, walltime):
        return
    print(f"Walltime {walltime} per point (was {asked}): {reason}.")


def resume_convergence(conv_path, resources=None, queue=_QUERY_QUEUE):
    """Resubmit an unfinished, failed or never-started convergence test.

    Only the (cutoff, k-mesh) points without a result are submitted, as
    tasks of the test's job array. A test set up before its points were
    planned (no convergence_points.json) has a serial job script, which reuses
    any point whose run already finished; submitted as it is, it stays
    serial, and rewritten with new ``resources`` it becomes an array. Uses the
    progress reporter to decide whether there is anything left to do.

    With ``resources`` None the existing job script is submitted as it is;
    otherwise it is rewritten for ``resources`` first (more walltime after a
    walltime kill, say). A test whose setup stopped before its job script was
    written is set up again from the structure's POSCAR, which needs
    ``resources``.

    When some points have finished, the job script's walltime is set from
    their run times (:func:`estimate_resubmit_walltime`) unless ``resources``
    were typed in, which are used as given.

    A test with a job still in the SLURM queue is left alone. ``queue`` is
    :func:`hpc.queued_jobs`'s answer, for a caller resubmitting many tests;
    by default the queue is asked here. Returns True if a job was queued.
    """
    from gogophono.workflow import status_report as sr

    conv_path = Path(conv_path)
    text, done, total = sr.convergence_status(conv_path)
    print(f"{conv_path.parent.name}: {text}")

    if total is not None and done >= total:
        print("Convergence test already complete - nothing to resubmit.")
        return False

    if queue is _QUERY_QUEUE:
        queue = hpc.queued_jobs()
    in_queue = hpc.jobs_in(conv_path, queue)
    if in_queue:
        print(
            f"Still in the queue (job {', '.join(in_queue)}) - not resubmitted. "
            "Cancel it first (scancel) to resubmit."
        )
        return False

    sub_path = conv_path / CONV_SCRIPT_NAME
    if not sub_path.is_file():
        poscar = conv_path.parent / "POSCAR"
        if resources is None:
            print(
                f"No convergence job script ({CONV_SCRIPT_NAME}) found in "
                f"{conv_path}: its setup did not finish. Give job resources to "
                "set it up again."
            )
            return False
        if not poscar.is_file():
            print(
                f"Cannot set up {conv_path} again: no POSCAR in "
                f"{conv_path.parent} to start from."
            )
            return False
        print("Setup had not finished - setting the convergence test up again.")
        return conv_setup(poscar, resources)

    # what the tasks that ran had, before any rewrite
    previous_walltime = hpc.script_walltime(sub_path)
    if resources is not None:
        sub_path = write_conv_job(conv_path, resources)
        if sub_path is None:
            return False

    points = conv_points.read_plan(conv_path)
    indices = None
    if points is not None:
        # a run killed after VASP finished but before its result was written
        # counts as finished
        if conv_points.adopt_finished_runs(conv_path, points):
            conv_points.write_csv(conv_path, points)
        indices = conv_points.missing_indices(conv_path, points)
        if not indices:
            print("Every convergence point has finished - nothing to resubmit.")
            return False
        # a walltime typed in is used as given; otherwise it is sized from the
        # finished points (read before their logs are set aside below)
        if resources is None or getattr(resources, "auto", False):
            _size_walltime(conv_path, sub_path, points, indices, previous_walltime)

    moved = set_aside_failure_logs(conv_path)
    if moved is not None:
        say(f"Logs of the failed run moved to {moved}")
    if indices is not None and len(indices) < len(points):
        print(
            f"Resubmitting {len(indices)} of {len(points)} points (array tasks "
            f"{hpc.index_ranges(indices)}); the finished ones are kept."
        )
        return submit_conv_job(sub_path, indices)
    if done:
        say(
            "Resubmitting - completed test folders are reused, so only the "
            "outstanding (cutoff, k-mesh) points will run."
        )
    return submit_conv_job(sub_path)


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
