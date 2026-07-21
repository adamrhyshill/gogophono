import os
import shutil

from pathlib import Path
from importlib_resources import files

import gogophono.io_menu.file_validation as fv
import gogophono.tools.vasp_parse as vp
import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.output import say


def opt_setup(
    conv_folder_path,
    conv_data,
    override,
    exists,
    resources=hpc.JobResources(12, "1-0", 1),
):
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    parent_folder = Path(conv_folder_path).parent

    # make opt folder
    opt_folder_path = Path(parent_folder / "1_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # size cores/nodes from the converged structure before NCORE/jobscript are
    # written (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(
        resources, Path(conv_folder_path) / "POSCAR"
    )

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
    vp.write_incar(
        opt_data_path, conv_data[3], "INCAR", "opt", resources.cores, resources.nodes
    )

    # make new KPOINTS file from converged data
    vp.write_k_points(opt_data_path, conv_data[:3], "KPOINTS")

    if override:
        # new POSCAR file needs to be defined because the program doesn't know where it is
        if not exists:
            print("User inputs chosen, a POSCAR is needed for atom positions.")
            poscar_path = fv.get_file_path("POSCAR for optimisation calc")
            if fv.validate_file(poscar_path):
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
        say("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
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
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)


def check_opt_results(opt_folder_path):
    """Report the results of a completed structure optimisation.

    Reads the OUTCAR/OSZICAR in ``opt_folder_path`` and prints whether the run
    finished cleanly along with the key results (ionic steps, final energy,
    external pressure and elapsed time). Results are printed directly so they
    remain visible even in silent mode, as this is user-requested key output.
    """
    opt_folder_path = Path(opt_folder_path)
    outcar_path = opt_folder_path / "OUTCAR"

    if not fv.validate_file(outcar_path):
        print(f"No OUTCAR found in {opt_folder_path}. Has the calculation run?")
        return

    # number of ionic steps if the run finished cleanly, -1 otherwise
    num_steps = vp.check_complete(outcar_path)
    if num_steps == -1:
        print(
            "Optimisation did not complete cleanly (OUTCAR incomplete). "
            "The structure may not be fully relaxed - check the calculation."
        )
        return

    # results from the completed run
    final_energy = vp.read_outcar_energy(outcar_path)
    outcar_data = vp.read_outcar(outcar_path)
    p_ext, t_elapsed = outcar_data if outcar_data is not None else (None, None)

    print("\n--- Optimisation Results ---")
    print(f"Path                : {opt_folder_path}")
    print(f"Completed           : yes ({num_steps} ionic steps)")
    if final_energy is not None:
        print(f"Final energy        : {final_energy} eV")
    if p_ext is not None:
        print(f"External pressure   : {p_ext} kbar")
    if t_elapsed is not None:
        print(f"Elapsed time        : {t_elapsed} s")

    # confirm the relaxed structure was written for downstream stages
    opt_poscar = opt_folder_path / "POSCAR.Opt"
    if opt_poscar.is_file() and opt_poscar.stat().st_size > 0:
        print(f"Optimised structure : {opt_poscar}")
    else:
        print(
            "Optimised structure : NOT written (POSCAR.Opt missing/empty) - "
            "downstream stages will fail."
        )
    print("")


def reopt_setup(
    opt_folder_path,
    incar_tag_change,
    incar_value_change,
    resources=hpc.JobResources(12, "1-0", 1),
):
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    # find parent folder
    parent_folder = Path(opt_folder_path).parent
    opt_dirs_list = fv.find_opt_dirs(parent_folder)

    say(opt_dirs_list)

    # find labels from folder names
    labels = [fv.extract_label(opt_dir) for opt_dir in opt_dirs_list]

    say(labels)
    # parse label to find max one
    max_label_folder = fv.max_label(labels)

    # increment label
    new_label = fv.increment_label(max_label_folder)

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

    # size cores/nodes from the structure (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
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
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)


def _opt_cycles(opt_folder_path):
    """Sorted Opt-NNN restart-cycle folders inside an optimisation folder."""
    return sorted(Path(opt_folder_path).glob("Opt-*"))


def _final_cycle_outcar(opt_folder_path):
    """OUTCAR of the last restart cycle that has one, or None."""
    for cycle in reversed(_opt_cycles(opt_folder_path)):
        outcar = cycle / "OUTCAR"
        if outcar.is_file():
            return outcar
    return None


def relaxation_sanity_check(opt_folder_path):
    """Report whether a relaxation is healthy beyond simply having finished.

    On top of :func:`check_opt_results` (which reports completion, energy and
    pressure), this inspects the *quality* of the relaxation: the maximum
    residual force and net drift at the final ionic step, and how much the cell
    changed from the input POSCAR to the relaxed POSCAR.Opt (volume and each
    lattice length). A large volume/length change is the classic sign of a
    molecular crystal drifting under a poor dispersion setting, and a residual
    force above the INCAR's EDIFFG force criterion means the geometry is not
    actually converged. Results are printed directly so they survive silent mode.
    """
    opt_folder_path = Path(opt_folder_path)
    outcar = _final_cycle_outcar(opt_folder_path)
    if outcar is None:
        # no restart cycle yet - fall back to an OUTCAR in the folder itself
        candidate = opt_folder_path / "OUTCAR"
        outcar = candidate if candidate.is_file() else None
    if outcar is None:
        print(
            f"No OUTCAR found under {opt_folder_path}. Has the optimisation run?"
        )
        return

    print("\n--- Relaxation sanity check ---")
    print(f"Path              : {opt_folder_path}")
    print(f"Final cycle OUTCAR: {outcar.parent.name}/OUTCAR")

    num_steps = vp.check_complete(outcar)
    if num_steps == -1:
        print(
            "Completed         : NO (final cycle OUTCAR incomplete) - the values "
            "below are from an unfinished run and may be unreliable."
        )
    else:
        print(f"Completed         : yes ({num_steps} ionic steps, final cycle)")

    # residual force and drift at the final ionic step
    max_force, drift = vp.read_outcar_max_force(outcar)
    if max_force is not None:
        print(f"Max residual force: {max_force:.4f} eV/Ang")
    if drift is not None:
        print(f"Net force drift   : {drift:.4f} eV/Ang")

    # compare against the INCAR force criterion (negative EDIFFG = eV/Ang)
    incar = opt_folder_path / "INCAR"
    if incar.is_file():
        ediffg = vp.parse_incar(incar).get("EDIFFG")
        try:
            ediffg = float(ediffg)
        except (TypeError, ValueError):
            ediffg = None
        if ediffg is not None and ediffg < 0 and max_force is not None:
            tol = abs(ediffg)
            verdict = "OK" if max_force <= tol else "NOT CONVERGED"
            print(
                f"Force criterion   : |EDIFFG| = {tol:.4f} eV/Ang -> {verdict}"
            )

    # cell change from input POSCAR to relaxed POSCAR.Opt
    poscar_in = opt_folder_path / "POSCAR"
    poscar_out = opt_folder_path / "POSCAR.Opt"
    if poscar_in.is_file() and poscar_out.is_file():
        try:
            before = vp.read_poscar_cell(poscar_in)
            after = vp.read_poscar_cell(poscar_out)
        except Exception as exc:
            print(f"Cell change       : could not read cells ({exc})")
        else:
            dv = 100.0 * (after["volume"] - before["volume"]) / before["volume"]
            print(
                f"Volume            : {before['volume']:.2f} -> "
                f"{after['volume']:.2f} Ang^3 ({dv:+.1f}%)"
            )
            for axis in ("a", "b", "c"):
                d = 100.0 * (after[axis] - before[axis]) / before[axis]
                print(
                    f"  {axis}               : {before[axis]:.3f} -> "
                    f"{after[axis]:.3f} Ang ({d:+.1f}%)"
                )
            if abs(dv) > 10.0:
                print(
                    "  WARNING: large volume change (>10%). For a molecular "
                    "crystal check the dispersion correction (IVDW) and that the "
                    "cell has not collapsed or expanded unphysically."
                )
    else:
        print(
            "Cell change       : need both POSCAR and POSCAR.Opt to compare "
            "(relaxation not complete?)."
        )
    print("")


def restart_optimisation(opt_folder_path, resources=hpc.JobResources(12, "1-0", 1)):
    """Continue a stalled/killed optimisation from its latest geometry.

    Unlike :func:`reopt_setup` (which starts a fresh relaxation from a completed
    ``POSCAR.Opt`` with new INCAR settings), this recovers an optimisation that
    stopped without finishing - a walltime or out-of-memory kill. It seeds a new
    optimisation folder (next label, e.g. ``1A_...``) with the most recent
    ``CONTCAR`` as its POSCAR and the same INCAR/KPOINTS/POTCAR, then resubmits.
    """
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    opt_folder_path = Path(opt_folder_path)

    # most recent CONTCAR from the restart cycles (falls back to the folder's own)
    latest_contcar = None
    for cycle in reversed(_opt_cycles(opt_folder_path)):
        contcar = cycle / "CONTCAR"
        if contcar.is_file() and contcar.stat().st_size > 0:
            latest_contcar = contcar
            break
    if latest_contcar is None:
        candidate = opt_folder_path / "CONTCAR"
        if candidate.is_file() and candidate.stat().st_size > 0:
            latest_contcar = candidate
    if latest_contcar is None:
        print(
            f"No non-empty CONTCAR found under {opt_folder_path}; there is no "
            "partial geometry to restart from. Set up a fresh optimisation "
            "instead."
        )
        return

    # required shared inputs must be present to continue
    for name in ("INCAR", "KPOINTS", "POTCAR"):
        if not (opt_folder_path / name).is_file():
            print(f"Cannot restart: {name} missing from {opt_folder_path}.")
            return

    # build a new, higher-labelled optimisation folder alongside this one
    parent_folder = opt_folder_path.parent
    labels = [
        fv.extract_label(d)
        for d in fv.find_opt_dirs(parent_folder)
        if fv.extract_label(d) is not None
    ]
    new_label = fv.increment_label(fv.max_label(labels)) if labels else "1A"
    new_folder = parent_folder / f"{new_label}_structure_optimisation"
    os.makedirs(new_folder, exist_ok=True)

    # seed the continuation: latest geometry as POSCAR, same INCAR/KPOINTS/POTCAR
    new_poscar_path = new_folder / "POSCAR"
    shutil.copy(latest_contcar, new_poscar_path)
    for name in ("INCAR", "KPOINTS", "POTCAR"):
        shutil.copy(opt_folder_path / name, new_folder / name)

    resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)

    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, new_folder)

    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION RESTART")
        print(
            f"Restarting from {latest_contcar.parent.name}/CONTCAR "
            f"in new folder {new_folder.name}."
        )
        sub_job_path = new_folder / "optimise_python_VASP.sub"
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
            resources.cores,
            resources.time,
            resources.nodes,
        )
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN CONTCAR, RESTART WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(new_folder)


def plot_ionic_trajectory(opt_folder_path):
    """Plot the total energy over the ionic relaxation steps.

    Concatenates the OSZICAR energies from each restart cycle (Opt-NNN) in order
    and plots the total energy against the cumulative ionic step, so a stalled or
    oscillating relaxation is obvious at a glance. Writes the data to
    ``opt_trajectory.csv`` and the figure to ``opt_trajectory.pdf`` in the
    optimisation folder. Returns the pdf path, or None if no OSZICAR was read.
    """
    opt_folder_path = Path(opt_folder_path)
    cycles = _opt_cycles(opt_folder_path)
    oszicars = [c / "OSZICAR" for c in cycles if (c / "OSZICAR").is_file()]
    if not oszicars:
        candidate = opt_folder_path / "OSZICAR"
        if candidate.is_file():
            oszicars = [candidate]
    if not oszicars:
        print(f"No OSZICAR found under {opt_folder_path}. Has the optimisation run?")
        return None

    steps, energies, cycle_labels = [], [], []
    step = 0
    for oszicar in oszicars:
        try:
            cycle_energies, _ = vp.read_oszicar(oszicar)
        except Exception as exc:
            print(f"Skipping {oszicar} (could not parse: {exc}).")
            continue
        for energy in cycle_energies:
            step += 1
            steps.append(step)
            energies.append(energy)
            cycle_labels.append(oszicar.parent.name)

    if not energies:
        print("No ionic-step energies could be read from the OSZICAR file(s).")
        return None

    import pandas as pd

    df = pd.DataFrame(
        {"ionic_step": steps, "cycle": cycle_labels, "E0_eV": energies}
    )
    csv_path = opt_folder_path / "opt_trajectory.csv"
    df.to_csv(csv_path, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, energies, "o-", ms=3)
    ax.set_xlabel("Ionic step (cumulative)")
    ax.set_ylabel("Total energy E0 (eV)")
    ax.set_title(f"Ionic relaxation: {opt_folder_path.name}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf_path = opt_folder_path / "opt_trajectory.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"Ionic trajectory: {len(energies)} steps.")
    print(f"  data written to {csv_path}")
    print(f"  plot saved to  {pdf_path}")
    return pdf_path


def opt_gas_setup(
    gas_file_path,
    conv_parent,
    conv_values,
    resources=hpc.JobResources(12, "1-0", 1),
):
    mol = gas_file_path.stem
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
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

    # size cores/nodes from the gas molecule before NCORE/jobscript are written
    # (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)

    ## write new INCAR
    opt_data_path = Path(opt_folder_path / "INCAR")
    # overwrite with new cutoff value
    vp.write_incar(
        opt_data_path, conv_values[3], "INCAR", "opt", resources.cores, resources.nodes
    )
    # fix cell size for gas
    vp.incar_change(opt_data_path, ["ISIF"], [1])
    # a gas molecule sits isolated in a box, so sample the gamma point only
    # regardless of the crystal's converged k-mesh (only the ENCUT above is
    # inherited from convergence)
    vp.write_k_points(opt_data_path, [1, 1, 1], "KPOINTS")

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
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
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)
