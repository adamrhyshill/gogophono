import datetime
import json
import os
import re
import shutil

from pathlib import Path
from importlib_resources import files

import gogophono.io_menu.file_validation as fv
import gogophono.tools.vasp_parse as vp
import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.output import say
from gogophono.tools import submission
from gogophono.convergence import magnetic_screen

# Written into an optimisation folder when its job is handed to the scheduler,
# so a re-run of the batch step can tell a queued job (no output yet) from a
# folder that was set up but never submitted.
OPT_SUBMIT_RECORD = "optimisation_submitted.json"


def _record_opt_submission(opt_folder_path, submitted):
    try:
        (Path(opt_folder_path) / OPT_SUBMIT_RECORD).write_text(
            json.dumps(
                {
                    "submitted": bool(submitted),
                    "date": datetime.datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass  # only a convenience for the batch re-run check


def optimisation_state(opt_folder_path):
    """How far an optimisation folder got, for the batch steps.

    Returns one of:

        "complete"   POSCAR.Opt is there
        "submitted"  the job was queued (recorded), or has produced Opt-NNN
                     cycles - running, queued, or stopped without finishing
        "prepared"   set up, but the submission was refused - safe to redo
        "unknown"    a job script from before submissions were recorded and no
                     output yet: it may still be in the queue
        "none"       no optimisation folder (or an empty one)
    """
    opt = Path(opt_folder_path)
    if not opt.is_dir():
        return "none"
    if fv.validate_opt_dir(opt):
        return "complete"
    if any(d.is_dir() for d in opt.glob("Opt-*")):
        return "submitted"
    record = opt / OPT_SUBMIT_RECORD
    if record.is_file():
        try:
            submitted = json.loads(record.read_text(encoding="utf-8")).get("submitted")
        except (OSError, ValueError, AttributeError):
            submitted = True  # unreadable: assume queued rather than double up
        return "submitted" if submitted else "prepared"
    if any(opt.glob("*.sub")):
        return "unknown"
    return "none"


def opt_setup(
    conv_folder_path,
    conv_data,
    override,
    exists,
    resources=hpc.JobResources(12, "1-0", 1),
    poscar_path=None,
):
    # poscar_path: the POSCAR to use when there is no convergence folder to
    # copy one from (override without an existing convergence). The menu asks
    # for it up front; left as None it is asked for here, as before.
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    parent_folder = Path(conv_folder_path).parent

    # make opt folder
    opt_folder_path = Path(parent_folder / "1_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # the converged structure and mesh - or, after a magnetic screen moved the
    # structure into its magnetic cell, that cell with the converged k-point
    # spacing (see magnetic_screen.optimisation_inputs)
    kmesh = list(conv_data[:3])
    source_poscar = Path(conv_folder_path) / "POSCAR"
    if exists:
        source_poscar, kmesh = magnetic_screen.optimisation_inputs(
            conv_folder_path, conv_data[:3]
        )

    # size cores/nodes from the converged structure before NCORE/jobscript are
    # written (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(resources, source_poscar)

    # copy files to simulation folder if convergence exists

    if exists:
        # copy the starting POSCAR (and the convergence POTCAR, which suits it
        # whenever the element order is the same)
        new_poscar_path = Path(opt_folder_path / "POSCAR")
        shutil.copy(source_poscar, new_poscar_path)
        potcar_path = Path(conv_folder_path / "POTCAR")
        if vp._poscar_symbols(new_poscar_path) == vp._poscar_symbols(
            Path(conv_folder_path) / "POSCAR"
        ):
            shutil.copy(potcar_path, opt_folder_path)
        elif not vp.create_potcar(new_poscar_path):
            print("CANNOT CREATE COMPLETE POTCAR. ABORTING")
            return

    ## write new INCAR
    opt_data_path = Path(opt_folder_path / "INCAR")
    # overwrite with new cutoff value
    vp.write_incar(
        opt_data_path, conv_data[3], "INCAR", "opt", resources.cores, resources.nodes
    )

    # make new KPOINTS file from converged data
    vp.write_k_points(opt_data_path, kmesh, "KPOINTS")

    if override:
        # new POSCAR file needs to be defined because the program doesn't know where it is
        if not exists:
            if poscar_path is None:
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
        # submit job, and record it so a batch re-run does not queue it twice
        _record_opt_submission(opt_folder_path, hpc.submit_job(sub_job_path))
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

    # Optimisation folders are named "<label>_<stem>_optimisation": the stem is
    # "structure" for a crystal, but for a gas-phase reference conformer it is the
    # molecule name (Gas_mols/1_<mol>_optimisation), and several different
    # molecules share the Gas_mols parent. Preserve this folder's own stem and
    # only consider same-stem siblings when finding the latest stage, so a gas
    # reoptimisation reoptimises the right molecule (keeping its name) instead of
    # mixing molecules together or defaulting to "structure". This is what lets
    # the gas references track an energy-critical INCAR change (e.g. a swapped
    # IVDW tag) made to the crystals, keeping the lattice energies consistent.
    stem_match = re.match(
        r"^(\d+[A-Za-z]?)_(.+)_optimisation$", Path(opt_folder_path).name
    )
    stem = stem_match.group(2) if stem_match else "structure"
    stem_pattern = re.compile(rf"^(\d+[A-Za-z]?)_{re.escape(stem)}_optimisation$")

    same_stem_dirs = [
        d for d in fv.find_opt_dirs(parent_folder) if stem_pattern.match(d.name)
    ]
    say(same_stem_dirs)

    labels = [
        fv.extract_label(d) for d in same_stem_dirs if fv.extract_label(d) is not None
    ]
    say(labels)
    if not labels:
        print(
            f"Cannot reoptimise: no '{stem}' optimisation stages found in "
            f"{parent_folder}."
        )
        return
    # parse label to find the latest existing stage of this structure/molecule
    max_label_folder = fv.max_label(labels)

    # increment label for the new stage
    new_label = fv.increment_label(max_label_folder)

    # previous stage folder (source of INCAR/KPOINTS/POTCAR/POSCAR.Opt). It must
    # have finished: checked before the new folder is made, because a half-built
    # new stage would become the "latest" one and block every later reoptimisation
    prev_folder_path = Path(parent_folder / f"{max_label_folder}_{stem}_optimisation")
    if not fv.validate_opt_dir(prev_folder_path):
        print(
            f"Cannot reoptimise {parent_folder.name}: its latest stage "
            f"{prev_folder_path.name} has not finished (no POSCAR.Opt). Wait for "
            "it, restart it if it stopped (Optimisation menu, or Workflow -> "
            "Batch optimisation for many), or delete it to reoptimise from the "
            "stage before."
        )
        return False

    # make the new opt folder, keeping the stem
    opt_folder_path = Path(parent_folder / f"{new_label}_{stem}_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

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
        # submit job, and record it so a batch re-run does not queue it twice
        _record_opt_submission(opt_folder_path, hpc.submit_job(sub_job_path))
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


# A volume change beyond this (percent, input POSCAR -> POSCAR.Opt) is flagged:
# the classic sign of a molecular crystal drifting under a poor dispersion setting.
LARGE_VOLUME_CHANGE = 10.0


def _outcar_for_diagnostics(opt_folder_path):
    """The final restart cycle's OUTCAR, else one in the folder itself, else None."""
    outcar = _final_cycle_outcar(opt_folder_path)
    if outcar is None:
        # no restart cycle yet - fall back to an OUTCAR in the folder itself
        candidate = Path(opt_folder_path) / "OUTCAR"
        outcar = candidate if candidate.is_file() else None
    return outcar


def relaxation_metrics(opt_folder_path):
    """The numbers :func:`relaxation_sanity_check` reports, as a dict.

    None when there is no OUTCAR yet. Keys:

        outcar           the final cycle's OUTCAR
        n_steps          ionic steps of that cycle, -1 when it did not finish
        max_force        largest residual force at the last step (eV/A) or None
        drift            net force drift at the last step (eV/A) or None
        isym             the INCAR's ISYM (None when unset: symmetry on)
        symmetrised      whether VASP symmetrised those forces (and the drift)
        ediffg           |EDIFFG| when it is a force criterion (negative), else None
        force_converged  max_force <= |EDIFFG|, or None when either is missing
        cell             {"before": cell, "after": cell, "dv": %, "da"/"db"/"dc": %}
                         from POSCAR -> POSCAR.Opt, or None
        cell_error       why the cells could not be compared, or None
    """
    opt_folder_path = Path(opt_folder_path)
    outcar = _outcar_for_diagnostics(opt_folder_path)
    if outcar is None:
        return None

    # symmetry treatment: VASP symmetrises the forces (and hence the printed
    # drift) whenever ISYM > 0, which is its default when the tag is absent. In a
    # high-symmetry cell this averages out FFT-grid noise, so a small drift is
    # NOT proof of good numerics - the raw drift needs an ISYM=0 run (see
    # unsym_force_check).
    incar_data = {}
    incar = opt_folder_path / "INCAR"
    if incar.is_file():
        incar_data = vp.parse_incar(incar)
    isym = incar_data.get("ISYM")
    try:
        isym = int(isym)
    except (TypeError, ValueError):
        isym = None

    max_force, drift = vp.read_outcar_max_force(outcar)

    # the INCAR force criterion (negative EDIFFG = eV/Ang)
    ediffg = incar_data.get("EDIFFG")
    try:
        ediffg = float(ediffg)
    except (TypeError, ValueError):
        ediffg = None
    ediffg = abs(ediffg) if ediffg is not None and ediffg < 0 else None
    force_converged = (
        None if ediffg is None or max_force is None else max_force <= ediffg
    )

    # cell change from input POSCAR to relaxed POSCAR.Opt
    cell, cell_error = None, None
    poscar_in = opt_folder_path / "POSCAR"
    poscar_out = opt_folder_path / "POSCAR.Opt"
    if poscar_in.is_file() and poscar_out.is_file():
        try:
            before = vp.read_poscar_cell(poscar_in)
            after = vp.read_poscar_cell(poscar_out)
        except Exception as exc:
            cell_error = f"could not read cells ({exc})"
        else:
            cell = {"before": before, "after": after}
            for key, out in (("volume", "dv"), ("a", "da"), ("b", "db"), ("c", "dc")):
                cell[out] = 100.0 * (after[key] - before[key]) / before[key]
    else:
        cell_error = (
            "need both POSCAR and POSCAR.Opt to compare (relaxation not complete?)."
        )

    return {
        "outcar": outcar,
        "n_steps": vp.check_complete(outcar),
        "max_force": max_force,
        "drift": drift,
        "isym": isym,
        "symmetrised": isym is None or isym > 0,  # absent => VASP default (on)
        "ediffg": ediffg,
        "force_converged": force_converged,
        "cell": cell,
        "cell_error": cell_error,
    }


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
    The numbers come from :func:`relaxation_metrics`.
    """
    opt_folder_path = Path(opt_folder_path)
    m = relaxation_metrics(opt_folder_path)
    if m is None:
        print(
            f"No OUTCAR found under {opt_folder_path}. Has the optimisation run?"
        )
        return

    print("\n--- Relaxation sanity check ---")
    print(f"Path              : {opt_folder_path}")
    print(f"Final cycle OUTCAR: {m['outcar'].parent.name}/OUTCAR")

    if m["n_steps"] == -1:
        print(
            "Completed         : NO (final cycle OUTCAR incomplete) - the values "
            "below are from an unfinished run and may be unreliable."
        )
    else:
        print(f"Completed         : yes ({m['n_steps']} ionic steps, final cycle)")

    if m["max_force"] is not None:
        print(f"Max residual force: {m['max_force']:.4f} eV/Ang")
    if m["drift"] is not None:
        sym_tag = "symmetrised" if m["symmetrised"] else "unsymmetrised"
        print(f"Net force drift   : {m['drift']:.4f} eV/Ang ({sym_tag})")

    isym = m["isym"]
    isym_str = "unset (VASP default: symmetry ON)" if isym is None else str(isym)
    print(f"Symmetry (ISYM)   : {isym_str}")
    if m["symmetrised"]:
        print(
            "  NOTE: forces/drift above are symmetrised, so the drift may be "
            "artificially small. For the true (unsymmetrised) drift as a "
            "numerical-quality check, run the ISYM=0 static check in the "
            "optimisation Diagnostics submenu."
        )

    if m["force_converged"] is not None:
        verdict = "OK" if m["force_converged"] else "NOT CONVERGED"
        print(f"Force criterion   : |EDIFFG| = {m['ediffg']:.4f} eV/Ang -> {verdict}")

    cell = m["cell"]
    if cell is None:
        print(f"Cell change       : {m['cell_error']}")
    else:
        before, after = cell["before"], cell["after"]
        print(
            f"Volume            : {before['volume']:.2f} -> "
            f"{after['volume']:.2f} Ang^3 ({cell['dv']:+.1f}%)"
        )
        for axis in ("a", "b", "c"):
            print(
                f"  {axis}               : {before[axis]:.3f} -> "
                f"{after[axis]:.3f} Ang ({cell['d' + axis]:+.1f}%)"
            )
        if abs(cell["dv"]) > LARGE_VOLUME_CHANGE:
            print(
                f"  WARNING: large volume change (>{LARGE_VOLUME_CHANGE:g}%). For a "
                "molecular crystal check the dispersion correction (IVDW) and that "
                "the cell has not collapsed or expanded unphysically."
            )
    print("")


UNSYM_DIR_NAME = "unsym_check"
_UNSYM_SCRIPT = "unsym_check_VASP.sub"


def unsym_check_state(opt_folder_path):
    """How far the ISYM=0 drift check of an optimisation got.

        "done"         finished - :func:`unsym_results` can read it
        "running"      submitted and not finished (queued, running or stopped)
        "ready"        not run yet, and the optimisation has what it needs
        "unavailable"  not run, and cannot be: no POSCAR.Opt or a missing input

    A check that was set up but whose submission was refused counts as "ready",
    so it is set up again rather than waited on forever.
    """
    opt_folder_path = Path(opt_folder_path)
    check_dir = opt_folder_path / UNSYM_DIR_NAME
    outcar = check_dir / "OUTCAR"
    state = submission.job_state(
        check_dir,
        _UNSYM_SCRIPT,
        done=outcar.is_file() and vp.check_complete(outcar) != -1,
        has_output=outcar.is_file(),
    )
    if state == "complete":
        return "done"
    if state in ("submitted", "unknown"):
        return "running"
    return "ready" if _unsym_inputs_missing(opt_folder_path) is None else "unavailable"


def _unsym_inputs_missing(opt_folder_path):
    """Why the ISYM=0 check cannot be set up for this optimisation, or None."""
    poscar_opt = opt_folder_path / "POSCAR.Opt"
    if not (poscar_opt.is_file() and poscar_opt.stat().st_size > 0):
        return (
            "Need a completed optimisation (POSCAR.Opt) to run the unsymmetrised "
            f"check; none found in {opt_folder_path}."
        )
    for name in ("INCAR", "KPOINTS", "POTCAR"):
        if not (opt_folder_path / name).is_file():
            return f"Cannot set up check: {name} missing from {opt_folder_path}."
    return None


def unsym_results(opt_folder_path):
    """Raw and symmetrised forces from a finished ISYM=0 check, or None.

    ``{"max_force", "drift"}`` are the raw (unsymmetrised) values from the check;
    ``"sym_drift"`` the optimisation's own (symmetrised) drift, for comparison.
    Any of them may be None when the OUTCAR does not report it.
    """
    opt_folder_path = Path(opt_folder_path)
    check_outcar = opt_folder_path / UNSYM_DIR_NAME / "OUTCAR"
    if not check_outcar.is_file() or vp.check_complete(check_outcar) == -1:
        return None
    max_force, drift = vp.read_outcar_max_force(check_outcar)
    sym_drift = None
    sym_outcar = _outcar_for_diagnostics(opt_folder_path)
    if sym_outcar is not None:
        _, sym_drift = vp.read_outcar_max_force(sym_outcar)
    return {"max_force": max_force, "drift": drift, "sym_drift": sym_drift}


def unsym_force_check(opt_folder_path, resources=hpc.JobResources(12, "1-0", 1)):
    """Run (and later read) an ISYM=0 static point to get the *raw* force drift.

    VASP symmetrises the forces whenever ISYM > 0 (its default), so the drift in
    :func:`relaxation_sanity_check` is symmetry-constrained and can look
    artificially small in a high-symmetry cell - hiding FFT-grid / precision
    noise. There is no unsymmetrised drift in a symmetrised run's output, so this
    submits one static single point on the relaxed structure with symmetry turned
    off (ISYM=0, IBRION=-1, NSW=0) in an ``unsym_check`` subfolder.

    Two-step, like the convergence resume: the first call sets up and submits the
    job; call it again once the job has finished and it reads the raw maximum
    force and drift from that run's OUTCAR (and shows the symmetrised drift beside
    it for comparison). A raw drift much larger than the symmetrised one points to
    numerical noise - raise PREC/ENCUT or set ADDGRID. Where it got to is
    :func:`unsym_check_state`.
    """
    opt_folder_path = Path(opt_folder_path)
    check_dir = opt_folder_path / UNSYM_DIR_NAME
    state = unsym_check_state(opt_folder_path)

    # --- completed run present: report the raw (unsymmetrised) values ---
    if state == "done":
        res = unsym_results(opt_folder_path)
        print("\n--- Unsymmetrised force / drift (ISYM=0 static) ---")
        print(f"Folder            : {check_dir}")
        if res["max_force"] is not None:
            print(f"Max force (raw)   : {res['max_force']:.4f} eV/Ang")
        if res["drift"] is not None:
            print(f"Net drift (raw)   : {res['drift']:.4f} eV/Ang")
        if res["sym_drift"] is not None:
            print(f"Symmetrised drift : {res['sym_drift']:.4f} eV/Ang (optimisation)")
        print(
            "A raw drift much larger than the symmetrised one indicates FFT-grid "
            "/ precision noise - raise PREC/ENCUT or set ADDGRID = .TRUE."
        )
        print("")
        return

    # --- submitted but not finished: don't resubmit ---
    if state == "running":
        print(
            f"An unsymmetrised check is already submitted in {check_dir} but has "
            "not finished. Re-run this option once the job completes to read the "
            "raw force and drift."
        )
        return

    # --- otherwise set up + submit the ISYM=0 static single point ---
    submit_unsym_check(opt_folder_path, resources)


def submit_unsym_check(opt_folder_path, resources=hpc.JobResources(12, "1-0", 1)):
    """Set up and submit the ISYM=0 static point of :func:`unsym_force_check`.

    Returns True when the job was queued, False otherwise (reported).
    """
    opt_folder_path = Path(opt_folder_path)
    missing = _unsym_inputs_missing(opt_folder_path)
    if missing is not None:
        print(missing)
        return False
    check_dir = opt_folder_path / UNSYM_DIR_NAME
    poscar_opt = opt_folder_path / "POSCAR.Opt"

    os.makedirs(check_dir, exist_ok=True)
    shutil.copy(poscar_opt, check_dir / "POSCAR")
    shutil.copy(opt_folder_path / "KPOINTS", check_dir / "KPOINTS")
    shutil.copy(opt_folder_path / "POTCAR", check_dir / "POTCAR")

    # static single point with symmetry OFF. incar_change only replaces existing
    # tags, and ISYM is usually absent (commented out), so write the INCAR from
    # the parsed dict to guarantee ISYM=0 is added.
    resources = hpc.resolve_resources_for_poscar(resources, check_dir / "POSCAR")
    incar = vp.parse_incar(opt_folder_path / "INCAR")
    incar["ISYM"] = 0  # no symmetrisation -> raw forces / drift
    incar["IBRION"] = -1  # static: do not move the ions
    incar["NSW"] = 0
    incar["NCORE"] = hpc.compute_ncore(resources.cores, resources.nodes)
    incar.pop("NPAR", None)  # VASP honours only one of NCORE/NPAR
    with open(check_dir / "INCAR", "w") as handle:
        for key, value in incar.items():
            handle.write(f"{key}={vp.format_incar_value(value)}\n")

    # driver + job script (a single static run in place; leaves OUTCAR here)
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    shutil.copy(python_template_dir / "run_single.py", check_dir)
    sub_job_path = check_dir / _UNSYM_SCRIPT
    script_contents = hpc.write_job_script(
        "run_single.py",
        "VASP_unsym",
        resources.cores,
        resources.time,
        resources.nodes,
    )
    with open(sub_job_path, "w") as jobscript:
        jobscript.write(script_contents)

    print(
        "Set up an ISYM=0 static single point on the relaxed structure. "
        "Re-run this option after the job finishes to read the raw (unsymmetrised) "
        "max force and drift."
    )
    # recorded, so a queued check (no OUTCAR yet) is not submitted a second time
    submitted = hpc.submit_job(sub_job_path)
    submission.record_submission(sub_job_path, submitted)
    return bool(submitted)


def latest_contcar(opt_folder_path):
    """The most recent non-empty CONTCAR of an optimisation, or None.

    From the last restart cycle (Opt-NNN) that has one, else the folder's own.
    """
    opt_folder_path = Path(opt_folder_path)
    for cycle in reversed(_opt_cycles(opt_folder_path)):
        contcar = cycle / "CONTCAR"
        if contcar.is_file() and contcar.stat().st_size > 0:
            return contcar
    candidate = opt_folder_path / "CONTCAR"
    if candidate.is_file() and candidate.stat().st_size > 0:
        return candidate
    return None


def restart_optimisation(opt_folder_path, resources=hpc.JobResources(12, "1-0", 1)):
    """Continue a stalled/killed optimisation from its latest geometry.

    Unlike :func:`reopt_setup` (which starts a fresh relaxation from a completed
    ``POSCAR.Opt`` with new INCAR settings), this recovers an optimisation that
    stopped without finishing - a walltime or out-of-memory kill. It seeds a new
    optimisation folder (next label, e.g. ``1A_...``) with the most recent
    ``CONTCAR`` as its POSCAR and the same INCAR/KPOINTS/POTCAR, then resubmits.

    Works for both crystal optimisations (``<label>_structure_optimisation``) and
    gas-phase conformers (``Gas_mols/1_<mol>_optimisation``): the new folder keeps
    this folder's stem, so a gas restart preserves the molecule name and is
    labelled independently of the other molecules under ``Gas_mols``.

    Returns the new optimisation folder when the restart was set up (and
    submitted, or the submission refused - recorded either way), else None.
    """
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    opt_folder_path = Path(opt_folder_path)

    # most recent CONTCAR from the restart cycles (falls back to the folder's own)
    contcar = latest_contcar(opt_folder_path)
    if contcar is None:
        print(
            f"No non-empty CONTCAR found under {opt_folder_path}; there is no "
            "partial geometry to restart from. Set up a fresh optimisation "
            "instead."
        )
        return None

    # required shared inputs must be present to continue
    for name in ("INCAR", "KPOINTS", "POTCAR"):
        if not (opt_folder_path / name).is_file():
            print(f"Cannot restart: {name} missing from {opt_folder_path}.")
            return None

    # build a new, higher-labelled optimisation folder alongside this one.
    # Optimisation folders are named "<label>_<stem>_optimisation": the stem is
    # "structure" for a crystal, but for a gas-phase conformer it is the molecule
    # name (Gas_mols/1_<mol>_optimisation), and several different molecules share
    # the Gas_mols parent. Preserve this folder's own stem and only look at
    # siblings with the SAME stem when picking the next label, so a gas restart
    # keeps the molecule name and does not collide with other molecules.
    parent_folder = opt_folder_path.parent
    stem_match = re.match(
        r"^(\d+[A-Za-z]?)_(.+)_optimisation$", opt_folder_path.name
    )
    stem = stem_match.group(2) if stem_match else "structure"
    stem_pattern = re.compile(rf"^(\d+[A-Za-z]?)_{re.escape(stem)}_optimisation$")
    labels = [
        fv.extract_label(d)
        for d in fv.find_opt_dirs(parent_folder)
        if stem_pattern.match(d.name) and fv.extract_label(d) is not None
    ]
    new_label = fv.increment_label(fv.max_label(labels)) if labels else "1A"
    new_folder = parent_folder / f"{new_label}_{stem}_optimisation"
    os.makedirs(new_folder, exist_ok=True)

    # seed the continuation: latest geometry as POSCAR, same INCAR/KPOINTS/POTCAR
    new_poscar_path = new_folder / "POSCAR"
    shutil.copy(contcar, new_poscar_path)
    for name in ("INCAR", "KPOINTS", "POTCAR"):
        shutil.copy(opt_folder_path / name, new_folder / name)

    resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)

    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, new_folder)

    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION RESTART")
        print(
            f"Restarting from {contcar.parent.name}/CONTCAR "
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
        # recorded like a fresh optimisation's, so the batch steps can tell the
        # queued restart from one that was never submitted
        _record_opt_submission(new_folder, hpc.submit_job(sub_job_path))
        return new_folder
    print("OVERLAPPING ATOMS IN CONTCAR, RESTART WILL NOT CONTINUE.")
    print("CLEANING UP DIRECTORY.")
    shutil.rmtree(new_folder)
    return None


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
        # submit job, and record it so a batch re-run does not queue it twice
        _record_opt_submission(opt_folder_path, hpc.submit_job(sub_job_path))
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)
