import os
from pathlib import Path

## internal functions
# every question goes through ask(): Esc raises Cancelled, which the
# `with cancellable():` around each menu's options turns into "back to this
# menu"; Ctrl+C raises Quit, which leaves the program from any depth (see
# main()). Options ask all their questions before changing anything.
from gogophono.io_menu.prompts import (
    ask,
    pause,
    clear_screen,
    menu_title,
    section,
    item,
    register,
    menu_choice,
    cancellable,
    undo_created,
    on_cancel,
    register_global_key,
)
from gogophono.tools.vasp_parse import check_incar, check_poscar, check_k_points
from gogophono.tools.common_file_conversion import (
    conversion,
    cif_convert,
    cif_missing_hydrogens,
    warn_missing_hydrogens,
    setup_gas_confs,
    batch_confs,
    tidy_cifs,
)
from gogophono.io_menu.file_validation import (
    get_file_path,
    validate_file,
    validate_conv_dir,
    validate_opt_dir,
    find_opt_dirs,
    find_opt_final,
)
from gogophono.convergence.conv_process import (
    conv_setup,
    process_conv,
    get_conv_val,
    plot_convergence,
    resume_convergence,
    export_convergence_summary,
    CONV_SCRIPT_NAME,
)
from gogophono.convergence import conv_points
from gogophono.optimisation.opt_process import (
    opt_setup,
    reopt_setup,
    check_opt_results,
    relaxation_sanity_check,
    unsym_force_check,
    unsym_check_state,
    restart_optimisation,
    plot_ionic_trajectory,
)
from gogophono.phonopy_calcs.phonopy_process import (
    phonopy_setup,
    reduce_to_primitive,
    phonopy_forces_submit,
    phonopy_forces_resubmit,
    phonopy_force_sets,
    phonopy_force_constants,
    phonopy_band_plot,
    phonopy_dos_plot,
    phonopy_pdos_plot,
    phonopy_band_dos_plot,
    phonopy_thermal_properties,
    plot_lattice_free_energy,
    compare_polymorph_free_energies,
    phonopy_irreps,
    report_band_gap,
    phonopy_born_submit,
    phonopy_born_generate,
    phonopy_pop_frequency,
    phonopy_qha_setup,
    phonopy_qha_phonons,
    phonopy_qha_process,
    phonopy_stability_check,
    follow_soft_mode,
    report_qha_results,
    phonopy_gruneisen,
    PHON_DIR_NAME,
    PHON3PY_DIR_NAME,
    SOFT_MODE_AMPLITUDE,
)
from gogophono.phono3py_calcs.phono3py_process import (
    harmonic_dim,
    report_harmonic_inheritance,
    phono3py_setup,
    phono3py_forces_submit,
    phono3py_forces_resubmit,
    phono3py_force_sets,
    phono3py_inherit_fc2,
    phono3py_force_constants,
    phono3py_kappa_submit,
    phono3py_kappa_collect,
    phono3py_kappa_export,
    phono3py_kaccum,
    phono3py_inherit_born,
    check_harmonic_stability,
    kappa_sweep_meshes,
    sweep_sizes,
    DEFAULT_KAPPA_TOLERANCE_PCT,
)
from gogophono.phonopy_calcs.phonopy_process import (
    born_status,
    working_folder_opt_path,
    describe_force_runs,
    force_run_report,
    force_scripts,
    _phon_folder,
    PHON_FORCES_SUB_STEM,
)
from gogophono.phono3py_calcs.phono3py_process import (
    _phon3_folder,
    PHON3_FORCES_SUB_STEM,
)
import gogophono.workflow.workflow as workflow
from gogophono.io_menu.hpc_scripts import prompt_job_resources
import gogophono.io_menu.hpc_scripts as hpc

# asked whenever a soft mode is followed (single structure or batch)
INHERIT_CONVERGENCE_PROMPT = (
    "Reuse the original's converged ENCUT and k-point spacing for the distorted "
    "structure, skipping its convergence test? Fine for a small distortion; say no "
    "if it could change the electronic character (a gap opening or closing) or "
    "the magnetic order. (y/n): "
)
from gogophono.io_menu.config import (
    load_workflow_config,
    ensure_user_templates,
    ensure_user_workflow_config,
    get_config,
)
from gogophono.io_menu import config_tools
from gogophono.tools import potcar_select
from gogophono.io_menu import output
from gogophono.io_menu import mode
from gogophono.io_menu import magnetism
from gogophono.io_menu import accuracy
from gogophono.io_menu import defaults
from gogophono.workflow import status_report
from gogophono.tensors import electrical
from gogophono.transport import amset_runs, zt, zt_menu
from gogophono.tools import lattice_energy
from gogophono.tools import housekeeping
from gogophono.tools import struct_inspect
from gogophono.tools import symmetry
from gogophono.convergence import magnetic_screen
from gogophono.tools.mode_detect import recommend_mode

# Terminal verbosity: the default lives in gogophono.io_menu.defaults; applying it here
# propagates to every module that prints through gogophono.io_menu.output.say().
silent = defaults.SILENT
output.set_silent(silent)

# Operation mode setting ('auto' / 'mol' molecular crystal / 'mat' material): the
# default lives in gogophono.io_menu.defaults; applying it here (and on swap)
# propagates to every module that reads gogophono.io_menu.mode.get_struct_mode().
# On 'auto' the effective mol/mat mode is re-detected from each structure just
# before its INCAR is written (see gogophono.tools.mode_detect.resolve_auto_mode).
struct_mode = defaults.STRUCT_MODE
mode.set_mode_setting(struct_mode)

# Magnetism treatment for generated INCARs ('auto'/'off'/'on'): applying the
# default here (and on change) propagates to gogophono.tools.vasp_parse.write_incar.
magnetism.set_magnetism(defaults.MAGNETISM)

# Which of VASP's recommended potential tables new POTCARs use ('standard' /
# 'gw' / 'high'): applying the default here (and on change) propagates to
# gogophono.tools.vasp_parse.create_potcar.
accuracy.set_accuracy(defaults.POTCAR_ACCURACY)

# Cell every structure is standardised to before its first calculation, and
# the symmetry tolerance (structure.yaml files override both per structure).
symmetry.set_cell(defaults.STANDARD_CELL)
symmetry.set_symprec(defaults.SYMPREC)
# automatic DFT+U, and the magnetic order screen before optimisation
symmetry.set_hubbard(defaults.HUBBARD_U)
magnetic_screen.set_enabled(defaults.MAGNETIC_SCREEN)
magnetic_screen.set_limits(defaults.SCREEN_MAX_CANDIDATES, defaults.SCREEN_MAX_CELL_FACTOR)

# ensure yaml file and VASP input templates are present in ~/.config - copy any
# that are missing (never overwrites the user's edited copies)
load_workflow_config()
ensure_user_templates()


# prompt for optional INCAR tag/value replacements (shared by re-optimisation
# flows). Returns (tags, values) as parallel lists, or (None, None) if declined.
def prompt_incar_changes():
    if not get_confirm("Change INCAR parameter? (y/n): "):
        return None, None
    tags = [
        tag.strip()
        for tag in ask(
            "Type replacement parameter keys from INCAR (e.g. ISIF or IVDW) separated by commas: "
        )
        .upper()
        .split(",")
    ]
    values = [
        value.strip()
        for value in ask(
            "Type new values for INCAR parameters (e.g. number or .TRUE.) separated by commas: "
        ).split(",")
    ]
    return tags, values


# prompt for a directory path and validate it exists; returns the Path or None
def get_valid_dir(prompt_str):
    path = get_file_path(prompt_str)
    if os.path.isdir(path):
        return path
    print(f"Directory does not exist: {path}")
    return None


# checking that a float has been entered
def get_float(prompt="Enter a float value: "):
    while True:
        try:
            return float(ask(prompt))
        except ValueError:
            print("Invalid input. Please enter a valid number.")


# checking that a POSITIVE int has been entered. Used for every count where zero
# or a negative is meaningless - supercell multipliers, q-meshes, k-point grids,
# ENCUT, volume counts. A zero supercell multiplier in particular used to divide
# the k-mesh down by it and take out the whole program with a ZeroDivisionError.
def get_positive_int(prompt="Enter a positive int value: "):
    while True:
        try:
            value = int(ask(prompt))
        except ValueError:
            print("Invalid input. Please enter a valid number.")
            continue
        if value > 0:
            return value
        print("Invalid input. Please enter a number greater than zero.")


# the q-mesh for the imaginary-mode check. Blank (the default) lets each
# structure's mesh be picked from its cell and supercell, with borderline results
# re-sampled at double density automatically; one number gives NxNxN, three give
# an explicit mesh.
def get_stability_mesh():
    prompt = (
        "Sampling mesh - Enter for automatic (from the cell and supercell), "
        "N for NxNxN, or 'a b c': "
    )
    while True:
        parts = ask(prompt).replace("x", " ").split()
        if not parts:
            return None
        try:
            values = [int(p) for p in parts]
        except ValueError:
            print("Invalid input. Enter nothing, one number, or three numbers.")
            continue
        if len(values) not in (1, 3) or min(values) <= 0:
            print("Invalid input. Enter one or three numbers greater than zero.")
            continue
        return tuple(values * 3) if len(values) == 1 else tuple(values)


def _pick_numbered(count, prompt):
    """Ask which entries of a numbered list (1..count) to act on.

    Accepts "all", numbers and ranges such as "1,3" or "2-4", or a blank line
    for none; asks again on anything else. Returns 0-based indices, sorted.
    """
    while True:
        text = ask(prompt).strip().lower()
        if not text:
            return []
        if text == "all":
            return list(range(count))
        picked = set()
        try:
            for part in text.replace(" ", "").split(","):
                if not part:
                    continue
                if "-" in part:
                    lo, hi = (int(x) for x in part.split("-", 1))
                    picked.update(range(lo, hi + 1))
                else:
                    picked.add(int(part))
        except ValueError:
            print("Enter numbers from the list (e.g. 1,3 or 2-4), 'all', or a blank line.")
            continue
        if not picked or min(picked) < 1 or max(picked) > count:
            print(f"Numbers must be between 1 and {count}.")
            continue
        return sorted(i - 1 for i in picked)


# loop for user confirmation
def get_confirm(prompt, default=None):
    """y/n question. With ``default`` (True / False), Enter alone answers it."""
    while True:
        response = ask(prompt).strip().lower()
        if response == "y":
            return True
        elif response == "n":
            return False
        elif response == "" and default is not None:
            return default
        else:
            print("Invalid input. Please enter 'y' or 'n'.")


def _prompt_kappa_temperatures():
    """The temperature the kappa sweep is tabulated at, and every temperature
    the mesh must be converged at. The defaults are 300 K, plus both ends of
    the AMSET temperature grid (200 and 1000 K): kappa converges worst at the
    lowest temperature, and the zT map uses the whole range."""
    from gogophono.transport import amset_runs

    t0, t1, _ = amset_runs.PROD_GRID.temperatures
    answer = ask("Temperature for the convergence table (K) [300]: ").strip()
    try:
        temp = float(answer) if answer else 300.0
    except ValueError:
        print("Could not read that temperature - using 300 K.")
        temp = 300.0
    ends = f"{t0:g},{t1:g}"
    print(
        f"The mesh is also checked at {ends} K, the ends of the AMSET temperature "
        "grid: kappa converges worst at low temperature, and the zT map covers "
        "the whole range."
    )
    extra = ask(
        f"Other temperatures to check, comma-separated, or 'none' [{ends}]: "
    ).strip().lower()
    if not extra:
        extra = ends
    check_temps = [temp]
    if extra != "none":
        try:
            check_temps += [float(v) for v in extra.split(",") if v.strip()]
        except ValueError:
            print(f"Could not read those temperatures - checking {ends} K.")
            check_temps += [float(t0), float(t1)]
    return temp, sorted(set(check_temps))


def _cluster_ready():
    """True when this machine matches a system in workflow_config.yaml; if
    not, say so and how to add it, before an option does any work."""
    from gogophono.io_menu.config import get_config

    try:
        get_config()
    except RuntimeError as exc:
        print(f"ERROR: {exc}\nNothing was set up.")
        return False
    return True


def _prompt_electrical_properties():
    """Which Branch B calculations to submit: Enter takes every one but the
    HSE06 gap, which is costly and only asked for. None on a bad answer."""
    keys = [str(n) for n in range(1, len(electrical.PROPERTIES) + 1)]
    names = dict(zip(keys, electrical.PROPERTIES))
    print("Which calculations?  [Enter] all but the HSE06 gap")
    for key, prop in names.items():
        note = ""
        if prop not in electrical.DEFAULT_PROPERTIES:
            note = (
                "  (on request: on a large cell it can cost more than the rest "
                "together;\n      without it AMSET uses the bands unscissored)"
            )
        print(f"  {key} {electrical.PROPERTY_NAMES[prop]}{note}")
    picked = ask("Numbers (e.g. 1 3): ").replace(",", " ").split()
    if any(p not in names for p in picked):
        print(f"ERROR: choose from {', '.join(keys)}.")
        return None
    return (
        tuple(names[p] for p in dict.fromkeys(picked))
        or electrical.DEFAULT_PROPERTIES
    )


def _name_list(names):
    return ", ".join(names[:8]) + (" ..." if len(names) > 8 else "")


def _ask_branch_b_holds(parent_dir):
    """Before Branch B: ``(allow_unstable, allow_unchecked)``.

    Branch B waits for a structure's phonons to be shown stable (the missing
    stability checks are run first, see :func:`workflow.branch_b_holds`). Names
    the structures with imaginary modes, then those with no verdict yet, and
    asks for each group whether to include it (default no). No question for an
    empty group.
    """
    holds = workflow.branch_b_holds(parent_dir)
    unstable = [name for name, v in holds.items() if v == "unstable"]
    waiting = [name for name, v in holds.items() if v != "unstable"]
    allow_unstable = allow_unchecked = False
    if unstable:
        print(
            f"{len(unstable)} structure(s) have imaginary harmonic modes "
            f"({_name_list(unstable)}). phono3py stops them, so they would not reach "
            "zT; following their soft modes (Workflow 3 > 4) gives the "
            "structures to use instead."
        )
        allow_unstable = get_confirm(
            "Submit Branch B for them anyway? (y/N): ", default=False
        )
    if waiting:
        print(
            f"{len(waiting)} structure(s) have no phonon verdict yet "
            f"({_name_list(waiting)}): their phonons are not finished, or the "
            "stability check failed. Branch B waits for them, as a structure "
            "found unstable is replaced and its Branch B runs wasted."
        )
        allow_unchecked = get_confirm(
            "Submit Branch B for them anyway? (y/N): ", default=False
        )
    return allow_unstable, allow_unchecked


def _ask_retire_kappa(parent_dir):
    """Before rebuilding BORN files: list the structures due, and ask whether
    kappa results made with the old BORN should be moved aside so the sweep
    runs again (default yes). None when no rebuild is due."""
    from gogophono.phono3py_calcs import phono3py_process

    due = workflow.born_rebuilds_due(parent_dir)
    if not due:
        print(
            "No BORN file needs rebuilding: none differs from its converged "
            "dielectric mesh by more than the tolerance (or Branch B has not been "
            "collected yet - Workflow 6 > 2 makes that check)."
        )
        return None
    print(f"{len(due)} BORN file(s) to rebuild from the converged dielectric mesh:")
    for struct_dir, state in due[:10]:
        print(
            f"  {struct_dir.name}: epsilon_inf {100 * state['change']:.1f}% off on "
            f"the BORN run's mesh; rebuilt from {state['label']}"
        )
    if len(due) > 10:
        print(f"  ... and {len(due) - 10} more")
    with_kappa = [
        d.name for d, _ in due
        if phono3py_process.kappa_results_exist(find_opt_final(d))
    ]
    if not with_kappa:
        return True
    print(
        f"\n{len(with_kappa)} of them already have kappa results, whose NAC used "
        f"the old BORN ({', '.join(with_kappa[:6])}"
        + (" ..." if len(with_kappa) > 6 else "") + "). Moving them into an "
        "old_BORN_<time> folder (nothing is deleted) lets the RTA sweep run again "
        "with the new BORN."
    )
    return get_confirm("Move them aside? (Y/n): ", default=True)


def _ask_allow_partial(parent_dir, step, mode="rta"):
    """Before a batch collect step: name the structures whose runs have not all
    finished, and ask whether to collect them anyway (default no - they are
    held back and listed). True when they should be included."""
    unfinished = workflow.unfinished_collects(parent_dir, step, mode)
    if not unfinished:
        return False
    print(
        f"{len(unfinished)} structure(s) have runs that have not all finished "
        "(queued, running, or stopped part way):"
    )
    for name, detail in unfinished[:10]:
        print(f"  {name}: {detail}")
    if len(unfinished) > 10:
        print(f"  ... and {len(unfinished) - 10} more")
    print(
        "Collecting them now judges them on the finished runs only, and the "
        "next stage would build on that. Without them, they are held back and "
        "the progress report (Workflow p) says when to collect them."
    )
    return get_confirm(
        "Collect these from their finished runs anyway? (y/N): ", default=False
    )


def prompt_born_method():
    """Ask how the dielectric/Born-charge run is computed; Enter means auto.

    Auto picks DFPT (LEPSILON) unless the INCAR uses a hybrid functional, where
    VASP's DFPT is unsupported and finite field (LCALCEPS) is used instead (see
    phonopy_process.born_auto_method). The forced choices are for overrides.
    """
    choices = {"": "auto", "a": "auto", "d": "lepsilon", "f": "lcalceps"}
    while True:
        response = ask(
            "Method - [a]uto, [d] LEPSILON, [f] LCALCEPS (Enter = auto): "
        ).strip().lower()
        if response in choices:
            return choices[response]
        print("Invalid input. Please enter 'a', 'd' or 'f'.")


def check_mode_recommendation(struct_path):
    """Report the mol/mat mode recommended for ``struct_path`` (a preview only).

    The recommendation is based on bonding dimensionality (molecular 0-D units
    => 'mol', extended network => 'mat'). With the setting on 'auto' the workflow
    already applies this automatically when each calculation is submitted, so
    this just shows what will be chosen; when a mode is pinned manually and
    disagrees, it flags the mismatch. It no longer changes any state itself.
    """
    recommended, reason = recommend_mode(struct_path)
    if recommended is None:
        # analysis could not classify it - stay silent-but-informative
        print(f"Mode auto-detect: {reason}.")
        return
    setting = mode.get_mode_setting()
    print(f"\nMode auto-detect: {reason}.")
    print(
        f"This structure looks like '{recommended}' "
        f"({mode.MODE_NAMES[recommended]})."
    )
    if setting == "auto":
        print(
            "Mode is on 'auto', so this is applied automatically when a "
            "calculation is submitted."
        )
    elif setting == recommended:
        print(f"Your pinned '{setting}' mode already matches.")
    else:
        print(
            f"WARNING: you have pinned '{setting}' ({mode.MODE_NAMES[setting]}) "
            "mode, which DISAGREES with this. Switch to 'auto' (or the "
            "recommended mode) to avoid wrong INCAR defaults."
        )


####### convergence menu function ######
def convergence_menu():
    # start from the central defaults; the menu can override them per run
    safe_mode = defaults.SAFE_MODE
    threshold_k = defaults.THRESHOLD_K
    threshold_cut = defaults.THRESHOLD_CUT

    while True:
        clear_screen()
        menu_title("Convergence Menu")
        section("Calculation")
        item("1. Set up convergence calculation")
        item("2. Check convergence reached")
        section("Thresholds")
        item(f"3. Activate / deactivate safe mode (currently {safe_mode})")
        item("4. Change k-points threshold")
        item("5. Change planewave cutoff threshold")
        section("Results & recovery")
        item("6. Plot convergence curves")
        item("7. Resume / resubmit an incomplete convergence test")
        item("8. Export chosen convergence parameters (CSV)")
        item("\nq. Return to main menu \n")
        # print values for cutoffs for reference
        print(f"k-points threshold = {threshold_k} kbar")
        print(f"Planewave cutoff = {threshold_cut} meV per atom\n")
        choice = menu_choice("\nChoose a convergence option: ")

        with cancellable():
            match choice:
                case "1":
                    struct_path = get_file_path("POSCAR or CIF for convergence calc")
                    if not validate_file(struct_path, silent=False):
                        print("Input structure does not exist.")
                        pause()
                        continue
                    # a CIF is converted to a POSCAR first; a POSCAR is used
                    # as-is. The hydrogen question is asked now, with the rest,
                    # so cancelling at any question leaves nothing written.
                    is_cif = struct_path.suffix.lower() in (".cif", ".mcif")
                    add_h = False
                    if is_cif and cif_missing_hydrogens(struct_path):
                        warn_missing_hydrogens(struct_path)
                        add_h = get_confirm("Add hydrogens programmatically now? (y/n): ")
                    # flag whether this structure looks molecular or extended
                    # before its INCARs are written (a preview; reads only)
                    check_mode_recommendation(struct_path)
                    _convergence_walltime_note()
                    resources = prompt_job_resources()
                    # the structure is symmetrised before anything is run
                    # (a CIF on conversion, a POSCAR by conv_setup)
                    try:
                        if is_cif:
                            print("CIF provided - converting to POSCAR.")
                            poscar_path = cif_convert(
                                struct_path, add_hydrogens=add_h, standardise=True
                            )
                        else:
                            poscar_path = struct_path
                        if poscar_path and validate_file(poscar_path, silent=False):
                            conv_setup(poscar_path, resources)
                        else:
                            print("Could not obtain a valid POSCAR from the CIF.")
                    except symmetry.SymmetryError as exc:
                        print(f"ERROR: could not standardise the structure: {exc}")
                    pause()

                case "2":
                    poscar_path = get_file_path("POSCAR for convergence calc")
                    if validate_file(poscar_path, silent=False):
                        conv_csv_path = get_file_path("csv containing convergence data")
                        if validate_file(conv_csv_path, silent=False):
                            process_conv(
                                poscar_path,
                                conv_csv_path,
                                threshold_k,
                                threshold_cut,
                                safe_mode,
                            )
                        else:
                            print("csv path does not exist.")
                    else:
                        print("POSCAR does not exist.")
                    pause()

                case "3":
                    if safe_mode:
                        safe_mode = False
                        print("Safe mode disabled. First converged value will be used.")
                    else:
                        safe_mode = True
                        print(
                            "Safe mode enabled. All subsequent values must be converged for parameters to be chosen."
                        )
                case "4":
                    threshold_k = get_float(
                        "Enter a new value for k-points cutoff (kbar): "
                    )
                case "5":
                    threshold_cut = get_float(
                        "Enter a new value for planewaves cutoff (meV/atom): "
                    )
                case "6":
                    conv_dir = get_valid_dir("Convergence test folder")
                    if conv_dir is None:
                        pause()
                        continue
                    plot_convergence(conv_dir, threshold_k, threshold_cut)
                    pause()
                case "7":
                    conv_dir = get_valid_dir("Convergence test folder")
                    if conv_dir is None:
                        pause()
                        continue
                    text, done, total = status_report.convergence_status(conv_dir)
                    if total is not None and done >= total:
                        print(f"Convergence status: {text} - nothing to resubmit.")
                        pause()
                        continue
                    queue = hpc.queued_jobs()
                    in_queue = hpc.jobs_in(conv_dir, queue)
                    if in_queue:
                        print(
                            f"Still in the queue (job {', '.join(in_queue)}) - "
                            "not resubmitted. Cancel it first (scancel) to "
                            "resubmit."
                        )
                        pause()
                        continue
                    resources = None
                    if not (Path(conv_dir) / CONV_SCRIPT_NAME).is_file():
                        print("No job script here yet - it is set up again.")
                        _convergence_walltime_note()
                        resources = prompt_job_resources()
                    else:
                        _convergence_walltime_note([conv_dir])
                        resources = _ask_rewrite_job_scripts(
                            [Path(conv_dir) / CONV_SCRIPT_NAME], "convergence"
                        )
                    resume_convergence(conv_dir, resources, queue)
                    pause()
                case "8":
                    conv_dir = get_valid_dir("Convergence test folder")
                    if conv_dir is None:
                        pause()
                        continue
                    export_convergence_summary(conv_dir)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in convergence menu.")
                    pause()


def optimisation_diagnostics_menu():
    # folder-based quality checks on a completed optimisation. The optimised
    # folder is chosen once on entry; every check runs against it.
    opt_path = get_valid_dir("Optimised calculation folder to diagnose")
    if opt_path is None:
        pause()
        return
    while True:
        clear_screen()
        menu_title("Optimisation: Diagnostics")
        item("1. Relaxation sanity check")
        item("2. Unsymmetrised force / drift check (ISYM=0 static)")
        item("3. Plot ionic convergence trajectory")
        item("\nq. Back to optimisation menu")
        print(f"\nOptimised folder = {opt_path}")

        choice = menu_choice("\nChoose a diagnostic: ")

        with cancellable():
            match choice:
                case "1":
                    relaxation_sanity_check(opt_path)
                    pause()
                case "2":
                    # this is a two-step check: submit an ISYM=0 static run, then read
                    # its raw drift once it finishes. Only prompt for job resources on
                    # the submit step - once submitted we are either reading results
                    # or waiting (a queued check has no OUTCAR yet), so no submission
                    # is needed.
                    if unsym_check_state(opt_path) == "ready":
                        resources = prompt_job_resources()
                        unsym_force_check(opt_path, resources)
                    else:
                        unsym_force_check(opt_path)
                    pause()
                case "3":
                    plot_ionic_trajectory(opt_path)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in diagnostics menu.")
                    pause()


####### optimisation menu function ######
def optimisation_menu():
    # default path is where program is started for now
    convergence_path = Path("./0_convergence_test")
    conv_values = [0, 0, 0, 0]
    conv_loaded = False
    conv_existing = False
    override = False

    while True:
        clear_screen()
        if validate_conv_dir(convergence_path):
            if not override:
                # find convergence values from prior calc
                conv_values = get_conv_val(convergence_path)
                conv_loaded = True
                conv_existing = True
        else:
            conv_existing = False
            if override:
                conv_loaded = True

        menu_title("Optimisation Menu")
        section("Run")
        item("1. Update path to converged calculation folder")
        item("2. Set up optimisation calculation")
        item("3. Check optimisation calculation results")
        section("Override converged values (risky)")
        item("4. Override k-points choice")
        item("5. Override planewave cutoff")
        section("Fix / re-run")
        item("6. Reoptimise with new parameters")
        item("7. Restart a stalled optimisation (continue from CONTCAR)")
        item("8. Diagnostics (sanity check / unsymmetrised drift / trajectory)")
        item("\nq. Return to main menu \n")

        if conv_loaded:
            # print values for cutoffs for reference
            print(f"Default convergence path = {convergence_path}")
            print(
                f"Current k_points = {conv_values[0]}, {conv_values[1]}, {conv_values[2]}"
            )
            print(f"Current planewave cutoff (eV) {conv_values[3]}\n")
        else:
            print(f"\nNO CONVERGENCE DATA FOUND IN SELECTED PATH {convergence_path}")
            print("PLEASE SELECT A FOLDER CONTAINING A COMPLETED CONVERGENCE TEST.")

        choice = menu_choice("\nChoose an optimisation option: ")

        with cancellable():
            match choice:
                # choose path to read converged files
                case "1":
                    convergence_path = get_file_path("Converged calculation folder")
                    if validate_conv_dir(convergence_path, silent=False):
                        print("New converged calculation folder selected.")
                        override = False
                    else:
                        print(
                            "Error with converged calculation folder. Please check your results."
                        )
                    pause()
                # setup optimisation
                case "2":
                    # flag to go ahead with calculation or not
                    confirm = False
                    # if values have been overridden - make new files with user inputs
                    if override:
                        print("Override of converged k-point and encut values detected.")
                        print(
                            "Would you like to skip convergence and use your own input values? (RISKY)"
                        )
                        # ask for confirmation first
                        if get_confirm("Do you want to continue? (y/n): "):
                            print("Running with user values.")
                            confirm = True
                        else:
                            print("Optimisation cancelled.")
                            confirm = False
                    # if no override - use values from converged calcs
                    else:
                        if validate_conv_dir(convergence_path, silent=False):
                            print("Valid convergence folder found. Continuing.")
                            confirm = True
                    # will only go ahead if confirmation given
                    if confirm:
                        # with no convergence folder to copy from, the user
                        # supplies the POSCAR - asked here, before the
                        # optimisation folder is made, so cancelling leaves
                        # nothing behind
                        poscar_path = None
                        if override and not conv_existing:
                            print(
                                "User inputs chosen, a POSCAR is needed for atom "
                                "positions."
                            )
                            poscar_path = get_file_path("POSCAR for optimisation calc")
                        resources = prompt_job_resources()
                        if _standardised(poscar_path):
                            opt_setup(
                                convergence_path,
                                conv_values,
                                override,
                                conv_existing,
                                resources,
                                poscar_path=poscar_path,
                            )
                    else:
                        print("OPTIMISATION CANCELLED - NO INPUT DATA AVAILABLE")
                    pause()
                case "3":
                    # optimisation folders sit alongside the convergence folder;
                    # auto-detect the latest one (highest label) to check.
                    parent_folder = Path(convergence_path).parent
                    if not find_opt_dirs(parent_folder):
                        print(
                            f"No optimisation folders found in {parent_folder}. "
                            "Set up an optimisation calculation first (option 2)."
                        )
                    else:
                        opt_path = find_opt_final(parent_folder)
                        if validate_opt_dir(opt_path, silent=False):
                            check_opt_results(opt_path)
                        else:
                            print(
                                "Error with optimised calculation folder. Please check your results."
                            )
                    pause()
                case "4":
                    kx = get_positive_int("Enter a new number for kx points: ")
                    ky = get_positive_int("Enter a new number for ky points: ")
                    kz = get_positive_int("Enter a new number for kz points: ")
                    conv_values[0:3] = [kx, ky, kz]
                    override = True
                    ## function to edit kpoints file
                case "5":
                    conv_values[3] = get_float(
                        "Enter a new value for planewave cutoff (eV): "
                    )
                    override = True
                case "6":
                    incar_tag_change, incar_value_change = prompt_incar_changes()
                    opt_path = get_file_path("Optimised calculation folder")
                    if validate_opt_dir(opt_path, silent=False):
                        print("Optimised calculation folder selected.")
                        resources = prompt_job_resources()
                        reopt_setup(
                            opt_path,
                            incar_tag_change,
                            incar_value_change,
                            resources,
                        )
                    else:
                        print(
                            "Error with optimised calculation folder. Please check your results."
                        )
                    pause()
                case "7":
                    opt_path = get_valid_dir("Optimisation folder to continue")
                    if opt_path is None:
                        pause()
                        continue
                    resources = prompt_job_resources()
                    restart_optimisation(opt_path, resources)
                    pause()
                case "8":
                    optimisation_diagnostics_menu()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in optimisation menu.")
                    pause()


# phonopy-qha fits an equation of state through the E-V points, which needs a
# handful of distinct volumes to be meaningful; below this it either fails or
# returns a fit worth nothing. Checked at the menu so the jobs are never queued.
QHA_MIN_VOLUMES = 5


def _linspace_strains(smin, smax, npts):
    """Evenly spaced volume strains (percent) from smin to smax over npts points.

    The endpoints are sorted, so entering them the other way round still gives
    volumes in increasing order (which is the order e-v.dat wants). Returns None
    if the range is degenerate or too few points were asked for - every volume
    would be the same cell, i.e. N identical calculations and no curve to fit.
    """
    if npts < QHA_MIN_VOLUMES:
        print(
            f"ERROR: {npts} volume(s) is too few - phonopy-qha needs at least "
            f"{QHA_MIN_VOLUMES} for a stable equation-of-state fit."
        )
        return None
    smin, smax = sorted((smin, smax))
    if smin == smax:
        print(
            "ERROR: the minimum and maximum strain are the same, so every "
            "volume would be an identical cell. Give a range (e.g. -5 to 5)."
        )
        return None
    if smin <= -100:
        print(
            f"ERROR: a volume strain of {smin}% collapses the cell to zero (or "
            "negative) volume. Strains must be greater than -100%."
        )
        return None
    step = (smax - smin) / (npts - 1)
    return [smin + step * i for i in range(npts)]


def _path_line(opt_path):
    """The 'which structure is this' line the stage menus print.

    Without an optimisation the menus pass a stand-in path inside the working
    folder (working_folder_opt_path), which does not exist - so name the
    working folder instead of a path the user cannot find.
    """
    if validate_opt_dir(opt_path):
        return f"Optimised calc path = {opt_path}"
    return f"Working folder = {Path(opt_path).parent} (no completed optimisation)"


def prompt_working_path(stage_folders):
    """Option 1 of the phonopy / phono3py / analysis menus: re-point the path.

    Accepts either a completed optimisation folder or any other directory. A
    plain directory becomes the working folder, with its latest completed
    optimisation picked up if it holds one. ``stage_folders`` names what the
    menu creates or reads there (for the message). Returns ``(last_opt_path,
    parent_folder)``, or None when the path is not a directory.
    """
    new_path = get_file_path("Optimised calculation folder, or a working folder")
    if validate_opt_dir(new_path, silent=False):
        print(f"New optimised calculation folder selected: {new_path}")
        return Path(new_path), Path(new_path).parent.resolve()
    if os.path.isdir(new_path):
        parent_folder = Path(new_path).resolve()
        found = find_opt_final(parent_folder)
        if validate_opt_dir(found):
            print(f"Working folder set. Optimisation found: {found}")
            return found, parent_folder
        print(
            f"Working folder set to {parent_folder}.\n"
            f"No completed optimisation in it - {stage_folders} will be "
            "created here."
        )
        return parent_folder, parent_folder
    print(f"Not a directory: {new_path}")
    return None


def phonopy_born_menu(opt_path, dry_run=False, back_to="phonopy menu"):
    # The Born effective charges / dielectric tensor and everything built on them
    # live together in their own sub-menu: they are only needed for polar or
    # insulating systems, and the POP frequency below is derived from them.
    # dry_run is inherited from the calling menu; back_to names it, since the
    # same sub-menu is reached from both the phonopy and phono3py menus.
    while True:
        clear_screen()
        menu_title("BORN / Dielectric Menu")
        item("1. Check band gap (are Born charges defined?)")
        item("2. Submit BORN/dielectric calculation")
        item("3. Generate BORN file")
        item("4. Compute POP frequency (for AMSET)")
        item(f"\nq. Back to {back_to}")
        if dry_run:
            print("\n[DRY RUN] option 2 will prepare inputs but NOT submit.")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose BORN option: ")

        with cancellable():
            match choice:
                case "1":
                    # the dielectric tensor and Born charges only exist for an
                    # insulator, so the gap decides whether options 2-4 are worth
                    # running at all - and which method option 2 should use
                    report_band_gap(opt_path)
                    pause()
                case "2":
                    # separate static run for the dielectric tensor and Born effective
                    # charges; auto picks the method from the INCAR's functional
                    method = prompt_born_method()
                    resources = prompt_job_resources()
                    phonopy_born_submit(opt_path, resources, dry_run, method)
                    pause()
                case "3":
                    # build the BORN file from the completed run (option 2); with
                    # FORCE_SETS already there, the POP frequency follows
                    born = phonopy_born_generate(opt_path)
                    if born is not None and (born.parent / "FORCE_SETS").is_file():
                        print("\nFORCE_SETS is there too: computing the POP frequency.")
                        if _ensure_spectroscopy():
                            phonopy_pop_frequency(opt_path)
                    pause()
                case "4":
                    # effective polar optical phonon frequency, averaged over the
                    # Gamma-point modes; needs FORCE_SETS and the BORN file
                    if _ensure_spectroscopy():
                        phonopy_pop_frequency(opt_path)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in BORN menu.")
                    pause()


def phonopy_qha_menu(opt_path, opt_exists, dry_run=False):
    # QHA is a multi-volume workflow, so it lives in its own sub-menu. The
    # relax-vs-static choice is made per system at stage 1; volume sampling is
    # prompted each time. dry_run is inherited from the phonopy menu.
    disp_values = [0, 0, 0]
    while True:
        clear_screen()
        menu_title("Quasi-Harmonic Approximation (QHA) Menu")
        item("1. Set up volumes & submit energy calcs")
        item("2. Set up & submit phonons for each volume")
        item("3. Process results & run QHA analysis")
        item("\nq. Back to phonopy menu")
        if dry_run:
            print("\n[DRY RUN] stages 1-2 will prepare inputs but NOT submit.")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose QHA option: ")

        with cancellable():
            match choice:
                case "1":
                    if not opt_exists:
                        print("An optimised calculation is required to set up QHA.")
                        pause()
                        continue
                    print("Set up QHA volumes:")
                    relax = get_confirm(
                        "Relax ions at each fixed volume (ISIF=4)? "
                        "y for low-symmetry/molecular, n for high-symmetry/static (y/n): "
                    )
                    smin = get_float("Enter minimum volume strain (%, e.g. -5): ")
                    smax = get_float("Enter maximum volume strain (%, e.g. 5): ")
                    npts = get_positive_int("Enter number of volumes (e.g. 11): ")
                    strains = _linspace_strains(smin, smax, npts)
                    if strains is None:
                        pause()
                        continue
                    resources = prompt_job_resources()
                    phonopy_qha_setup(opt_path, strains, relax, resources, dry_run)
                    pause()
                case "2":
                    na = get_positive_int("Enter value for supercell (a-axis): ")
                    nb = get_positive_int("Enter value for supercell (b-axis): ")
                    nc = get_positive_int("Enter value for supercell (c-axis): ")
                    disp_values = [na, nb, nc]
                    resources = prompt_job_resources()
                    phonopy_qha_phonons(opt_path, disp_values, resources, dry_run)
                    pause()
                case "3":
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    phonopy_qha_process(opt_path, (mesh, mesh, mesh))
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in QHA menu.")
                    pause()


def phonopy_force_menu(opt_path, opt_exists, dry_run=False):
    # The force-set pipeline (displacements -> force calcs -> force sets ->
    # force constants) is grouped into its own sub-menu so the top-level phonopy
    # menu stays short. Each step feeds the next. dry_run is inherited.
    disp_values = [0, 0, 0]
    while True:
        clear_screen()
        menu_title("Phonopy: Force generation")
        item("1. Create displaced supercells")
        item("2. Submit force calculations")
        item("3. Create force sets")
        item("4. Write force constants (FORCE_CONSTANTS + hdf5)")
        item("5. Resubmit unfinished force calculations (failed, stopped or never started)")
        item("\nq. Back to phonopy menu")
        if dry_run:
            print("\n[DRY RUN] job steps will prepare inputs but NOT submit.")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose force-generation option: ")

        with cancellable():
            match choice:
                case "1":
                    na = get_positive_int("Enter value for supercell (a-axis): ")
                    nb = get_positive_int("Enter value for supercell (b-axis): ")
                    nc = get_positive_int("Enter value for supercell (c-axis): ")
                    disp_values = [na, nb, nc]
                    # when there is no optimisation to inherit converged
                    # INCAR/KPOINTS from, optionally let the user supply them - but
                    # make the risk explicit and require confirmation
                    proceed = True
                    manual_params = None
                    poscar_path = None
                    if not opt_exists:
                        print(
                            "\n*** WARNING: no optimised calculation found in the "
                            "selected path. ***"
                        )
                        print(
                            "Building phonons from an unrelaxed structure with "
                            "manually entered, UN-CONVERGED ENCUT/KPOINTS gives "
                            "UNRELIABLE frequencies. Only continue if you understand "
                            "the risk."
                        )
                        if get_confirm(
                            "Enter ENCUT/KPOINTS manually and continue? (y/n): "
                        ):
                            encut = get_positive_int("Enter ENCUT (eV): ")
                            ka = get_positive_int("Enter unit-cell KPOINTS (a-axis): ")
                            kb = get_positive_int("Enter unit-cell KPOINTS (b-axis): ")
                            kc = get_positive_int("Enter unit-cell KPOINTS (c-axis): ")
                            manual_params = (encut, [ka, kb, kc])
                            print("Choose own POSCAR - risky if not optimised")
                            poscar_path = get_file_path("POSCAR for phonopy calc")
                        else:
                            print("Aborting displaced supercell creation.")
                            proceed = False
                    if proceed and _standardised(poscar_path):
                        phonopy_setup(
                            disp_values,
                            opt_path,
                            opt_exists,
                            manual_params,
                            poscar_path=poscar_path,
                        )
                    pause()
                case "2":
                    # one static VASP run per displacement (POSCAR-001..N), driven
                    # by a single job script
                    resources = prompt_job_resources()
                    phonopy_forces_submit(opt_path, resources, dry_run)
                    pause()
                case "3":
                    # collect disp-XXX/vasprun.xml forces into FORCE_SETS (the
                    # printed per-displacement drift forces are a symmetry check)
                    phonopy_force_sets(opt_path)
                    pause()
                case "4":
                    # build the real-space force constants from FORCE_SETS and write
                    # them in both the text and HDF5 formats phonopy / downstream
                    # tools read
                    phonopy_force_constants(opt_path)
                    pause()
                case "5":
                    # only the displacements without a finished run go back in
                    _resubmit_force_runs_here(_phon_folder(opt_path), "phonopy", dry_run)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in force-generation menu.")
                    pause()


def phonopy_checks_menu(opt_path):
    # Sanity checks on completed phonon data. Kept in its own sub-menu so more
    # checks can be added without crowding the main phonopy menu.
    while True:
        clear_screen()
        menu_title("Phonopy: Checks")
        item("1. Phonon stability check (imaginary modes)")
        item("2. Follow the soft mode (write a distorted structure)")
        item("\nq. Back to phonopy menu")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose a check: ")

        with cancellable():
            match choice:
                case "1":
                    # sample the frequencies on a mesh and flag any imaginary modes;
                    # needs FORCE_SETS from the force-generation steps
                    phonopy_stability_check(opt_path, get_stability_mesh())
                    pause()
                case "2":
                    # displace along the softest real imaginary mode and write the
                    # result as a new structure folder beside this one
                    exclude = get_confirm(
                        "Exclude this structure from later batch stages in favour of "
                        "the distorted one? It can be restored later. (y/n): "
                    )
                    inherit = get_confirm(INHERIT_CONVERGENCE_PROMPT)
                    new_poscar = follow_soft_mode(
                        opt_path, supersede=exclude, inherit_convergence=inherit
                    )
                    if new_poscar is not None:
                        inherited = (
                            new_poscar.parent / "0_convergence_test"
                            / "convergence_inherited.json"
                        ).is_file()
                        print(
                            "\nNext: run the new folder through "
                            + ("optimisation" if inherited else "convergence, optimisation")
                            + " and phonons as a new structure, then check its "
                            "stability again."
                        )
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in checks menu.")
                    pause()


def phonopy_menu():
    # dry-run mode prepares job inputs/scripts without submitting to the queue,
    # so a setup can be validated before committing HPC time
    dry_run = False
    # where the program was started, unless option 1 points somewhere else.
    # Without an optimisation to select, this working folder is what decides
    # where 2_phonopy_calcs lands - inside it (see working_folder_opt_path).
    parent_folder = Path("./").resolve()
    last_opt_path = find_opt_final(parent_folder)
    opt_exists = False
    ### function to find last optimised calc
    while True:
        clear_screen()
        # check if auto loaded path is correct
        if validate_opt_dir(last_opt_path):
            opt_path = last_opt_path
            opt_exists = True
        else:
            opt_path = working_folder_opt_path(parent_folder)
            opt_exists = False
        menu_title("Phonopy Menu")
        section("Setup")
        item("1. Update path (optimised calc folder, or a working folder)")
        item("2. Analyse symmetry / standardise cell")
        section("Harmonic phonons")
        item("3. Force generation (displacements -> force constants)")
        item("4. Checks (phonon stability / imaginary modes)")
        section("Optional extras")
        item("5. BORN / dielectric & POP frequency (optional - polar/insulating)")
        item("6. Quasi-harmonic approximation (QHA)")
        section("Settings")
        item(f"d. Toggle dry-run mode (currently {'ON' if dry_run else 'OFF'})")
        item("\nq. Return to main menu")

        if dry_run:
            print("\n[DRY RUN] job steps will prepare inputs but NOT submit.")

        if opt_exists:
            # print values for cutoffs for reference
            print(f"Default optimised calc path = {opt_path}")
        else:
            print(f"\nNO OPTIMISED STRUCTURE FOUND IN {parent_folder}")
            print(
                "Select a folder containing a completed optimisation (option 1), "
                f"or work from this folder without one - {PHON_DIR_NAME} is "
                "created inside it, and the force-generation step will warn "
                "before building phonons from an unrelaxed structure."
            )

        choice = menu_choice("\nChoose phonopy option: ")

        with cancellable():
            match choice:
                case "1":
                    # an optimisation, or any real directory as the working folder:
                    # the no-optimisation route builds phonons there
                    chosen = prompt_working_path("phonon folders")
                    if chosen:
                        last_opt_path, parent_folder = chosen
                    pause()
                case "2":
                    # without an optimisation (and no POSCAR placed yet) the
                    # structure is asked for before the phonopy folder is made
                    poscar_path = None
                    phon_poscar = Path(opt_path).parent / PHON_DIR_NAME / "POSCAR"
                    if not opt_exists and not phon_poscar.exists():
                        print("Choose own POSCAR - risky if not optimised")
                        poscar_path = get_file_path("POSCAR to reduce to primitive")
                    reduce_to_primitive(opt_path, opt_exists, poscar_path=poscar_path)
                    pause()
                case "3":
                    # displacements -> force calcs -> force sets -> force constants
                    phonopy_force_menu(opt_path, opt_exists, dry_run)
                case "4":
                    # sanity checks on the completed phonon data (stability, ...)
                    phonopy_checks_menu(opt_path)
                case "5":
                    # DFPT dielectric/Born-charge run, the BORN file built from it and
                    # the POP frequency derived from both (polar/insulating systems)
                    phonopy_born_menu(opt_path, dry_run)
                case "6":
                    phonopy_qha_menu(opt_path, opt_exists, dry_run)
                case "d":
                    dry_run = not dry_run
                    print(f"Dry-run mode {'ON' if dry_run else 'OFF'}.")
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in phonopy menu.")
                    pause()


def phono3py_force_menu(opt_path, dry_run=False):
    # The third-order pipeline (pair displacements -> force calcs -> FORCES_FC3
    # -> fc3.hdf5), with the harmonic fc2 taken over from the phonopy stage
    # rather than recomputed. Each step feeds the next; dry_run is inherited.
    while True:
        clear_screen()
        menu_title("Phono3py: Force generation")
        item("1. Create pair-displaced supercells (fc3)")
        item("2. Submit force calculations")
        item("3. Create force sets (FORCES_FC3)")
        item(f"4. Build fc2.hdf5 from the {PHON_DIR_NAME} force constants")
        item("5. Write third-order force constants (fc3.hdf5)")
        item("6. Resubmit unfinished force calculations (failed, stopped or never started)")
        item("\nq. Back to phono3py menu")
        if dry_run:
            print("\n[DRY RUN] job steps will prepare inputs but NOT submit.")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose force-generation option: ")

        with cancellable():
            match choice:
                case "1":
                    # imaginary harmonic modes are dropped from kappa by phono3py,
                    # so check first - before asking anything that would be wasted
                    # on a structure the user then decides not to continue with.
                    # The verdict is handed to the setup so it is not recomputed.
                    stable, stability = check_harmonic_stability(opt_path)
                    allow_unstable = False
                    if not stable:
                        allow_unstable = get_confirm(
                            "\nCreate the displacements anyway (e.g. a high-symmetry "
                            "phase studied on purpose)? (y/n): "
                        )
                        if not allow_unstable:
                            pause()
                            continue
                    # the fc3 supercell defaults to the harmonic one. Both orders
                    # then share a supercell, so the inherited fc2 matches without
                    # --dim-fc2; a smaller one is the usual reason to overrule it,
                    # since the pair displacement count grows steeply with size
                    harmonic = harmonic_dim(opt_path)
                    disp = None
                    if harmonic:
                        print(
                            f"Harmonic supercell was {harmonic[0]}x{harmonic[1]}x"
                            f"{harmonic[2]}."
                        )
                    if not harmonic or not get_confirm(
                        "Use the same supercell for the fc3 displacements? "
                        "n lets you enter a smaller one (y/n): "
                    ):
                        na = get_positive_int("Enter value for fc3 supercell (a-axis): ")
                        nb = get_positive_int("Enter value for fc3 supercell (b-axis): ")
                        nc = get_positive_int("Enter value for fc3 supercell (c-axis): ")
                        disp = [na, nb, nc]
                    # the pair cutoff is what keeps the displacement count feasible;
                    # skipping it keeps every pair, which is often thousands of runs
                    cutoff = None
                    if get_confirm(
                        "Set a cutoff pair distance to cut the displacement count? "
                        "(y/n): "
                    ):
                        cutoff = get_float("Enter cutoff pair distance (Angstrom): ")
                    # disp stays None to inherit the harmonic supercell
                    phono3py_setup(
                        disp,
                        opt_path,
                        cutoff_pair_distance=cutoff,
                        allow_unstable=allow_unstable,
                        stability_result=stability,
                    )
                    pause()
                case "2":
                    # one static VASP run per pair displacement, as a job array
                    resources = prompt_job_resources()
                    phono3py_forces_submit(opt_path, resources, dry_run)
                    pause()
                case "3":
                    # collect disp-XXXXX/vasprun.xml forces into FORCES_FC3
                    phono3py_force_sets(opt_path)
                    pause()
                case "4":
                    # reuse the phonopy stage's force constants rather than running a
                    # second harmonic displacement set here, building them from its
                    # FORCE_SETS first if that stage stopped short of writing them
                    phono3py_inherit_fc2(opt_path)
                    pause()
                case "5":
                    # symmetrise FORCES_FC3 into fc3.hdf5, alongside the inherited fc2
                    phono3py_force_constants(opt_path)
                    pause()
                case "6":
                    # only the pair displacements without a finished run go back in
                    _resubmit_force_runs_here(_phon3_folder(opt_path), "phono3py", dry_run)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in force-generation menu.")
                    pause()


def _prompt_sweep_sizes():
    """Ask for a q-point sweep's longest-axis sizes; shared by both sweep menus.

    Gamma-centred meshes sample the region around Gamma differently for odd and
    even N, so a sequence that mixes the two looks noisy even when it is
    converging: the step must be even (default 2), keeping every size the
    parity of the first, and the other axes are scaled to the cell without
    breaking that parity (see kappa_sweep_meshes). Returns the sizes, or None.
    """
    print(
        "A sweep runs the same force constants at several meshes - no further "
        "VASP work, so this is cheap. Sizes are for the longest reciprocal axis; "
        "the others are scaled to the cell, keeping the same odd/even parity."
    )
    start = get_positive_int("Enter the coarsest mesh (e.g. 8 for 8x8x8): ")
    stop = get_positive_int("Enter the densest mesh (e.g. 28 for 28x28x28): ")
    step_text = ask("Step between meshes, even [2]: ").strip()
    try:
        step = int(step_text) if step_text else 2
    except ValueError:
        print(f"ERROR: '{step_text}' is not a whole number.")
        return None
    return sweep_sizes(start, stop, step)


def _prompt_mesh_sweep(opt_path):
    """Collect the q-point meshes for an interactive convergence sweep."""
    values = _prompt_sweep_sizes()
    if not values:
        return None
    meshes = kappa_sweep_meshes(opt_path, values)
    labels = ", ".join("x".join(str(n) for n in mesh) for mesh in meshes)
    print(f"\n{len(meshes)} mesh(es) to run: {labels}")
    if not get_confirm("Proceed? (y/n): "):
        return None
    return meshes


def _submit_kappa_interactive(opt_path, meshes, mode, dry_run):
    """Ask the questions a conductivity submission needs, then submit.

    A gapped material with no BORN file is refused by the submission itself;
    here the user can choose to go ahead without NAC instead.
    """
    allow_no_nac = False
    status, gap = born_status(opt_path)
    if status == "missing":
        print(
            f"*** This material has a {gap:.3f} eV gap but no BORN file, so "
            "LO-TO splitting (NAC) would be missing from kappa. ***"
        )
        allow_no_nac = get_confirm(
            "Submit WITHOUT NAC anyway? n goes back so you can generate BORN "
            "(BORN / dielectric menu) (y/n): "
        )
        if not allow_no_nac:
            return
    temperature_range = None
    if get_confirm(
        "Custom temperature range? n keeps phono3py's 0-1000 K in 10 K steps, "
        "which covers the 200-1000 K zT grid (y/n): "
    ):
        tmin = get_float("Minimum temperature (K): ")
        tmax = get_float("Maximum temperature (K): ")
        tstep = get_float("Temperature step (K): ")
        temperature_range = (tmin, tmax, tstep)
    resources = prompt_job_resources()
    phono3py_kappa_submit(
        opt_path,
        meshes,
        resources,
        dry_run,
        mode=mode,
        allow_no_nac=allow_no_nac,
        temperature_range=temperature_range,
    )


def _prompt_treatment(prompt="Treatment"):
    """Ask which transport treatment's results to use; returns its mode or None."""
    choice = ask(f"{prompt}: 1 RTA, 2 LBTE, 3 Wigner [1]: ").strip() or "1"
    mode = {"1": "rta", "2": "lbte", "3": "wigner"}.get(choice)
    if mode is None:
        print("ERROR: choose 1, 2 or 3.")
    return mode


def phono3py_kappa_menu(opt_path, dry_run=False):
    # Lattice thermal conductivity: the q-point convergence sweep, the single
    # production runs (RTA / LBTE / Wigner) and the analysis that reads their
    # kappa-mNNN.hdf5 files back. All of these reuse the same fc2/fc3, so only
    # the force generation before them costs VASP time. dry_run is inherited.
    while True:
        clear_screen()
        menu_title("Phono3py: Thermal conductivity")
        section("Mesh convergence (RTA)")
        item("1. q-point convergence sweep (RTA over several meshes)")
        item("2. Collect & plot the RTA sweep, select the converged mesh")
        item("3. Cumulative kappa vs frequency / mean free path")
        section("Production runs (at the converged mesh)")
        item("4. Single RTA calculation")
        item("5. Direct solution of the LBTE")
        item("6. Wigner transport equation (coherences)")
        section("Export")
        item("7. Export kappa_lattice vs temperature (RTA / LBTE / Wigner)")
        item("\nq. Back to phono3py menu")
        if dry_run:
            print("\n[DRY RUN] job steps will prepare inputs but NOT submit.")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose a conductivity option: ")

        with cancellable():
            match choice:
                case "1":
                    meshes = _prompt_mesh_sweep(opt_path)
                    if meshes:
                        _submit_kappa_interactive(opt_path, meshes, "rta", dry_run)
                    pause()
                case "2":
                    # reads every kappa-mNNN.hdf5 written so far and tabulates the
                    # change between successive meshes
                    temp = get_float("Temperature to compare at (K, e.g. 300): ")
                    tolerance = DEFAULT_KAPPA_TOLERANCE_PCT
                    if not get_confirm(
                        f"Converged = within {tolerance:g}% of every denser mesh. "
                        "Keep that tolerance? (y/n): "
                    ):
                        tolerance = get_float("Tolerance (%): ")
                    # kappa converges worst at low T, so the selection can be
                    # checked at several temperatures and the strictest kept
                    extra = ask(
                        "Also require convergence at other temperatures? Enter them "
                        "comma-separated (e.g. 200,1000), or blank for none: "
                    ).strip()
                    check_temps = [temp]
                    try:
                        check_temps += [float(v) for v in extra.split(",") if v.strip()]
                    except ValueError:
                        print(
                            f"Could not read those temperatures - using only {temp:g} K."
                        )
                    phono3py_kappa_collect(
                        opt_path,
                        temp,
                        tolerance_pct=tolerance,
                        check_temperatures=check_temps,
                    )
                    pause()
                case "3":
                    # the sharper convergence diagnostic: a stepped or still-rising
                    # low-frequency tail means the mesh misses the modes that carry
                    # most of the heat, even when the total looks settled
                    mode = _prompt_treatment("Which runs to read")
                    if mode is None:
                        pause()
                        continue
                    by_mfp = get_confirm(
                        "Plot against mean free path? n uses frequency (y/n): "
                    )
                    phono3py_kaccum(opt_path, versus_mfp=by_mfp, mode=mode)
                    pause()
                case "4" | "5" | "6":
                    mode = {"4": "rta", "5": "lbte", "6": "wigner"}[choice]
                    if mode == "lbte":
                        print(
                            "NOTE: the direct LBTE solution is far more expensive in "
                            "time and memory than RTA - converge the mesh under RTA "
                            "first, then run this once at the chosen mesh."
                        )
                    na = get_positive_int("Enter sampling mesh (a-axis): ")
                    nb = get_positive_int("Enter sampling mesh (b-axis): ")
                    nc = get_positive_int("Enter sampling mesh (c-axis): ")
                    _submit_kappa_interactive(opt_path, [[na, nb, nc]], mode, dry_run)
                    pause()
                case "7":
                    # the lattice thermal conductivity the zT calculation takes. RTA
                    # exports the mesh option 2 selected; LBTE / Wigner export their
                    # production run (made at that mesh), each to its own file
                    mode = _prompt_treatment("Which treatment to export")
                    if mode is not None:
                        phono3py_kappa_export(opt_path, mode=mode)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in conductivity menu.")
                    pause()


def phono3py_menu():
    # dry-run mode prepares job inputs/scripts without submitting to the queue,
    # so a setup can be validated before committing HPC time
    dry_run = False
    # this stage always builds on a completed harmonic run, so the path is
    # selected the same way as in the phonopy menu: the 3_phono3py_calcs folder
    # is created alongside 2_phonopy_calcs, next to the optimisation
    parent_folder = Path("./").resolve()
    last_opt_path = find_opt_final(parent_folder)
    while True:
        clear_screen()
        if validate_opt_dir(last_opt_path):
            opt_path = last_opt_path
        else:
            # stage folders inside the working folder, as in the phonopy menu
            opt_path = working_folder_opt_path(parent_folder)
        menu_title("Phono3py Menu")
        section("Setup")
        item("1. Update path (optimised calc folder, or a working folder)")
        item(f"2. Harmonic inheritance status (what {PHON_DIR_NAME} provides)")
        section("Lattice thermal conductivity")
        item("3. Force generation (pair displacements -> fc3)")
        item("4. BORN / dielectric (needed for LO-TO; shared with phonopy menu)")
        item("5. Thermal conductivity (convergence, RTA / LBTE / Wigner)")
        section("Planned")
        item("6. Lifetime calculations (WIP)")
        item("7. JDOS and weighted JDOS calculation (WIP)")
        section("Settings")
        item(f"d. Toggle dry-run mode (currently {'ON' if dry_run else 'OFF'})")
        item("\nq. Return to main menu")

        if dry_run:
            print("\n[DRY RUN] job steps will prepare inputs but NOT submit.")

        print(f"\n{_path_line(opt_path)}")
        # the harmonic supercell is what an inherited fc2 has to match, so show
        # up front whether there is a readable harmonic run to inherit from
        harmonic = harmonic_dim(opt_path)
        if harmonic:
            print(
                f"Harmonic run found: {harmonic[0]}x{harmonic[1]}x{harmonic[2]} "
                "supercell (fc2 can be inherited)."
            )
        else:
            print(
                f"NO HARMONIC RUN FOUND - the anharmonic stage inherits its "
                f"inputs and fc2 from {PHON_DIR_NAME}. Check option 2, or run "
                "the phonopy menu's force generation first."
            )

        choice = menu_choice("\nChoose a phono3py option: ")

        with cancellable():
            match choice:
                case "1":
                    chosen = prompt_working_path("phono3py folders")
                    if chosen:
                        last_opt_path, parent_folder = chosen
                    pause()
                case "2":
                    # one place that says which parts of the harmonic stage are
                    # actually present, since every later step depends on some of it
                    report_harmonic_inheritance(opt_path)
                    pause()
                case "3":
                    # pair displacements -> force calcs -> FORCES_FC3 -> fc3.hdf5
                    phono3py_force_menu(opt_path, dry_run)
                case "4":
                    # the same sub-menu the phonopy menu offers, on the same folder:
                    # BORN belongs to the harmonic stage but is needed here, so it is
                    # reachable from both rather than duplicated or hunted for
                    phonopy_born_menu(opt_path, dry_run, back_to="phono3py menu")
                    # a BORN made just now is only picked up by the phono3py folder
                    # if it is copied across, so offer that straight away
                    if (Path(opt_path).parent / PHON3PY_DIR_NAME).is_dir():
                        phono3py_inherit_born(opt_path)
                        pause()
                case "5":
                    # convergence sweep, RTA / LBTE / Wigner runs, and the analysis
                    # that reads their kappa-mNNN.hdf5 files back
                    phono3py_kappa_menu(opt_path, dry_run)
                case "6":
                    print("Not implemented yet.")
                    # placeholder - will need to discuss
                    pause()
                case "7":
                    print("Not implemented yet.")
                    # placeholder - will need to discuss
                    pause()
                case "d":
                    dry_run = not dry_run
                    print(f"Dry-run mode {'ON' if dry_run else 'OFF'}.")
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in phono3py menu.")
                    pause()


def electrical_menu():
    # Branch B of the zT workflow for one structure: the material tensors AMSET
    # needs, each computed on the optimised cell in 3_electrical_calcs
    # (elastic, deformation, dielectric). The POP frequency is the one AMSET
    # input that is NOT made here - it is a phonon property (FORCE_SETS + BORN),
    # computed from the Phonopy menu's BORN sub-menu.
    dry_run = False
    parent_folder = Path("./").resolve()
    last_opt_path = find_opt_final(parent_folder)
    while True:
        clear_screen()
        opt_path = last_opt_path
        menu_title("Electrical Property Calculations")
        section("Setup")
        item("1. Update path (optimised calc folder, or a working folder)")
        item("2. Status of the electrical calculations (and BORN / POP)")
        section("Band structure & gap  -> wavefunction_coefficients, bandgap")
        item("3. Submit dense band-structure run (3x k-mesh, WAVECAR)")
        item("4. Submit hybrid (HSE06) band-gap run")
        item("5. Read band gaps (semi-local and HSE06)")
        item("6. Build wavefunction.h5 (amset wave)")
        section("Elastic constants  -> elastic_constant")
        item("7. Submit elastic run (IBRION 6, ISIF 3)")
        item("8. Read elastic tensor")
        section("Deformation potentials  -> deformation_potential")
        item("9. Create strained cells (amset deform create) + submit")
        item("10. Build deformation.h5 (amset deform read)")
        section("Dielectric  -> static / high-frequency dielectric, piezo")
        item("11. Submit k-mesh check (2x, 3x the BORN run's mesh)")
        item("12. Compare meshes and pick the converged tensors")
        section("AMSET inputs")
        item("13. Write AMSET material settings (needs the POP frequency too)")
        item(
            "p. Compute POP frequency (a phonon property: needs FORCE_SETS + "
            "BORN; same as Phonopy -> 5 -> 4)"
        )
        section("AMSET transport runs  (needs every input above, incl. the POP frequency)")
        item("14. Submit interpolation convergence runs (factors 10, 20, 30)")
        item("15. Compare the factors and pick the interpolation factor")
        item("16. Submit production runs (temperature x carrier concentration)")
        item("17. Collect transport results (conductivity, Seebeck, kappa_e, PF)")
        item("18. Status of the AMSET runs")
        section("Settings")
        item(f"d. Toggle dry-run mode (currently {'ON' if dry_run else 'OFF'})")
        item("\nq. Return to main menu")
        if dry_run:
            print("\n[DRY RUN] job steps will prepare inputs but NOT submit.")
        if validate_opt_dir(opt_path):
            print(f"\n{_path_line(opt_path)}")
            # the same check the AMSET submission makes, so the menu says up
            # front what is still missing and which option makes it
            print(f"AMSET: {amset_runs.readiness_line(opt_path, 'single')}")
        else:
            print(
                f"\nNO OPTIMISED STRUCTURE FOUND IN {parent_folder}. The "
                "electrical properties are computed on the optimised cell - "
                "select one with option 1."
            )
        choice = menu_choice("\nChoose an electrical property option: ")
        # everything here works on the optimised cell: without one, stop before
        # asking for job resources (or offering to install AMSET), and before
        # option 13 writes a settings file beside the working folder
        needs_opt = choice == "p" or (choice.isdigit() and 2 <= int(choice) <= 18)
        if needs_opt and not validate_opt_dir(opt_path):
            print(
                "No optimised structure selected - choose a completed "
                "optimisation with option 1 first."
            )
            pause()
            continue

        with cancellable():
            match choice:
                case "1":
                    chosen = prompt_working_path("electrical calculation folders")
                    if chosen:
                        last_opt_path, parent_folder = chosen
                    pause()
                case "2":
                    electrical.report_status(opt_path)
                    pause()
                case "3":
                    # reference: 3B/1_WFN/PBESol_high_K (18^3 from 6^3)
                    resources = prompt_job_resources()
                    electrical.wavefunction_submit(opt_path, resources, dry_run)
                    pause()
                case "4":
                    # reference: 3B/1_WFN/Hybrid_band_gap
                    resources = prompt_job_resources()
                    electrical.hybrid_gap_submit(opt_path, resources, dry_run)
                    pause()
                case "5":
                    _ensure_amset("read the interpolated band gaps", optional=True)
                    electrical.collect_band_gaps(opt_path)
                    pause()
                case "6":
                    if _ensure_amset("build wavefunction.h5"):
                        electrical.wavefunction_collect(opt_path)
                    pause()
                case "7":
                    resources = prompt_job_resources()
                    electrical.elastic_submit(opt_path, resources, dry_run)
                    pause()
                case "8":
                    electrical.elastic_collect(opt_path)
                    pause()
                case "9":
                    if not _ensure_amset("create the strained cells"):
                        pause()
                        continue
                    resources = prompt_job_resources()
                    electrical.deformation_submit(opt_path, resources, dry_run)
                    pause()
                case "10":
                    if _ensure_amset("build deformation.h5"):
                        electrical.deformation_collect(opt_path)
                    pause()
                case "11":
                    # starts from the BORN run (Phonopy -> BORN, option 2): same
                    # method and inputs, denser k-meshes
                    resources = prompt_job_resources()
                    electrical.dielectric_submit(opt_path, resources, dry_run)
                    pause()
                case "12":
                    electrical.dielectric_collect(opt_path)
                    pause()
                case "13":
                    electrical.write_amset_settings(opt_path)
                    pause()
                case "p":
                    if _ensure_spectroscopy():
                        phonopy_pop_frequency(opt_path)
                    pause()
                case "14":
                    # reference: 4_Amset_calc_stage/1_convergence
                    if _ensure_amset("run the transport calculations"):
                        factors = _prompt_amset_factors()
                        grid = _prompt_amset_grid(amset_runs.CONV_GRID)
                        resources = prompt_job_resources()
                        amset_runs.convergence_submit(
                            opt_path, resources, dry_run, factors, grid
                        )
                    pause()
                case "15":
                    amset_runs.convergence_collect(opt_path)
                    pause()
                case "16":
                    # reference: 4_Amset_calc_stage/2_production
                    if _ensure_amset("run the transport calculations"):
                        record = amset_runs.read_interpolation_record(opt_path)
                        factor = None
                        if record is None:
                            print(
                                "No interpolation factor chosen yet (options 14 "
                                "and 15)."
                            )
                            if not get_confirm("Give one by hand? (y/n): "):
                                pause()
                                continue
                            factor = get_positive_int("Interpolation factor: ")
                        else:
                            print(
                                "Interpolation factor from the convergence check: "
                                f"{record['interpolation_factor']}"
                            )
                        grid = _prompt_amset_grid(amset_runs.PROD_GRID)
                        resources = prompt_job_resources()
                        amset_runs.production_submit(
                            opt_path, resources, dry_run, factor, grid
                        )
                    pause()
                case "17":
                    amset_runs.production_collect(opt_path)
                    pause()
                case "18":
                    amset_runs.report_status(opt_path)
                    pause()
                case "d":
                    dry_run = not dry_run
                    print(f"Dry-run mode {'ON' if dry_run else 'OFF'}.")
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in electrical property menu.")
                    pause()


def analysis_plots_menu(opt_path):
    # Phonon plots read the same FORCE_SETS and each write both a figure and a
    # CSV of the underlying data (for downstream high-throughput analysis), so
    # they are grouped together here.
    while True:
        clear_screen()
        menu_title("Analysis: Phonon plots")
        item("1. Band structure")
        item("2. Phonon DOS")
        item("3. Projected DOS (PDOS)")
        item("4. Band structure + DOS/PDOS")
        item("5. All plots (band + DOS + PDOS + band/DOS)")
        item("\nq. Back to analysis menu")
        print("\n(each plot also writes a CSV of its data)")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose a plot: ")

        with cancellable():
            match choice:
                case "1":
                    phonopy_band_plot(opt_path)
                    pause()
                case "2":
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    phonopy_dos_plot(opt_path, (mesh, mesh, mesh))
                    pause()
                case "3":
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    phonopy_pdos_plot(opt_path, (mesh, mesh, mesh))
                    pause()
                case "4":
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    # pair the bands with either the total DOS or the atom-projected DOS
                    projected = get_confirm(
                        "Use projected DOS (PDOS) alongside the bands? (y/n): "
                    )
                    phonopy_band_dos_plot(opt_path, (mesh, mesh, mesh), projected)
                    pause()
                case "5":
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    projected = get_confirm(
                        "Use projected DOS (PDOS) alongside the bands? (y/n): "
                    )
                    phonopy_band_plot(opt_path)
                    phonopy_dos_plot(opt_path, (mesh, mesh, mesh))
                    phonopy_pdos_plot(opt_path, (mesh, mesh, mesh))
                    phonopy_band_dos_plot(opt_path, (mesh, mesh, mesh), projected)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in plots menu.")
                    pause()


def analysis_thermo_menu(opt_path):
    # Thermodynamic outputs: the harmonic thermal properties and the collated
    # quasi-harmonic (QHA) results. Both write CSVs.
    while True:
        clear_screen()
        menu_title("Analysis: Thermodynamics")
        item("1. Thermal properties (F, S, Cv vs T)")
        item("2. QHA results summary (collate outputs + locate plots)")
        item("3. Lattice free energy vs T (E_lattice + vibrational F)")
        item("\nq. Back to analysis menu")
        print(f"\n{_path_line(opt_path)}")

        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    phonopy_thermal_properties(opt_path, (mesh, mesh, mesh))
                    pause()
                case "2":
                    # reads the phonopy-qha outputs produced by the QHA stage
                    report_qha_results(opt_path)
                    pause()
                case "3":
                    # combines the static lattice energy with the harmonic
                    # vibrational free energy F_vib(T); needs both to be available
                    plot_lattice_free_energy(opt_path)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in thermodynamics menu.")
                    pause()


def analysis_menu():
    # Post-processing / output menu: everything that reads completed
    # calculations to produce plots, thermodynamic data or energetics. The
    # phonon post-processing steps (band/DOS/PDOS/thermal/irreps) read the
    # FORCE_SETS produced by the phonopy menu, so they share its optimised-calc
    # path auto-detection.
    parent_folder = Path("./").resolve()
    last_opt_path = find_opt_final(parent_folder)
    opt_exists = False
    while True:
        clear_screen()
        # check if auto loaded path is correct
        if validate_opt_dir(last_opt_path):
            opt_path = last_opt_path
            opt_exists = True
        else:
            # reads the stage folders inside the working folder, where the
            # phonopy menu creates them without an optimisation
            opt_path = working_folder_opt_path(parent_folder)
            opt_exists = False
        menu_title("Analysis Menu")
        section("Setup")
        item("1. Update path (optimised calc folder, or a working folder)")
        section("Phonon properties")
        item("2. Phonon plots (band / DOS / PDOS / band+DOS)")
        item("3. Thermodynamics (thermal properties / QHA results)")
        item("4. Irreducible representations")
        item("5. Mode Grueneisen parameters")
        section("Energetics")
        item("6. Compute lattice energies")
        item("7. Compare polymorph free energies vs temperature")
        section("Transport")
        item("8. zT (analysis/zt/zt.csv), then the zT figure menu")
        item("\nq. Return to main menu")

        if opt_exists:
            # print path for reference
            print(f"\nDefault optimised calc path = {opt_path}")
        else:
            print(f"\nNO OPTIMISED STRUCTURE FOUND IN {parent_folder}")
            print(
                "Select a folder containing a completed optimisation (option 1), "
                "or the working folder a no-optimisation phonon run used."
            )

        choice = menu_choice("\nChoose analysis option: ")

        with cancellable():
            match choice:
                case "1":
                    # same rule as the phonopy / phono3py menus, so a structure
                    # set up through the no-optimisation route can be analysed too
                    chosen = prompt_working_path("analysis outputs")
                    if chosen:
                        last_opt_path, parent_folder = chosen
                    pause()
                case "2":
                    # band / DOS / PDOS / band+DOS plots (each also writes a CSV)
                    analysis_plots_menu(opt_path)
                case "3":
                    # harmonic thermal properties + collated QHA results
                    analysis_thermo_menu(opt_path)
                case "4":
                    # default to the Gamma point, but allow any q-point
                    if get_confirm("Use the Gamma point (0 0 0)? (y/n): "):
                        qpoint = (0.0, 0.0, 0.0)
                    else:
                        qx = get_float("Enter q-point component (a*): ")
                        qy = get_float("Enter q-point component (b*): ")
                        qz = get_float("Enter q-point component (c*): ")
                        qpoint = (qx, qy, qz)
                    phonopy_irreps(opt_path, qpoint)
                    pause()
                case "5":
                    # needs the three-volume phonons from the QHA stage
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    phonopy_gruneisen(opt_path, (mesh, mesh, mesh))
                    pause()
                case "6":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    lattice_energy.report_lattice_energies(parent_dir)
                    pause()
                case "7":
                    print(
                        "Select two or more optimised crystal folders (each with a "
                        "completed phonon thermal-properties run)."
                    )
                    poly_paths = []
                    while True:
                        d = get_valid_dir(
                            f"Optimised folder for polymorph {len(poly_paths) + 1}"
                        )
                        if d is None:
                            if not get_confirm("Path not found. Try again? (y/n): "):
                                break
                            continue
                        poly_paths.append(d)
                        if not get_confirm("Add another polymorph to compare? (y/n): "):
                            break
                    if len(poly_paths) < 2:
                        print("Need at least two structures to compare.")
                    else:
                        compare_polymorph_free_energies(poly_paths)
                    pause()
                case "8":
                    if not opt_exists:
                        print("No optimised structure selected - choose one with option 1 first.")
                        pause()
                        continue
                    mode = _prompt_treatment("Lattice thermal conductivity from")
                    if mode is not None and zt.zt_collect(opt_path, mode):
                        # this structure's own figure, beside its zt.csv
                        pause()
                        zt_menu.zt_figure_menu(
                            Path(opt_path).parent, draw_first=True, kappa_lattice=mode
                        )
                    else:
                        pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in analysis menu.")
                    pause()


def vasp_checks_menu():
    # the individual VASP input-file checkers, grouped so the tools menu can
    # offer higher-level structure tools alongside them
    while True:
        clear_screen()
        menu_title("Tools: Check VASP input files")
        item("1. Check POSCAR for errors")
        item("2. Check INCAR for errors")
        item("3. Check KPOINTS")
        item("\nq. Back to tools menu")
        choice = menu_choice("\nChoose a file to check: ")

        with cancellable():
            match choice:
                case "1":
                    poscar_path = get_file_path("POSCAR for error checking")
                    if validate_file(poscar_path, silent=False):
                        check_poscar(poscar_path)
                    else:
                        print("POSCAR does not exist.")
                    pause()
                case "2":
                    incar_path = get_file_path("INCAR for error checking")
                    if validate_file(incar_path, silent=False):
                        check_incar(incar_path)
                    else:
                        print("INCAR does not exist.")
                    pause()
                case "3":
                    kpoints_path = get_file_path("KPOINTS for error checking")
                    if validate_file(kpoints_path, silent=False):
                        check_k_points(kpoints_path)
                    else:
                        print("KPOINTS does not exist.")
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in VASP checks menu.")
                    pause()


def tools_menu():
    while True:
        clear_screen()
        menu_title("Tools Menu")
        section("Files")
        item("1. Check VASP input files (POSCAR / INCAR / KPOINTS)")
        item("2. Convert between common file types")
        section("Structures")
        item("3. Tidy all CIFs (add missing hydrogens under a folder)")
        item("4. Inspect a structure (formula, cell, symmetry, supercell)")
        item("5. Compare two structures")
        item("11. Write a structure.yaml template (cell, magnetic orders) for a folder")
        section("Housekeeping")
        item("6. Clean calculation directory (reclaim disk)")
        section("Settings file (workflow_config.yaml)")
        item("7. Add new options to my config, keeping my settings")
        item("8. Restore my config to the defaults")
        item("9. Show my current settings (system, VASP, AMSET, POTCARs)")
        section("VASP input templates (INCAR_*)")
        item("10. Refresh my templates from the packaged versions")
        section("Programs")
        item("12. Set up AMSET (find it, or install it in its own environment)")
        item("13. Set up Phonopy-Spectroscopy (fetch it; used for the POP frequency)")
        item("\nq. Return to main menu")
        choice = menu_choice("\nChoose a tools menu option: ")

        with cancellable():
            match choice:
                case "1":
                    vasp_checks_menu()
                case "2":
                    conversion()
                    pause()
                case "3":
                    cif_dir = get_valid_dir("folder to scan for CIFs")
                    if cif_dir:
                        # default keeps exact coords (overlays the input); optionally
                        # reduce each output to its space group instead.
                        symmetrise = get_confirm(
                            "Symmetrise output to its space group instead of keeping "
                            "exact coordinates? (y/n): "
                        )
                        tidy_cifs(cif_dir, symmetrise=symmetrise)
                    pause()
                case "4":
                    struct_path = get_file_path("POSCAR/CONTCAR/CIF to inspect")
                    if validate_file(struct_path, silent=False):
                        struct_inspect.inspect_structure(struct_path)
                    else:
                        print("Structure file does not exist.")
                    pause()
                case "5":
                    path_a = get_file_path("first structure (A)")
                    path_b = get_file_path("second structure (B)")
                    if validate_file(path_a, silent=False) and validate_file(
                        path_b, silent=False
                    ):
                        struct_inspect.compare_structures(path_a, path_b)
                    else:
                        print("One or both structure files do not exist.")
                    pause()
                case "6":
                    clean_dir = get_valid_dir("folder to clean")
                    if clean_dir is None:
                        pause()
                        continue
                    # preview what would be removed, then require explicit confirmation
                    # before the (irreversible) deletion
                    paths, _ = housekeeping.preview_cleanup(clean_dir)
                    if paths and get_confirm(
                        "Delete these scratch files? This cannot be undone. (y/n): "
                    ):
                        housekeeping.clean_calc_directory(clean_dir, confirmed=True)
                    else:
                        print("Nothing deleted.")
                    pause()
                case "7":
                    update_config_menu()
                    pause()
                case "8":
                    restore_config_menu()
                    pause()
                case "9":
                    show_settings_menu()
                    pause()
                case "10":
                    refresh_templates_menu()
                    pause()
                case "11":
                    template_dir = get_valid_dir(
                        "batch folder (the structure.yaml is written in it)"
                    )
                    if template_dir:
                        workflow.write_structure_settings_template(template_dir)
                    pause()
                case "12":
                    amset_setup_menu()
                    pause()
                case "13":
                    spectroscopy_setup_menu()
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in tools menu.")
                    pause()


def _print_paths(title, paths, limit=25):
    if not paths:
        return
    print(f"\n{title} ({len(paths)}):")
    for path in paths[:limit]:
        print(f"  {config_tools.format_path(path)}")
    if len(paths) > limit:
        print(f"  ... and {len(paths) - limit} more")


def update_config_menu():
    """Rebuild the user's config from the packaged one, keeping their settings."""
    path = ensure_user_workflow_config()
    try:
        plan = config_tools.plan_update()
    except ImportError:
        print(
            "Updating the config needs the ruamel.yaml package (it keeps the "
            "file's comments): pip install ruamel.yaml"
        )
        return
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return
    if plan.unchanged:
        print(f"{path} is already up to date - nothing to add.")
        return
    print(f"Updating {path}")
    if plan.added:
        _print_paths("New settings to add, with their default values", plan.added)
    else:
        print(
            "\nNo settings are missing; the update brings in the current layout "
            "and the comments describing each option (e.g. optional settings)."
        )
    _print_paths("Your values that differ from the defaults - kept", plan.changed)
    _print_paths("Settings and systems of your own - kept", plan.custom)
    print(
        "\nEvery current setting is kept (checked by reloading the result), so "
        "gogophono behaves exactly as before. Comments you wrote on their own "
        "lines inside a block may not all carry over; the backup keeps them."
    )
    if not get_confirm("Write the updated config? (y/n): "):
        print("Not written - your config is unchanged.")
        return
    backup = config_tools.apply_update(plan)
    print(f"Updated. The previous file is saved as {backup}")


def amset_setup_menu():
    """Get a working AMSET with as little as possible asked of the user.

    Finds an existing install first; otherwise offers to make one in an
    environment of its own (so it cannot clash with phonopy), or takes a path.
    The result is saved by gogophono - no config file to edit. Returns True
    when AMSET is ready.
    """
    from gogophono.tools import amset_cli

    print(f"AMSET now: {amset_cli.describe()}")
    ok, message = amset_cli.check()
    if ok:
        print(f"AMSET is ready - {message}")
        if not get_confirm("Set up a different AMSET anyway? (y/n): "):
            return True
    else:
        print("AMSET is not working yet.")

    print("\nLooking for an AMSET that is already installed...")
    found = amset_cli.detect(verbose=True)
    if found is None:
        print("  none found.")
    elif get_confirm(f"Use the AMSET at {found}? (y/n): "):
        amset_cli.save(found, "chosen from the installs found")
        print(f"AMSET is ready: {found}")
        return True

    route, _ = amset_cli.install_plan(amset_cli.managed_env_path())
    how = (
        "with conda, from prebuilt packages (conda-forge)"
        if route == "conda"
        else "with pip in a new virtual environment - one package (BoltzTraP2) "
        "is compiled, which needs a C++ compiler (load one first, e.g. "
        "'module load gcc', if the install stops)"
    )
    print(
        "\ngogophono can install AMSET for you in a separate environment, so it "
        "cannot clash with phonopy.\n"
        f"  It would install {how}.\n"
        f"  It downloads a few GB (keep at least {amset_cli.MIN_FREE_GB:g} GB free) "
        "and usually takes 5-30 minutes.\n"
        "  Run it on a login node: compute nodes often have no internet."
    )
    print(f"\n  1. Install it in {amset_cli.managed_env_path()}  (recommended)")
    print("  2. Install it in another folder (e.g. your work or scratch space)")
    print("  3. I already have AMSET - enter the path to its 'amset' command")
    print("  [Enter] Cancel")
    choice = ask("Choose: ").strip()

    if choice == "3":
        path = Path(os.path.expanduser(ask(
            "Path to the 'amset' command (e.g. ~/envs/amset/bin/amset): "
        ).strip()))
        ok, message = amset_cli.check_command([str(path)])
        if ok:
            amset_cli.save(path, "entered by hand")
            print(f"AMSET is ready: {path}")
        else:
            print(f"That AMSET does not run: {message}")
        return ok
    if choice not in ("1", "2"):
        print("Nothing changed.")
        return False

    prefix = amset_cli.managed_env_path()
    if choice == "2":
        prefix = Path(os.path.expanduser(ask(
            "Folder for the AMSET environment (a new folder): "
        ).strip())).resolve()
    free = amset_cli.free_gb(prefix)
    if free is not None and free < amset_cli.MIN_FREE_GB:
        print(
            f"WARNING: only {free:.1f} GB free where {prefix} would go. The install "
            "may run out of space - option 2 lets you pick a roomier folder."
        )
        if not get_confirm("Install there anyway? (y/n): "):
            return False
    print(f"\nInstalling AMSET in {prefix} - the installer's messages follow.")
    ok, message = amset_cli.setup_environment(prefix)
    print(f"\n{message}")
    if ok:
        print("Saved: gogophono will use this AMSET from now on.")
    return ok


def _ensure_amset(purpose, optional=False):
    """True when an AMSET command is available; otherwise offer the setup.

    ``optional`` steps carry on without AMSET (with a fallback), so declining
    returns True for them.
    """
    from gogophono.tools import amset_cli

    if amset_cli.available():
        return True
    amset_cli.command()  # finds and saves an existing install, if there is one
    if amset_cli.available():
        return True
    print(f"AMSET is needed to {purpose}, but it is not set up yet.")
    if optional:
        print("(Without it, a fallback is used - see the message that follows.)")
    if get_confirm("Set up AMSET now? (y/n): ") and amset_setup_menu():
        return True
    return optional


def spectroscopy_setup_menu():
    """Fetch Phonopy-Spectroscopy (or point gogophono at a clone) and put it
    on the import path. Returns True when it imports."""
    from gogophono.tools import spectroscopy_lib as sl

    print(f"Phonopy-Spectroscopy now: {sl.describe()}")
    root = sl.configured_root()
    if sl.available():
        print("It is ready.")
        if root is not None and get_confirm(
            "Update it to the latest version (git pull)? (y/n): "
        ):
            ok, message = sl.update(root)
            print(("Updated: " if ok else "Not updated: ") + message)
        return True

    print(
        "\nThe POP frequency for AMSET reads the phonon modes and Born charges "
        "with\nPhonopy-Spectroscopy "
        f"({sl.REPO_URL}).\nIt has no installer: gogophono fetches it "
        "(git clone, or the archive without git)\nand adds it to the import "
        "path itself. It is small (a few MB) and needs nothing\nnew installed. "
        "It needs internet access: run this on a login node."
    )
    print(f"\n  1. Fetch it into {sl.managed_path()}  (recommended)")
    print("  2. Fetch it into another folder")
    print("  3. I already have a clone - enter its folder")
    print("  [Enter] Cancel")
    choice = ask("Choose: ").strip()
    if choice == "1":
        ok, message = sl.fetch()
    elif choice == "2":
        folder = ask("Folder to fetch it into (a new or empty folder): ").strip()
        if not folder:
            return False
        ok, message = sl.fetch(Path(os.path.expanduser(folder)))
    elif choice == "3":
        folder = Path(os.path.expanduser(ask(
            "Folder of the clone (the one holding lib/spectroscopy): "
        ).strip()))
        if not sl.is_clone(folder):
            print(f"{folder} does not hold lib/spectroscopy.")
            return False
        sl.save(folder, "chosen by hand")
        ok = sl.activate()
        message = f"using {folder}" if ok else (
            f"{folder} is recorded, but its modules do not import"
        )
    else:
        return False
    print(("Phonopy-Spectroscopy is ready: " if ok else "ERROR: ") + message)
    return ok


def _ensure_spectroscopy():
    """True when Phonopy-Spectroscopy imports; otherwise offer to fetch it."""
    from gogophono.tools import spectroscopy_lib

    if spectroscopy_lib.available():
        return True
    print(
        "The POP frequency needs Phonopy-Spectroscopy, which is not set up yet."
    )
    return get_confirm("Fetch it now? (y/n): ") and spectroscopy_setup_menu()


def _pop_after(parent_dir):
    """After a batch step that computes POP frequencies as a by-product: if any
    were left undone only because Phonopy-Spectroscopy is missing, offer to
    fetch it once and compute them now."""
    from gogophono.tools import spectroscopy_lib

    if spectroscopy_lib.available() or not workflow.pop_pending(parent_dir):
        return
    if get_confirm("Fetch Phonopy-Spectroscopy now and compute them? (y/n): "):
        if spectroscopy_setup_menu():
            workflow.batch_pop_frequencies(parent_dir, auto=True)


def _ask_range(label, default, unit=""):
    """(start, stop, step) from the user; Enter keeps ``default``."""
    shown = " ".join(f"{v:g}" for v in default)
    while True:
        text = ask(f"{label} - from, to, step [{shown}]{unit}: ").replace(",", " ")
        if not text.strip():
            return tuple(default)
        try:
            values = tuple(float(v) for v in text.split())
            if len(values) != 3:
                raise ValueError("give three numbers")
            amset_runs.grid_values(*values)
            return values
        except ValueError as exc:
            print(f"ERROR: {exc}.")


def _prompt_amset_grid(default):
    """The temperatures, carrier concentrations and carrier types of a set of
    AMSET runs; Enter keeps each default."""
    print(f"Default: {amset_runs.describe_grid(default)}.")
    if get_confirm("Use the default? (y/n): "):
        return default
    temperatures = _ask_range("Temperatures (K)", default.temperatures)
    log_doping = _ask_range(
        "Carrier concentration as log10 of cm^-3", default.log_doping,
        " (e.g. 16 22 0.25)",
    )
    while True:
        text = ask("Carrier types - n, p or both [n p]: ").replace(",", " ").lower()
        carriers = tuple(c for c in ("n", "p") if c in text.split()) or ("n", "p")
        if all(c in ("n", "p") for c in text.split()):
            break
        print("ERROR: answer n, p or n p.")
    grid = amset_runs.Grid(temperatures, log_doping, carriers)
    print(f"Using: {amset_runs.describe_grid(grid)}.")
    return grid


def _prompt_amset_factors():
    default = amset_runs.CONV_FACTORS
    shown = " ".join(str(f) for f in default)
    while True:
        text = ask(f"Interpolation factors to compare [{shown}]: ").replace(",", " ")
        if not text.strip():
            return default
        try:
            factors = sorted({int(v) for v in text.split()})
        except ValueError:
            factors = []
        if len(factors) >= 2 and factors[0] > 0:
            return tuple(factors)
        print("ERROR: give two or more whole numbers, e.g. 10 20 30.")


def workflow_amset_menu():
    # The final stage: AMSET over every structure whose inputs are all in
    # place (Branch B's material settings, plus the POP frequency from the
    # phonon branch). Interpolation convergence first, then production.
    while True:
        clear_screen()
        menu_title("Workflow: Batch AMSET Transport")
        section("Interpolation convergence (factors 10, 20, 30 on a coarse grid)")
        item("1. Batch submit convergence runs")
        item("2. Batch compare factors (records each structure's factor)")
        section("Production (the chosen factor on the full grid)")
        item("3. Batch submit production runs")
        item("4. Batch collect transport results")
        section("Status and inputs")
        item("5. Status per structure")
        item(
            "6. Batch POP frequencies (made automatically once phonons 3 + BORN 4 "
            "are done; run\n   here to set up Phonopy-Spectroscopy or catch up)"
        )
        section("Results")
        item(
            "7. Batch zT (analysis/zt/zt.csv), then the zT figure menu "
            "(needs 4, and the phono3py kappa export)"
        )
        print(
            "\n Each structure needs Branch B collected (Workflow 6 > 2) and its "
            "POP frequency\n (made automatically; option 6 catches up). Submission "
            "computes any POP\n frequency still due, then lists and skips the "
            "structures still missing an input.\n Each AMSET run takes one whole "
            "node.\n Option 5 (or Workflow p) shows, per structure, what is still "
            "missing and the\n option that makes it."
        )
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1" | "3":
                    stage = "convergence" if choice == "1" else "production"
                    parent_dir = get_valid_dir("Parent dir containing optimised structures")
                    if parent_dir is None or not _ensure_amset(
                        "run the transport calculations"
                    ):
                        pause()
                        continue
                    factors = None
                    if stage == "convergence":
                        factors = _prompt_amset_factors()
                        grid = _prompt_amset_grid(amset_runs.CONV_GRID)
                    else:
                        grid = _prompt_amset_grid(amset_runs.PROD_GRID)
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    _pop_after(parent_dir)
                    workflow.batch_amset_submit(
                        parent_dir, stage, resources, dry_run, grid, factors
                    )
                    pause()
                case "2" | "4":
                    stage = "convergence" if choice == "2" else "production"
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    allow_partial = _ask_allow_partial(parent_dir, f"amset_{stage}")
                    workflow.batch_amset_collect(
                        parent_dir, stage, allow_partial=allow_partial
                    )
                    pause()
                case "5":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    for struct_dir in workflow._optimised_structure_dirs(parent_dir):
                        print(f"\n=== {struct_dir.name}")
                        amset_runs.report_status(
                            find_opt_final(struct_dir), route="workflow"
                        )
                    pause()
                case "6":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is not None and _ensure_spectroscopy():
                        if not workflow.batch_pop_frequencies(parent_dir) and get_confirm(
                            "Recompute every structure's POP frequency anyway? (y/n): "
                        ):
                            workflow.batch_phonopy_analysis(parent_dir, ["pop"])
                    pause()
                case "7":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    mode = _prompt_treatment("Lattice thermal conductivity from")
                    if mode is None:
                        pause()
                        continue
                    if zt.batch_zt_collect(parent_dir, mode):
                        pause()
                        zt_menu.zt_figure_menu(parent_dir, draw_first=True, kappa_lattice=mode)
                    else:
                        pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow AMSET menu.")
                    pause()


def show_settings_menu():
    """Print the main settings in use on this system (read-only)."""
    import socket

    from gogophono.io_menu.config import (
        apply_profile,
        get_all_configs,
        get_system_name,
        get_template_dir,
    )

    all_configs = get_all_configs()
    path = ensure_user_workflow_config()
    try:
        system_name = get_system_name()
    except RuntimeError as exc:
        print(f"Settings file: {path}\n\nERROR: {exc}")
        print(
            "Add a system named after a part of this machine's hostname to the "
            "settings file, or edit one of those listed."
        )
        return
    raw_system = all_configs.get(system_name) or {}
    try:
        config = apply_profile(raw_system, system_name)
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return
    lines = config_tools.settings_summary(
        config,
        system_name,
        raw_system=raw_system,
        settings_path=path,
        template_dir=get_template_dir(),
        hostname=socket.gethostname(),
        other_systems=[name for name in all_configs if name != system_name],
    )
    print("\n".join(lines))
    # AMSET often lives in an environment of its own; say now if its command
    # does not run, rather than half-way through a batch
    from gogophono.tools import amset_cli

    ok, message = amset_cli.check(config)
    print(f"\nAMSET check: {message}" if ok else f"\nAMSET check: WARNING - {message}")
    print(
        "\nThese are the settings this session started with: your file laid over "
        "the packaged defaults. Edits to the file apply when gogophono restarts."
    )


def _parse_template_choice(answer, names):
    """Names picked by 'all' or by numbers such as '1 3' / '1,3'; None if invalid."""
    answer = answer.strip().lower()
    if answer == "all":
        return list(names)
    picked = []
    for token in answer.replace(",", " ").split():
        if not token.isdigit() or not 1 <= int(token) <= len(names):
            return None
        name = names[int(token) - 1]
        if name not in picked:
            picked.append(name)
    return picked or None


def refresh_templates_menu(diff_limit=40):
    """Show which VASP templates differ from the packaged ones; replace chosen ones."""
    status = config_tools.template_status()
    print(f"VASP input templates: {status.user_dir}")
    if status.custom:
        print(
            "Your own templates (not in the package, left alone): "
            + ", ".join(status.custom)
        )
    if not status.differs:
        print(
            f"\nAll {len(status.same)} packaged templates match your copies - "
            "nothing to refresh."
        )
        return
    if status.same:
        print(f"Already up to date: {', '.join(status.same)}")
    print("\nTemplates that differ from the packaged version ('-' yours, '+' packaged):")
    for number, name in enumerate(status.differs, 1):
        print(f"\n{number}. {name}")
        diff = config_tools.template_diff(name, status.user_dir)[2:]  # drop file headers
        for line in diff[:diff_limit]:
            print(f"    {line}")
        if len(diff) > diff_limit:
            print(f"    ... {len(diff) - diff_limit} more diff lines")
    print(
        "\nA difference may be an update to gogophono or an edit you made. "
        "Refreshing replaces your copy with the packaged one; your current copy "
        "is backed up first."
    )
    while True:
        answer = ask(
            "Templates to refresh - numbers (e.g. 1 3), 'all', or Enter to cancel: "
        )
        if not answer.strip():
            print("Nothing refreshed - your templates are unchanged.")
            return
        chosen = _parse_template_choice(answer, status.differs)
        if chosen is not None:
            break
        print(f"Please enter numbers from 1 to {len(status.differs)}, or 'all'.")
    backup = config_tools.refresh_templates(chosen, status.user_dir)
    print(
        f"Refreshed: {', '.join(chosen)}\n"
        f"Your previous copies are saved in {backup}\n"
        "Calculations set up from now on use the refreshed templates."
    )


def restore_config_menu():
    """Replace the user's config with the packaged defaults, after typing 'yes'."""
    path = ensure_user_workflow_config()
    print(
        f"This replaces {path} with the packaged defaults.\n"
        "Every setting in it goes back to default: accounts, modules, "
        "executables, pot_dir, pot_overrides, resources - and any systems you "
        "added are removed.\n"
        "A backup of the current file is saved next to it first."
    )
    answer = ask("Type 'yes' to restore the defaults (anything else cancels): ")
    if answer.strip().lower() != "yes":
        print("Not restored - your config is unchanged.")
        return
    backup = config_tools.restore_defaults()
    print(
        f"Restored. The previous file is saved as {backup}\n"
        "Restart gogophono to use the defaults - this session keeps the settings "
        "it started with."
    )


def _fix_stray_poscar(poscar, sources, root):
    """Ask what to do with one stray POSCAR; act on the answer."""
    shown = workflow._shown(poscar, root)
    print(
        f"\n{shown} sits beside {', '.join(sources)}, which each get a folder "
        "of their own, so nothing in this folder can be set up while it is there."
    )
    while True:
        answer = ask(
            "  [d] delete the POSCAR, [m] move it into a folder of its own, "
            "[s] skip (leave it, set up nothing here): "
        ).strip().lower()
        if answer == "s" or answer == "":
            print("  Left as it is.")
            return
        if answer == "d":
            if get_confirm(f"  Delete {shown}? This cannot be undone. (y/n): "):
                Path(poscar).unlink()
                print(f"  Deleted {shown}.")
            else:
                print("  Not deleted.")
            return
        if answer == "m":
            name = ask(
                f"  Folder name for it, inside {Path(poscar).parent.name}/ "
                f"(e.g. {Path(poscar).parent.name}_other): "
            )
            try:
                moved = workflow.move_stray_poscar(poscar, name)
            except (ValueError, OSError) as exc:
                print(f"  Not moved: {exc}.")
                continue
            print(f"  Moved to {workflow._shown(moved, root)}.")
            return
        print("  Please enter d, m or s.")


def fix_input_layout_menu(parent_dir):
    """Offer to fix stray POSCARs and clashing structure names before setup.

    Only input files and structure folders not yet set up are touched:
    a structure with a 0_convergence_test keeps its name, since its jobs use
    the old paths. Anything left unfixed is still reported by the setup.
    """
    issues = workflow.input_layout_issues(parent_dir)
    if not issues:
        return
    root = issues.root
    if issues.strays:
        print(
            f"\nFound {len(issues.strays)} stray POSCAR(s): a POSCAR in a folder "
            "whose CIF/.vasp files each become a structure folder of their own."
        )
        for poscar, sources in issues.strays:
            _fix_stray_poscar(poscar, sources, root)
        # deleting or moving a POSCAR changes which structures there are
        issues = workflow.input_layout_issues(parent_dir)

    if not issues.duplicates:
        return
    print("\nSome structures would share a name (a structure is named after its folder):")
    for name, group in issues.duplicates.items():
        shown = []
        for found in group:
            what = ", ".join(workflow._shown(s, root) for s in found.sources)
            text = what or workflow._shown(found.struct_dir, root)
            shown.append(text + (" (already set up)" if found.set_up else ""))
        print(f"  '{name}': {'; '.join(shown)}")
    renames, unresolved = workflow.plan_prefix_renames(issues)
    if renames:
        print("\nAdding the parent folder's name in front would rename:")
        for old, new in renames:
            kind = "/" if Path(old).is_dir() else ""
            print(f"  {workflow._shown(old, root)}{kind} -> {Path(new).name}{kind}")
    for message in unresolved:
        print(f"  Not fixed - {message}")
    if not renames:
        return
    if get_confirm("Rename these? (y/n): "):
        workflow.apply_renames(renames)
        print(f"Renamed {len(renames)} file(s)/folder(s).")
    else:
        print("Not renamed - the setup goes ahead and warns about the clash.")


####### workflow sub-menus (high-throughput batch stages) ######
def _ask_rewrite_job_scripts(scripts, stage=None):
    """Ask whether to rewrite existing job scripts before resubmitting them.

    Shows the walltime the scripts ask for beside what workflow_config.yaml
    gives now (it is read again if it was edited), since a resubmission sends
    the scripts as they are unless they are rewritten. Returns the new
    resources, or None to keep the scripts.
    """
    times = {}
    for script in scripts:
        wt = hpc.script_walltime(script) or "unknown"
        times[wt] = times.get(wt, 0) + 1
    if len(times) == 1:
        asked = next(iter(times))
    else:
        asked = ", ".join(f"{wt} ({n})" for wt, n in sorted(times.items()))
    print(f"The existing job script(s) ask for a walltime of {asked}.")
    print(output.wrap(
        f"workflow_config.yaml now gives {hpc.auto_walltime_text(stage)} when job "
        "resources are auto-configured. Kept scripts are resubmitted "
        "unchanged; rewritten ones also take up any other changes to the file "
        "(account, partition, modules)."
    ))
    if get_confirm("Rewrite the job scripts with new resources? (y/n): "):
        return prompt_job_resources()
    return None


def _convergence_walltime_note(conv_dirs=()):
    """Before convergence job resources are asked for: each point is its own
    array task, so the walltime is one point's. Tests set up before points
    were planned are named: kept as they are, they still run serially."""
    print(output.wrap(
        "Each (cutoff, k-mesh) point of a convergence test runs as its own "
        "job-array task, so the walltime is for one point, not the whole "
        "sweep. A short walltime lets the scheduler fit the tasks into gaps "
        "(backfill), so they usually start sooner. Auto-configured, each task "
        f"gets {hpc.auto_walltime_text('convergence')} (convergence_walltime "
        "in workflow_config.yaml). A test with finished points is resubmitted "
        "with a walltime sized from their run times, whether its script is "
        "kept or auto-configured; a walltime you type in is used as given."
    ))
    serial = [Path(d) for d in conv_dirs if conv_points.read_plan(d) is None]
    if serial:
        print(output.wrap(
            f"{len(serial)} of these test(s) were set up before points ran as "
            "an array: kept, their job scripts run every point in one job; "
            "rewritten, they become arrays (finished points are kept)."
        ))


def _unfinished_convergence(parent_dir):
    """The unfinished convergence tests under ``parent_dir``, split into
    ``(to_offer, in_queue, queue_known)``: those that can be resubmitted, and
    those with a job still in the queue (none when the queue is unknown)."""
    queue = hpc.queued_jobs()
    rows = workflow.unfinished_convergence_tests(parent_dir, queue)
    to_offer = [r for r in rows if not r["in_queue"]]
    in_queue = [r for r in rows if r["in_queue"]]
    return to_offer, in_queue, queue is not None


def _resubmit_convergence_tests(parent_dir, rows, in_queue=(), queue_known=False):
    """List the unfinished convergence tests in ``rows`` and resubmit the ones
    picked (see _unfinished_convergence)."""
    if in_queue:
        print(output.wrap(
            "Left alone - still in the queue: "
            + ", ".join(f"{r['name']} ({r['status']})" for r in in_queue)
        ))
        print()
    if not rows:
        print("Nothing else to resubmit.")
        return
    print(f"Convergence tests under {parent_dir} that have not finished:\n")
    workflow.print_unfinished_rows(rows)
    print()
    if queue_known:
        print(output.wrap(
            "None of these has a job in the queue, so each has stopped or never "
            "ran. Only the (cutoff, k-mesh) points that have not finished are "
            "resubmitted, so a test carries on where it stopped."
        ))
    else:
        print(output.wrap(
            "The queue could not be read here, so check these are not still "
            "queued or running before resubmitting them - the same test would "
            "then run twice. A long time since the last output usually means a "
            "job has stopped. Only the (cutoff, k-mesh) points that have not "
            "finished are resubmitted, so a test carries on where it stopped."
        ))
    picked = _pick_numbered(
        len(rows),
        "\nResubmit which? Numbers (e.g. 1,3 or 2-4), 'all', or blank for none: ",
    )
    if not picked:
        print("Nothing resubmitted.")
        return
    chosen = [rows[i] for i in picked]
    resources = setup_resources = None
    scripts = [
        r["conv_dir"] / CONV_SCRIPT_NAME for r in chosen if not r["needs_setup"]
    ]
    if scripts:
        _convergence_walltime_note([script.parent for script in scripts])
        resources = _ask_rewrite_job_scripts(scripts, "convergence")
    n_setup = sum(r["needs_setup"] for r in chosen)
    if n_setup and resources is None:
        print(f"{n_setup} of these have no job script yet and are set up again.")
        if not scripts:
            _convergence_walltime_note()
        setup_resources = prompt_job_resources()
    workflow.batch_resubmit_convergence(
        [r["conv_dir"] for r in chosen], resources, setup_resources
    )


# the displacement force-run stages that can be resubmitted: what they are
# called, their resubmit function and their job scripts' name stem
_FORCE_RESUBMIT = {
    "phonopy": ("phonon", phonopy_forces_resubmit, PHON_FORCES_SUB_STEM),
    "phono3py": ("phono3py pair-displacement", phono3py_forces_resubmit,
                 PHON3_FORCES_SUB_STEM),
}

_FORCE_RESUBMIT_NOTE = (
    "Only the displacement runs that have not finished are resubmitted, as the "
    "same array tasks; the finished ones are kept. Unfinished run folders and "
    "failure logs are moved into failed_logs/ first."
)


def _force_resubmit_resources(scripts, timed_out):
    """Job resources for resubmitting force runs: None keeps ``scripts``."""
    if timed_out:
        print(output.wrap(
            "Some of these runs ran out of time: rewrite the job scripts with a "
            "longer walltime, or they will stop again."
        ))
    return _ask_rewrite_job_scripts(scripts)


def _resubmit_force_runs_here(folder, stage, dry_run=False):
    """Resubmit the unfinished displacement force runs of one structure."""
    label, resubmit, stem = _FORCE_RESUBMIT[stage]
    report = force_run_report(folder)
    if not report["n_disp"]:
        print(f"No displaced supercells in {folder} - create them first (option 1).")
        return
    if not report["missing"]:
        print(
            f"All {report['n_disp']} {label} force runs have finished - nothing to "
            "resubmit. Create the force sets next."
        )
        return
    print(f"{label.capitalize()} force runs in {folder}: {describe_force_runs(report)}.")
    queue = hpc.queued_jobs()
    in_queue = hpc.jobs_in(folder, queue)
    if in_queue:
        print(
            f"Still in the queue (job {', '.join(in_queue)}) - not resubmitted. "
            "Cancel it first (scancel) to resubmit."
        )
        return
    print(output.wrap(_FORCE_RESUBMIT_NOTE))
    if queue is None:
        print(output.wrap(
            "The queue could not be read here, so check these runs are not still "
            "queued or running - they would then run twice."
        ))
        if not get_confirm("Resubmit the unfinished runs? (y/n): "):
            return
    scripts = force_scripts(folder, stem)
    if scripts:
        resources = _force_resubmit_resources(scripts, report["timed_out"])
    else:
        print("There is no job script to resubmit - give job resources to write one.")
        resources = prompt_job_resources()
    resubmit(folder, resources, dry_run, queue)


def _resubmit_force_runs_batch(stage):
    """List the structures whose displacement force runs for ``stage`` have
    not all finished, and resubmit the unfinished runs of the ones picked."""
    label, _, stem = _FORCE_RESUBMIT[stage]
    parent_dir = get_valid_dir(f"Parent dir containing {label} force calcs")
    if parent_dir is None:
        return
    queue = hpc.queued_jobs()
    rows = workflow.unfinished_force_runs(parent_dir, stage, queue)
    in_queue = [r for r in rows if r["in_queue"]]
    rows = [r for r in rows if not r["in_queue"]]
    if in_queue:
        print(output.wrap(
            "Left alone - still in the queue: "
            + ", ".join(f"{r['name']} ({r['status']})" for r in in_queue)
        ))
        print()
    if not rows:
        print(f"No unfinished {label} force calcs to resubmit.")
        return
    print(f"Structures under {parent_dir} whose {label} force calcs have not finished:\n")
    workflow.print_unfinished_rows(rows)
    print()
    if queue is not None:
        print(output.wrap(
            "None of these has a job in the queue, so their unfinished runs have "
            "stopped or never ran. " + _FORCE_RESUBMIT_NOTE
        ))
    else:
        print(output.wrap(
            "The queue could not be read here, so check these are not still "
            "queued or running before resubmitting them - the same runs would "
            "then run twice. A long time since the last output usually means a "
            "job has stopped. " + _FORCE_RESUBMIT_NOTE
        ))
    picked = _pick_numbered(
        len(rows),
        "\nResubmit which? Numbers (e.g. 1,3 or 2-4), 'all', or blank for none: ",
    )
    if not picked:
        print("Nothing resubmitted.")
        return
    chosen = [rows[i] for i in picked]
    scripts = [s for r in chosen for s in force_scripts(r["folder"], stem)]
    resources = setup_resources = None
    if scripts:
        resources = _force_resubmit_resources(
            scripts, any(r["timed_out"] for r in chosen)
        )
    n_setup = sum(r["needs_scripts"] for r in chosen)
    if n_setup and resources is None:
        print(f"{n_setup} of these have no job script; give job resources to write one.")
        setup_resources = prompt_job_resources()
    workflow.batch_resubmit_force_runs(
        [r["folder"] for r in chosen], stage, resources, setup_resources
    )


def workflow_convergence_menu():
    # start from the central defaults; the menu can override them per run
    safe_mode = defaults.SAFE_MODE
    threshold_k = defaults.THRESHOLD_K
    threshold_cut = defaults.THRESHOLD_CUT
    while True:
        clear_screen()
        menu_title("Workflow: Batch Convergence")
        item("1. Set up & submit convergence tests (CIFs, .vasp files and/or POSCARs)")
        item("2. Compute convergence thresholds (once the tests have finished)")
        item(
            "3. Magnetic order screen (after 2; finds each magnetic ground state "
            "before optimisation - run again to collect)"
        )
        item(
            "4. Resubmit failed, stopped or never-started convergence tests"
        )
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    # every test is submitted at the end: check this machine
                    # has cluster settings before converting anything
                    if not _cluster_ready():
                        pause()
                        continue
                    parent_dir = get_valid_dir(
                        "dir containing CIFs, .vasp files and/or POSCARs"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # CIFs and <name>.vasp files become structure folders with
                    # a POSCAR first; any POSCARs given directly are picked up
                    # alongside them. The conversion has to run before the
                    # job-resource question (it decides whether there is
                    # anything to submit), so what it made is removed again if
                    # that question is cancelled.
                    # offer to fix stray POSCARs and clashing names first, while
                    # nothing from this folder has been converted or submitted
                    fix_input_layout_menu(parent_dir)
                    if workflow.find_files(parent_dir, "cif"):
                        undo_created(workflow.cif_convert_batch(parent_dir))
                    if workflow.find_files(parent_dir, "vasp"):
                        undo_created(workflow.vasp_convert_batch(parent_dir))
                    # scan before prompting for job resources so we don't ask
                    # the user for cores/time/nodes when there is nothing to run
                    poscars = workflow.starting_poscars(parent_dir, warn=True)
                    # symmetrise every structure before the resource question,
                    # so its space group is reported first and cancelling
                    # puts the files back
                    if poscars:
                        poscars, restores = workflow.standardise_structures(poscars)
                        for restore, folder in restores:
                            on_cancel(restore, f"restored {folder}")
                    if not poscars:
                        print(
                            f"No structures needing a convergence test under "
                            f"'{parent_dir}' (no readable CIFs, .vasp files or "
                            "POSCARs, or all "
                            "of them already have one). Nothing new to set up."
                        )
                        # tests already set up may have failed or never run;
                        # offer those rather than stopping here
                        rows, in_queue, known = _unfinished_convergence(parent_dir)
                        if in_queue:
                            print(f"{len(in_queue)} test(s) are still in the queue.")
                        if rows and get_confirm(
                            f"{len(rows)} convergence test(s) already set up "
                            "have not finished"
                            + (" and are not in the queue" if known else "")
                            + ". Review them for resubmission? (y/n): "
                        ):
                            print()
                            _resubmit_convergence_tests(parent_dir, rows, (), known)
                        pause()
                        continue
                    _convergence_walltime_note()
                    resources = prompt_job_resources()
                    workflow.POSCAR_convert_batch(parent_dir, resources, poscars)
                    pause()
                case "2":
                    # run batch convergence threshold check
                    parent_dir = get_valid_dir("Parent dir containing converged calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    # answers are held in locals and only kept for the next
                    # run once every question is answered, so a cancel part
                    # way through leaves the menu's settings as they were
                    print(
                        "Safe mode (recommended) takes the lowest ENCUT / k-mesh "
                        "whose energy and pressure stay within the thresholds at "
                        "every finer setting too. Without it, the lowest setting "
                        "within them is taken even if a finer one strays outside "
                        "again - cheaper, but it can stop on a lucky point."
                    )
                    run_safe = get_confirm(
                        f"Use safe mode? ({'Y/n' if safe_mode else 'y/N'}): ",
                        default=safe_mode,
                    )
                    run_k, run_cut = threshold_k, threshold_cut
                    # check if user wants to change k points conv threshold value
                    if get_confirm("Override KPOINTS convergence threshold? (y/n): "):
                        run_k = get_float(
                            "Enter a new value for k-points cutoff (kbar): "
                        )
                    # check if user wants to change encut conv threshold value
                    if get_confirm("Override planewave energy cutoff threshold? (y/n): "):
                        run_cut = get_float(
                            "Enter a new value for planewaves cutoff (meV/atom): "
                        )
                    allow_partial = _ask_allow_partial(parent_dir, "convergence")
                    safe_mode, threshold_k, threshold_cut = run_safe, run_k, run_cut
                    workflow.batch_convergence_param_calc(
                        parent_dir, safe_mode, threshold_cut, threshold_k,
                        allow_partial=allow_partial,
                    )
                    pause()
                case "3":
                    parent_dir = get_valid_dir("Parent dir containing converged calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    print(
                        "Extended materials with magnetic elements and no order "
                        "given get one static run per candidate order (FM, "
                        "ferrimagnetic, antiferromagnetic); the others pass "
                        "straight through. Run this again once the runs finish."
                    )
                    dry_run = get_confirm(
                        "Dry run - write the candidate runs without submitting? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_magnetic_screen(parent_dir, resources, dry_run)
                    pause()
                case "4":
                    parent_dir = get_valid_dir("Parent dir containing convergence tests")
                    if parent_dir is None:
                        pause()
                        continue
                    rows, in_queue, known = _unfinished_convergence(parent_dir)
                    if not rows and not in_queue:
                        print(
                            f"No unfinished convergence tests under '{parent_dir}': "
                            "every test set up there has finished or been "
                            "processed. New structures are set up with option 1."
                        )
                    else:
                        _resubmit_convergence_tests(parent_dir, rows, in_queue, known)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow convergence menu.")
                    pause()


def workflow_optimisation_menu():
    while True:
        clear_screen()
        # reset per-operation state so user overrides don't leak between runs
        conv_values = [0, 0, 0, 0]
        override = False
        menu_title("Workflow: Batch Optimisation")
        section("Crystals")
        item("1. Batch optimisation of converged calcs")
        item("2. Batch reoptimisation of optimised calcs")
        section("Gas-phase molecules (lattice-energy references)")
        item("3. Batch gas conformer calculation")
        item("4. Batch reoptimisation of gas conformers")
        section("Recovery & diagnostics")
        item("5. Restart stalled optimisations (continue from CONTCAR)")
        item("6. Relaxation sanity check (forces, drift, cell change)")
        item("7. Unsymmetrised force / drift check (ISYM=0 static: submit, then read)")
        item("8. Plot ionic convergence trajectories")
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed convergence tests"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # bail before prompting if there are no completed convergence tests
                    if not workflow.find_files(parent_dir, "converge_ready"):
                        print(
                            "No processed convergence tests (full_convergence_data.csv) "
                            f"found under '{parent_dir}'. Run 'Batch compute convergence "
                            "thresholds' (convergence sub-menu) first. Nothing to submit."
                        )
                        pause()
                        continue
                    # check if user wants to override kpoints with value
                    if get_confirm("Override convergence set with user values? (y/n): "):
                        kx = get_positive_int("Enter a new number for kx points: ")
                        ky = get_positive_int("Enter a new number for ky points: ")
                        kz = get_positive_int("Enter a new number for kz points: ")
                        encut = get_float("Enter a new value for planewave cutoff (eV): ")
                        conv_values = [kx, ky, kz, encut]
                        override = True
                    resources = prompt_job_resources()
                    workflow.batch_optimise_calc(
                        parent_dir,
                        override,
                        conv_values,
                        resources,
                    )

                    pause()
                case "2":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed convergence tests"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # bail before prompting if there are no completed optimisations
                    if not workflow.find_files(parent_dir, "opt"):
                        print(
                            "No completed optimisations (POSCAR.Opt) found under "
                            f"'{parent_dir}'. Nothing to reoptimise."
                        )
                        pause()
                        continue
                    incar_tag_change, incar_value_change = prompt_incar_changes()

                    resources = prompt_job_resources()
                    workflow.batch_reopt_calc(
                        parent_dir,
                        incar_tag_change,
                        incar_value_change,
                        resources,
                    )

                    pause()
                case "3":
                    cif_path = get_file_path(
                        "CIF to extract molecules or directory containing batch of CIFs"
                    )
                    if validate_file(cif_path, silent=False):
                        extract = setup_gas_confs
                    elif os.path.isdir(cif_path):
                        extract = batch_confs
                    else:
                        print("CIF does not exist.")
                        pause()
                        continue
                    # every question is asked before the molecules are
                    # extracted, so cancelling at any of them writes nothing
                    run_opt = get_confirm("Run optimisation on gas structure? (y/n): ")
                    if run_opt:
                        # ask to override conv values
                        if get_confirm(
                            "Override convergence set with user values (applies to files)? (y/n): "
                        ):
                            # gas molecules use a single k-point (gamma) per axis
                            encut = get_float(
                                "Enter a new value for planewave cutoff (eV): "
                            )
                            conv_values = [1, 1, 1, encut]
                            override = True
                        resources = prompt_job_resources()
                    extract(cif_path)
                    if run_opt:
                        if not workflow.find_files(cif_path, "gas"):
                            print(
                                "No gas-phase POSCARs (*.poscar) were produced from "
                                f"'{cif_path}'. Nothing to submit."
                            )
                            pause()
                            continue
                        print("running gas opt")
                        workflow.batch_gas_optimise_calc(
                            cif_path,
                            override,
                            conv_values,
                            resources,
                        )
                    pause()
                case "4":
                    print(
                        "Use this to re-run the gas references after changing an "
                        "energy-critical INCAR tag (e.g. IVDW) on the crystals, so the "
                        "lattice energies stay consistent."
                    )
                    parent_dir = get_valid_dir(
                        "Parent dir containing Gas_mols reference optimisations"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # bail before prompting if there are no gas optimisations to reopt
                    if not status_report.find_gas_optimisations(parent_dir):
                        print(
                            "No gas-phase optimisations (Gas_mols/1_*_optimisation) "
                            f"found under '{parent_dir}'. Nothing to reoptimise."
                        )
                        pause()
                        continue
                    incar_tag_change, incar_value_change = prompt_incar_changes()
                    resources = prompt_job_resources()
                    workflow.batch_gas_reopt_calc(
                        parent_dir,
                        incar_tag_change,
                        incar_value_change,
                        resources,
                    )
                    pause()
                case "5":
                    parent_dir = get_valid_dir("Parent dir containing the optimisations")
                    if parent_dir is None:
                        pause()
                        continue
                    rows = workflow.unfinished_optimisations(parent_dir)
                    if not rows:
                        print(
                            f"No unfinished optimisations under '{parent_dir}': each "
                            "structure's newest optimisation has finished (POSCAR.Opt) "
                            "or has not written a geometry (CONTCAR) to continue from."
                        )
                        pause()
                        continue
                    print(f"Unfinished optimisations under {parent_dir}:\n")
                    workflow.print_unfinished_optimisations(rows)
                    print()
                    print(output.wrap(
                        "gogophono cannot see the queue, so check these have stopped "
                        "(walltime or memory kill) before restarting them - a job "
                        "that is still running would end up optimising the same "
                        "structure twice. A long time since the last output usually "
                        "means it has stopped."
                    ))
                    picked = _pick_numbered(
                        len(rows),
                        "\nRestart which? Numbers (e.g. 1,3 or 2-4), 'all', or "
                        "blank for none: ",
                    )
                    if not picked:
                        print("Nothing restarted.")
                        pause()
                        continue
                    resources = prompt_job_resources()
                    workflow.batch_restart_optimisations(
                        [rows[i]["opt_dir"] for i in picked], resources
                    )
                    pause()
                case "6":
                    parent_dir = get_valid_dir("Parent dir containing the optimisations")
                    if parent_dir is None:
                        pause()
                        continue
                    workflow.batch_relaxation_check(parent_dir)
                    pause()
                case "7":
                    # two-step like the single-structure check: submit the ISYM=0
                    # static runs not done yet, read the finished ones
                    parent_dir = get_valid_dir("Parent dir containing the optimisations")
                    if parent_dir is None:
                        pause()
                        continue
                    overview = workflow.unsym_overview(parent_dir)
                    if overview is None:
                        pause()
                        continue
                    resources = None
                    ready = overview["ready"]
                    if ready:
                        print(
                            f"Not checked yet ({len(ready)}): "
                            + ", ".join(d.parent.name for d in ready)
                        )
                        print(output.wrap(
                            "The check is one ISYM=0 static VASP run per structure on "
                            "its relaxed geometry: submitted now, read the next time "
                            "this option is run."
                        ))
                        if get_confirm(f"\nSubmit the {len(ready)} check(s)? (y/n): "):
                            resources = prompt_job_resources()
                    workflow.batch_unsym_check(parent_dir, overview, resources)
                    pause()
                case "8":
                    parent_dir = get_valid_dir("Parent dir containing the optimisations")
                    if parent_dir is None:
                        pause()
                        continue
                    workflow.batch_plot_trajectories(parent_dir)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow optimisation menu.")
                    pause()


def workflow_phonon_menu():
    while True:
        clear_screen()
        menu_title("Workflow: Batch Phonons")
        section("Harmonic phonons")
        item("1. Batch phonopy setup + force calcs")
        item("2. Batch force sets + force constants")
        section("Stability & soft modes")
        item("3. Batch stability check (find structures with imaginary modes)")
        item("4. Follow soft modes (write distorted structures for unstable ones)")
        item("5. Superseded structures (list / restore / exclude again)")
        section("Recovery")
        item("6. Resubmit unfinished force calcs (failed, stopped or never started)")
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed optimisations"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # bail before prompting if there are no completed optimisations
                    if not workflow.find_files(parent_dir, "opt"):
                        print(
                            "No completed optimisations (POSCAR.Opt) found under "
                            f"'{parent_dir}'. Run 'Batch optimisation of converged "
                            "calcs' (optimisation sub-menu) first. Nothing to submit."
                        )
                        pause()
                        continue
                    # each structure's supercell is auto-sized from its own optimised
                    # lattice to reach this target edge length, so short cells get a
                    # larger multiplier and long cells a smaller one
                    target_length = get_float(
                        "Enter target minimum supercell length in Angstrom (e.g. 15): "
                    )
                    # optionally override specific structures with an explicit
                    # supercell via a CSV (structure,na,nb,nc)
                    override_map = None
                    if get_confirm(
                        "Provide a CSV of per-structure supercell overrides? (y/n): "
                    ):
                        csv_path = get_file_path(
                            "CSV of supercell overrides (structure,na,nb,nc)"
                        )
                        if validate_file(csv_path, silent=False):
                            override_map = workflow.load_supercell_overrides(csv_path)
                            print(f"Loaded {len(override_map)} supercell override(s).")
                        else:
                            print("CSV not found - auto-sizing every structure instead.")
                    # dry run prepares displacements/inputs/scripts without queueing,
                    # so a large batch can be validated before spending HPC time
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_phonopy_setup(
                        parent_dir,
                        target_length,
                        resources,
                        dry_run,
                        override_map,
                    )
                    pause()
                case "2":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed phonopy force calcs"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # runs phonopy locally (no HPC submission), so no resource prompt
                    workflow.batch_force_constants(parent_dir)
                    _pop_after(parent_dir)
                    pause()
                case "3":
                    parent_dir = get_valid_dir(
                        "Parent dir (one structure, or a folder of many)"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # local phonopy runs, unstable structures listed first + CSV
                    workflow.batch_stability_check(parent_dir, get_stability_mesh())
                    pause()
                case "4":
                    print(
                        "Each structure with a real soft mode is displaced along it "
                        "(largest move "
                        f"{SOFT_MODE_AMPLITUDE:g} A) and written as a "
                        "new structure folder beside it. Runs locally; nothing is "
                        "submitted."
                    )
                    parent_dir = get_valid_dir(
                        "Parent dir (one structure, or a folder of many)"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    exclude = get_confirm(
                        "Exclude each original from later batch stages (BORN, "
                        "phono3py, QHA, analysis) in favour of its distorted "
                        "structure? It can be restored later. (y/n): "
                    )
                    inherit = get_confirm(INHERIT_CONVERGENCE_PROMPT)
                    workflow.batch_follow_soft_modes(
                        parent_dir, exclude_original=exclude, inherit_convergence=inherit
                    )
                    pause()
                case "5":
                    parent_dir = get_valid_dir(
                        "Parent dir (one structure, or a folder of many)"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # lists only; both questions are answered before either
                    # change is made, so a cancel leaves the marks untouched
                    marked = workflow.batch_superseded(parent_dir)
                    included = workflow.soft_mode_replacements(parent_dir)
                    restore = exclude = None
                    if marked and get_confirm(
                        "Restore any of them to the batch stages? (y/n): "
                    ):
                        names = ask(
                            "Structure names to restore (space-separated), or 'all': "
                        ).split()
                        if names:
                            restore = "all" if names == ["all"] else names
                    if included and get_confirm(
                        "Exclude any included structure in favour of its soft-mode "
                        "distortion? (y/n): "
                    ):
                        names = ask(
                            "Structure names to exclude (space-separated), or 'all': "
                        ).split()
                        if names == ["all"]:
                            # 'all' means all of those listed above, not the
                            # ones being restored in this same step
                            names = [original.name for original, _ in included]
                        if names:
                            exclude = names
                    if restore is not None or exclude is not None:
                        workflow.batch_superseded(
                            parent_dir, restore=restore, exclude=exclude
                        )
                    pause()
                case "6":
                    # carry on force runs that stopped part way: only the
                    # unfinished displacements are resubmitted
                    _resubmit_force_runs_batch("phonopy")
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow phonon menu.")
                    pause()


def _workflow_batch_analysis(tasks, need_mesh=True, ask_projected=False):
    """Prompt for the shared batch-analysis inputs and run the chosen tasks.

    Every batch analysis option needs the parent directory; the mesh-based
    tasks (DOS/PDOS/thermal) share one sampling mesh, and the band+DOS plot can
    pair the bands with the projected DOS. Band-only and irreps runs skip the
    mesh prompt entirely.
    """
    parent_dir = get_valid_dir("Parent dir containing phonopy calculations")
    if parent_dir is None:
        return
    mesh = (20, 20, 20)
    mesh_overrides = None
    if need_mesh:
        # a single density length lets phonopy size the q-mesh per structure
        # from its own reciprocal lattice (n_i ~ length * |b_i|), so one value
        # suits a batch of differently sized cells; an explicit NxNxN applies
        # the same mesh to every structure regardless of cell size
        if get_confirm("Auto-size q-mesh per structure from a density length? (y/n): "):
            mesh = get_float("Enter mesh density length (e.g. 100): ")
        else:
            mesh_val = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
            mesh = (mesh_val, mesh_val, mesh_val)
        # optionally pin specific structures to an explicit mesh via a CSV,
        # mirroring the supercell override file at the phonon setup stage
        if get_confirm("Provide a CSV of per-structure mesh overrides? (y/n): "):
            csv_path = get_file_path("CSV of mesh overrides (structure,qa,qb,qc)")
            if validate_file(csv_path, silent=False):
                mesh_overrides = workflow.load_mesh_overrides(csv_path)
                print(f"Loaded {len(mesh_overrides)} mesh override(s).")
            else:
                print("CSV not found - using the shared mesh for every structure.")
    projected = False
    if ask_projected:
        projected = get_confirm("Use projected DOS (PDOS) alongside the bands? (y/n): ")
    workflow.batch_phonopy_analysis(parent_dir, tasks, mesh, projected, mesh_overrides)


def workflow_analysis_menu():
    # batch versions of the analysis-menu outputs: each option runs the same
    # phonopy post-processing as the interactive analysis menu, but for every
    # structure under a parent directory that has FORCE_SETS
    while True:
        clear_screen()
        menu_title("Workflow: Batch Analysis & Plotting")
        section("Phonon plots")
        item("1. Batch band plots")
        item("2. Batch DOS plots")
        item("3. Batch projected DOS (PDOS) plots")
        item("4. Batch band structure + DOS/PDOS plots")
        section("Phonon properties")
        item("5. Batch thermal properties")
        item("6. Batch irreducible representations (Gamma point)")
        item("7. Batch POP frequencies (recompute all; normally made automatically)")
        section("All at once")
        item("8. Batch ALL plots + thermal properties")
        section("Energetics")
        item("9. Batch lattice energies")
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    _workflow_batch_analysis(["band"], need_mesh=False)
                    pause()
                case "2":
                    _workflow_batch_analysis(["dos"])
                    pause()
                case "3":
                    _workflow_batch_analysis(["pdos"])
                    pause()
                case "4":
                    _workflow_batch_analysis(["band_dos"], ask_projected=True)
                    pause()
                case "5":
                    _workflow_batch_analysis(["thermal"])
                    pause()
                case "6":
                    _workflow_batch_analysis(["irreps"], need_mesh=False)
                    pause()
                case "7":
                    # Gamma-only average, so no mesh is needed; structures without a
                    # BORN file are skipped (the batch reports which)
                    if _ensure_spectroscopy():
                        _workflow_batch_analysis(["pop"], need_mesh=False)
                    pause()
                case "8":
                    # one shared mesh drives every mesh-based task per structure.
                    # POP is left out: it only applies to polar systems that have been
                    # through the BORN steps, so it has its own option above.
                    _workflow_batch_analysis(
                        ["band", "dos", "pdos", "band_dos", "thermal"],
                        ask_projected=True,
                    )
                    pause()
                case "9":
                    # report_lattice_energies already walks a whole parent dir
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    lattice_energy.report_lattice_energies(parent_dir)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow analysis menu.")
                    pause()


def workflow_born_menu():
    # batch counterpart of the interactive phonopy BORN sub-menu: submit the
    # dielectric/Born-charge calculation for every optimised structure at once
    while True:
        clear_screen()
        menu_title("Workflow: Batch BORN / dielectric")
        item("1. Batch submit BORN/dielectric calculations")
        item("2. Batch generate BORN files (after the jobs finish)")
        item(
            "3. Rebuild BORN from the converged dielectric mesh (after Branch B's "
            "dielectric\n   check is collected, Workflow 6 > 2)"
        )
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed phonopy setups"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # auto resolves per structure, so a batch mixing hybrid and
                    # semi-local INCARs gets the right method for each
                    method = prompt_born_method()
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_born_submit(parent_dir, resources, dry_run, method)
                    pause()
                case "2":
                    # one BORN per structure, read by phonopy, phono3py and the POP
                    # frequency alike; phono3py folders are refreshed with a copy
                    parent_dir = get_valid_dir(
                        "Parent dir containing finished BORN/dielectric calcs"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    workflow.batch_born_generate(parent_dir)
                    _pop_after(parent_dir)
                    pause()
                case "3":
                    parent_dir = get_valid_dir(
                        "Parent dir containing collected Branch B calcs"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    retire = _ask_retire_kappa(parent_dir)
                    if retire is None:
                        pause()
                        continue
                    workflow.batch_born_rebuild(parent_dir, retire_kappa=retire)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow BORN menu.")
                    pause()


def workflow_qha_menu():
    # batch counterpart of the interactive QHA sub-menu; the three stages run
    # across every optimised structure under the chosen parent directory
    while True:
        clear_screen()
        menu_title("Workflow: Batch Quasi-Harmonic Approximation (QHA)")
        item("1. Set up volumes & submit energy calcs")
        item("2. Set up & submit phonons for each volume")
        item("3. Process results & run QHA analysis")
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed optimisations"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    relax = get_confirm(
                        "Relax ions at each fixed volume (ISIF=4)? "
                        "y for low-symmetry/molecular, n for high-symmetry/static (y/n): "
                    )
                    smin = get_float("Enter minimum volume strain (%, e.g. -5): ")
                    smax = get_float("Enter maximum volume strain (%, e.g. 5): ")
                    npts = get_positive_int("Enter number of volumes (e.g. 11): ")
                    strains = _linspace_strains(smin, smax, npts)
                    if strains is None:
                        pause()
                        continue
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_qha_setup(parent_dir, strains, relax, resources, dry_run)
                    pause()
                case "2":
                    parent_dir = get_valid_dir("Parent dir containing QHA volume calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    # supercell auto-sized per structure from its optimised lattice
                    target_length = get_float(
                        "Enter target minimum supercell length in Angstrom (e.g. 15): "
                    )
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_qha_phonons(
                        parent_dir, target_length, resources, dry_run
                    )
                    pause()
                case "3":
                    parent_dir = get_valid_dir("Parent dir containing QHA phonon calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    mesh = get_positive_int("Enter sampling mesh (e.g. 20 for 20x20x20): ")
                    workflow.batch_qha_process(parent_dir, (mesh, mesh, mesh))
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow QHA menu.")
                    pause()


def _prompt_triplet_overrides(what, columns, loader):
    """Optionally load a structure,i,j,k override CSV; returns a dict or None."""
    if not get_confirm(f"Provide a CSV of per-structure {what} overrides? (y/n): "):
        return None
    csv_path = get_file_path(f"CSV of {what} overrides ({columns})")
    if validate_file(csv_path, silent=False):
        overrides = loader(csv_path)
        print(f"Loaded {len(overrides)} {what} override(s).")
        return overrides
    print("CSV not found - no overrides used.")
    return None


def workflow_phono3py_menu():
    # Branch A of the parallel stage: lattice thermal conductivity for every
    # structure whose harmonic phonons are done. Each option picks up only the
    # structures ready for it, so it can be re-run as jobs finish.
    while True:
        clear_screen()
        menu_title("Workflow: Batch phono3py (lattice thermal conductivity)")
        section("Force constants")
        item("1. Pair displacements + force calcs (needs harmonic FORCE_SETS)")
        item("2. Force constants (FORCES_FC3 -> fc2 / fc3)")
        section("Mesh convergence (RTA)")
        item("3. q-point convergence sweep (RTA)")
        item("4. Collect RTA sweep, select converged mesh, export kappa(T)")
        section("Production runs")
        item("5. Production run at the selected mesh (RTA / LBTE / Wigner)")
        item("6. Export production kappa(T) (LBTE / Wigner)")
        section("Recovery")
        item("7. Resubmit unfinished force calcs (failed, stopped or never started)")
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    parent_dir = get_valid_dir(
                        "Parent dir containing completed phonopy calcs"
                    )
                    if parent_dir is None:
                        pause()
                        continue
                    # the fc3 supercell is inherited from the harmonic run unless
                    # overridden; the pair cutoff keeps the displacement count down
                    override_map = _prompt_triplet_overrides(
                        "fc3 supercell", "structure,na,nb,nc",
                        workflow.load_supercell_overrides,
                    )
                    cutoff = None
                    if get_confirm(
                        "Set a cutoff pair distance to cut the displacement count? "
                        "(y/n): "
                    ):
                        cutoff = get_float("Enter cutoff pair distance (Angstrom): ")
                    allow_unstable = get_confirm(
                        "Include structures with imaginary harmonic modes? n skips "
                        "and lists them (y/n): "
                    )
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_phono3py_setup(
                        parent_dir,
                        resources,
                        dry_run,
                        override_map,
                        cutoff_pair_distance=cutoff,
                        allow_unstable=allow_unstable,
                    )
                    pause()
                case "2":
                    parent_dir = get_valid_dir("Parent dir containing phono3py calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    workflow.batch_phono3py_force_constants(parent_dir)
                    pause()
                case "3":
                    parent_dir = get_valid_dir("Parent dir containing phono3py calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    # the same prompt as the interactive sweep; each structure's
                    # meshes are scaled to its own cell at submission
                    sizes = _prompt_sweep_sizes()
                    if not sizes:
                        pause()
                        continue
                    allow_no_nac = get_confirm(
                        "Run gapped structures that have no BORN file WITHOUT NAC? n "
                        "skips and lists them (y/n): "
                    )
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_kappa_submit(
                        parent_dir,
                        resources,
                        sizes=sizes,
                        dry_run=dry_run,
                        mode="rta",
                        allow_no_nac=allow_no_nac,
                    )
                    pause()
                case "4":
                    parent_dir = get_valid_dir("Parent dir containing phono3py calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    temp, check_temps = _prompt_kappa_temperatures()
                    tolerance = DEFAULT_KAPPA_TOLERANCE_PCT
                    if not get_confirm(
                        f"Converged = within {tolerance:g}% of every denser mesh. "
                        "Keep that tolerance? (y/n): "
                    ):
                        tolerance = get_float("Tolerance (%): ")
                    allow_partial = _ask_allow_partial(parent_dir, "kappa")
                    workflow.batch_kappa_collect(
                        parent_dir,
                        temp,
                        tolerance_pct=tolerance,
                        check_temperatures=check_temps,
                        allow_partial=allow_partial,
                    )
                    pause()
                case "5":
                    parent_dir = get_valid_dir("Parent dir containing phono3py calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    mode = _prompt_treatment()
                    if mode is None:
                        pause()
                        continue
                    if mode == "rta":
                        print(
                            "NOTE: the RTA sweep already contains the selected mesh - "
                            "this only re-runs it (skipped where the file exists)."
                        )
                    mesh_overrides = _prompt_triplet_overrides(
                        "q-mesh", "structure,qa,qb,qc", workflow.load_mesh_overrides
                    )
                    allow_no_nac = get_confirm(
                        "Run gapped structures that have no BORN file WITHOUT NAC? n "
                        "skips and lists them (y/n): "
                    )
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_kappa_submit(
                        parent_dir,
                        resources,
                        sizes=None,
                        dry_run=dry_run,
                        mode=mode,
                        allow_no_nac=allow_no_nac,
                        mesh_overrides=mesh_overrides,
                    )
                    pause()
                case "6":
                    # RTA is exported by option 4 alongside its mesh selection;
                    # this is for the single LBTE / Wigner runs from option 5
                    parent_dir = get_valid_dir("Parent dir containing phono3py calcs")
                    if parent_dir is None:
                        pause()
                        continue
                    choice = ask("Treatment: 1 LBTE, 2 Wigner [1]: ").strip() or "1"
                    mode = {"1": "lbte", "2": "wigner"}.get(choice)
                    if mode is None:
                        print("ERROR: choose 1 or 2.")
                        pause()
                        continue
                    temp = get_float("Temperature for the summary column (K, e.g. 300): ")
                    workflow.batch_kappa_export(parent_dir, mode, temp)
                    pause()
                case "7":
                    # carry on pair-displacement force runs that stopped part
                    # way: only the unfinished displacements are resubmitted
                    _resubmit_force_runs_batch("phono3py")
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow phono3py menu.")
                    pause()


def workflow_electrical_menu():
    # Branch B: batch counterpart of the electrical property menu. The band
    # structure, band gap and tensor calculations run on each optimised cell, in
    # parallel with phono3py; the dielectric check starts from the BORN run (4).
    while True:
        clear_screen()
        menu_title("Workflow: Batch Electrical Properties (Branch B)")
        section("Calculations (each skips structures already done or queued)")
        item(
            "1. Batch submit (band structure, elastic, deformation, dielectric; "
            "HSE06 gap\n   on request)"
        )
        section("Results")
        item("2. Batch collect + write AMSET material settings")
        item("3. Status per structure")
        print(
            "\n The dielectric check needs the BORN run set up (Workflow 4 > 1).\n"
            " The POP frequency for AMSET comes from the phonons + BORN (Workflow "
            "3 + 4), not\n from here: it is made automatically once both are done, "
            "and option 2 puts it\n in the AMSET settings."
        )
        item("\nq. Back to workflow menu")
        choice = menu_choice("\nChoose an option: ")

        with cancellable():
            match choice:
                case "1":
                    parent_dir = get_valid_dir("Parent dir containing optimised structures")
                    if parent_dir is None:
                        pause()
                        continue
                    properties = _prompt_electrical_properties()
                    if properties is None:
                        pause()
                        continue
                    if "deformation" in properties and not _ensure_amset(
                        "create the strained cells for the deformation runs"
                    ):
                        # only the deformation runs need AMSET: submit the
                        # rest now, and the deformation runs once it is set up
                        properties = tuple(
                            p for p in properties if p != "deformation"
                        )
                        if not properties:
                            pause()
                            continue
                        print(
                            "Deformation runs left out (they need AMSET); "
                            "submitting: "
                            + ", ".join(electrical.PROPERTY_NAMES[p] for p in properties)
                            + ". Run this again once AMSET is set up - finished "
                            "and queued runs are skipped."
                        )
                    allow_unstable, allow_unchecked = _ask_branch_b_holds(parent_dir)
                    dry_run = get_confirm(
                        "Dry run (prepare inputs but do NOT submit)? (y/n): "
                    )
                    resources = prompt_job_resources()
                    workflow.batch_electrical_submit(
                        parent_dir, resources, dry_run, properties,
                        allow_unstable=allow_unstable,
                        allow_unchecked=allow_unchecked,
                    )
                    pause()
                case "2":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    # wavefunction.h5 and deformation.h5 need AMSET; the
                    # elastic and dielectric results are read without it
                    _ensure_amset(
                        "build wavefunction.h5 and deformation.h5", optional=True
                    )
                    _pop_after(parent_dir)
                    workflow.batch_electrical_collect(parent_dir)
                    pause()
                case "3":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    for struct_dir in workflow._optimised_structure_dirs(parent_dir):
                        print(f"\n=== {struct_dir.name}")
                        electrical.report_status(find_opt_final(struct_dir))
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow electrical menu.")
                    pause()


def workflow_menu():
    # The zT pipeline: convergence -> optimisation -> harmonic phonons must go
    # in series, each waiting on the HPC jobs of the one before. The dielectric
    # run only needs the phonon folder that 3's setup creates, so it is queued
    # alongside the phonon force calcs rather than after them. After that it
    # branches: phono3py (kappa_lattice) and the electrical property stage need
    # nothing from each other and run in parallel. AMSET then takes the values
    # from both, plus the POP frequency, which is a phonon property (3 + 4).
    while True:
        clear_screen()
        menu_title("Workflow Menu (high-throughput)")
        section("In series (each waits on the one before)")
        item("1. Batch convergence (CIFs / POSCARs / thresholds / magnetic screen)")
        item("2. Batch optimisation (optimise / reoptimise / gas)")
        item(
            "3. Batch phonons (displacements + forces / force constants / "
            "stability check / follow soft modes)"
        )
        section("Alongside 3 (submit once 3's setup has made the phonon folders)")
        item("4. Batch BORN / dielectric (submit / generate BORN)")
        print(
            "    The POP frequency AMSET needs is made automatically, in seconds, "
            "once both\n    3 (FORCE_SETS) and 4 (BORN) are done."
        )
        section("In parallel (after 3 and 4)")
        item("5. Branch A: batch phono3py (lattice thermal conductivity)")
        item(
            "6. Branch B: batch electrical properties (band gap, elastic, "
            "deformation, dielectric)"
        )
        section("Final (needs both branches and the POP frequency)")
        item("7. AMSET transport (interpolation convergence + production, then zT)")
        section("Extra stages")
        item("8. Batch quasi-harmonic approximation (QHA)")
        item("9. Batch analysis & plotting")
        section("Result")
        item(
            "z. zT figure (zT tables + contour figure: materials, layout, width, "
            "fonts, colours)"
        )
        section("Reporting & housekeeping")
        item("s. Batch results summary (CSV, incl. the zT stages and AMSET readiness)")
        item("c. Batch cleanup (reclaim disk)")
        item(
            "p. Check calculation progress (a checklist per structure: done, "
            "running, what to run next)"
        )
        item("\nq. Return to main menu")
        choice = menu_choice("\nChoose a workflow menu option: ")

        with cancellable():
            match choice:
                case "1":
                    workflow_convergence_menu()
                case "2":
                    workflow_optimisation_menu()
                case "3":
                    workflow_phonon_menu()
                case "4":
                    workflow_born_menu()
                case "5":
                    workflow_phono3py_menu()
                case "6":
                    workflow_electrical_menu()
                case "7":
                    workflow_amset_menu()
                case "8":
                    workflow_qha_menu()
                case "9":
                    workflow_analysis_menu()
                case "z":
                    zt_menu.zt_figure_menu()
                case "s":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    # the stability check recomputes a phonon mesh per structure, so
                    # it is opt-in - and only offered once some structure has
                    # computed phonons (FORCE_SETS) to check
                    check_stability = workflow.any_phonons_computed(
                        parent_dir
                    ) and get_confirm(
                        "Include a phonon stability check per structure with "
                        "computed phonons? (slower) (y/n): "
                    )
                    workflow.batch_results_summary(parent_dir, check_stability)
                    pause()
                case "c":
                    print(
                        "\n*** WARNING: this permanently deletes VASP scratch files "
                        "(WAVECAR, CHGCAR, ...) throughout the folder tree. ***"
                    )
                    print(
                        "vasprun.xml, OUTCAR, CONTCAR/POSCAR.Opt and FORCE_SETS are "
                        "kept, but the deletion CANNOT be undone. Only run this once a "
                        "batch is finished and you no longer need to restart any run."
                    )
                    parent_dir = get_valid_dir("Parent dir to clean")
                    if parent_dir is None:
                        pause()
                        continue
                    # preview first, then require explicit confirmation
                    paths, _ = housekeeping.preview_cleanup(parent_dir)
                    if paths and get_confirm(
                        "Delete these scratch files across the whole tree? "
                        "This cannot be undone. (y/n): "
                    ):
                        workflow.batch_cleanup(parent_dir, confirmed=True)
                    else:
                        print("Nothing deleted.")
                    pause()
                case "p":
                    parent_dir = get_valid_dir("Parent dir containing calculations")
                    if parent_dir is None:
                        pause()
                        continue
                    status_report.report_progress(parent_dir)
                    pause()
                case "q":
                    break
                case _:
                    print("\nERROR: Invalid choice in workflow menu.")
                    pause()


# main menu options mapped to the submenu they launch. The batch workflow is
# the main route - it takes one structure's folder as readily as a folder of
# many - so it leads; the per-structure menus are the toolbox for inspecting
# and fixing a single structure.
MAIN_MENU_ITEMS = {
    "w": ("Workflow", workflow_menu),
    "1": ("Convergence", convergence_menu),
    "2": ("Optimisation", optimisation_menu),
    "3": ("Phonopy", phonopy_menu),
    "4": ("Phono3py", phono3py_menu),
    "5": ("Electrical properties", electrical_menu),
    "6": ("Analysis", analysis_menu),
    "t": ("Tools", tools_menu),
    "z": ("zT figure", lambda: zt_menu.zt_figure_menu()),
}
# the old numbers for Workflow and Tools, still accepted so existing muscle
# memory works
MAIN_MENU_ALIASES = {"8": "w", "7": "t"}
# column width for the two-column rows
_MAIN_MENU_COL = 26


def _two_columns(left, right):
    print(f" {left:<{_MAIN_MENU_COL}}{right}")


def _print_main_menu_items(
    struct_mode, mag_state, output_state, pot_state, cell_state=None
):
    """The main menu: workflow first, then the single-structure toolbox, then
    the lettered tools/settings. Numbers launch stage menus; letters are
    everything else, all lower case."""
    print(
        "\n w. Workflow - run stages over one structure or a folder of many "
        "(recommended)"
    )
    print(" z. zT figure - draw and customise the contour figure (the end result)")
    print("\n Single structure - inspect, fix, one-off runs")
    single = [str(n) for n in range(1, 7)]
    half = len(single) // 2
    for left, right in zip(single[:half], single[half:]):
        _two_columns(
            f"{left}. {MAIN_MENU_ITEMS[left][0]}",
            f"{right}. {MAIN_MENU_ITEMS[right][0]}",
        )
    print()
    _two_columns(f"t. {MAIN_MENU_ITEMS['t'][0]}", f"m. Operation mode ({struct_mode})")
    _two_columns(f"s. Magnetism ({mag_state})", f"p. Potentials ({pot_state})")
    if cell_state is None:
        cell_state = symmetry.get_cell()
    _two_columns(
        f"v. Output ({output_state})",
        f"c. Cell & +U ({cell_state}, +U {symmetry.get_hubbard()})",
    )
    print("\n j. Your jobs in the queue (j works in every menu)")
    print(" q. Exit")
    # register the options so choosing one clears the menu away (q exits)
    for key, (label, _) in MAIN_MENU_ITEMS.items():
        register(key, label)
    register("m", "Operation mode")
    register("s", "Magnetism")
    register("p", "Potentials")
    register("v", "Output")
    register("c", "Cell")


def _standardised(poscar_path):
    """Symmetrise a POSCAR the user picked to run directly; False if it cannot be.

    The convergence test does this for the usual route; this covers the manual
    routes that skip it. None (no POSCAR picked) is fine.
    """
    if poscar_path is None or not validate_file(poscar_path):
        return True
    try:
        symmetry.prepare_structure(poscar_path)
    except symmetry.SymmetryError as exc:
        print(f"ERROR: could not standardise {poscar_path}: {exc}")
        return False
    return True


def cell_menu():
    """Choose the default cell, tolerance, +U and magnetic screen."""
    current = symmetry.get_cell()
    print(
        f"\nEvery structure is symmetrised before its first calculation. Default "
        f"cell: {symmetry.CELL_NAMES[current]} ({current}); tolerance "
        f"{symmetry.get_symprec():g} A; +U {symmetry.get_hubbard()}; magnetic "
        f"screen {'on' if magnetic_screen.get_enabled() else 'off'}."
    )
    print("  [conv]   - standard conventional cell (default)")
    print("  [prim]   - standard primitive cell (fewer atoms, cheaper runs)")
    print("  [input]  - the input's own cell and setting (e.g. Pbnm), symmetrised in place")
    print("  [tol]    - change the symmetry tolerance")
    print("  [u]      - switch automatic +U (MP values, oxides/fluorides) on/off")
    print("  [screen] - switch the magnetic order screen on/off")
    print(
        "  A magnetic order is always kept: the cell is never smaller than the "
        "magnetic cell.\n  structure.yaml files override this per structure or "
        "batch (Tools -> 'Write a structure.yaml template')."
    )
    print("  [Enter] Cancel")
    sub = ask("Choose: ").strip().lower()
    new_cell = {
        "conv": "conventional", "conventional": "conventional",
        "prim": "primitive", "primitive": "primitive",
        "input": "input",
    }.get(sub)
    if new_cell:
        symmetry.set_cell(new_cell)
        print(
            f"Default cell set to {symmetry.CELL_NAMES[new_cell]} ({new_cell}). "
            "Applies to structures without a convergence test from now on."
        )
    elif sub == "tol":
        value = ask("Symmetry tolerance in Angstrom (e.g. 1e-3): ").strip()
        try:
            symmetry.set_symprec(value)
        except ValueError:
            print(f"'{value}' is not a positive number; tolerance unchanged.")
        else:
            print(f"Symmetry tolerance set to {symmetry.get_symprec():g} A.")
    elif sub == "u":
        symmetry.set_hubbard("off" if symmetry.get_hubbard() == "auto" else "auto")
        print(
            f"Automatic +U is now {symmetry.get_hubbard()}. Applies to structures "
            "without a convergence test from now on (a structure keeps one U "
            "through all its stages)."
        )
    elif sub == "screen":
        magnetic_screen.set_enabled(not magnetic_screen.get_enabled())
        state = "on" if magnetic_screen.get_enabled() else "off"
        print(
            f"Magnetic order screen is now {state}."
            + ("" if magnetic_screen.get_enabled() else
               " Magnetic materials start ferromagnetic, as before.")
        )


def potential_menu():
    """Choose which of VASP's recommended potential tables new POTCARs use."""
    current = accuracy.get_accuracy()
    print(
        f"\nPseudopotentials for new POTCARs. Currently "
        f"{accuracy.ACCURACY_NAMES[current]} ({current})."
    )
    pot_set = None
    pot_dir = None
    try:
        config = get_config()
        pot_dir = config.get("pot_dir", "")
        potcar_select.load_config_overrides(config)
        pot_set = potcar_select.pot_set_from_config(config)
        print(f"Potential set: {pot_set.label}, from pot_dir '{pot_dir}'.")
        for note in pot_set.notes:
            print(f"  {note}")
    except Exception as exc:  # unregistered host, bad pot_set override, ...
        print(f"Potential set: could not be worked out ({exc}).")
    # what each choice means depends on the set: potpaw.54 has no reference
    # table, so its high-accuracy option is its GW table
    on_54 = pot_set is not None and pot_set.version == "54"
    descriptions = {
        "standard": "standard DFT: relaxations, phonons, transport (default)",
        "gw": "many unoccupied states: optics, GW (VASP's GW table)",
        "high": (
            "VASP's GW table (_GW potentials; potpaw.54 has no reference table)"
            if on_54
            else "VASP's reference table: hard _h/_GW potentials, much more expensive"
        ),
    }
    keys = {"standard": "s", "gw": "u", "high": "h"}
    options = (
        potcar_select.accuracy_options(pot_set)
        if pot_set is not None
        else accuracy.VALID_ACCURACY
    )
    if current not in options:
        print(
            f"  ({accuracy.ACCURACY_NAMES[current]} is not offered for "
            f"{pot_set.label}; it uses the GW table, as high accuracy does.)"
        )
    for option in options:
        label = accuracy.ACCURACY_SHORT[option]
        print(f"  [{keys[option]}] {label:<18}- {descriptions[option]}")
    overrides = accuracy.get_overrides()
    from_config = accuracy.get_config_overrides()
    print("\n  [e] Hand-pick the potential for one or more elements")
    if overrides:
        print("  [c] Clear all hand-picked potentials")
        print(
            "  Hand-picked (used instead of the above): "
            + ", ".join(
                f"{el} -> {name}"
                + (" (config)" if from_config.get(el) == name else "")
                for el, name in overrides.items()
            )
        )
    print("  [Enter] Cancel")
    sub = ask("Choose: ").strip().lower()
    if sub == "e":
        if pot_set is None:
            print("Cannot list potentials without a pot_dir for this system.")
        else:
            pick_element_potentials(pot_set, pot_dir)
        return
    if sub == "c" and overrides:
        accuracy.clear_override()
        print("Hand-picked potentials cleared - every element uses the recommendation.")
        if from_config:
            print(
                "This is for this session only: the config's pot_overrides ("
                + ", ".join(from_config)
                + ") apply again when gogophono restarts."
            )
        return
    # the letters, plus the names spelled out
    aliases = {
        "s": "standard", "standard": "standard",
        "u": "gw", "gw": "gw", "unoccupied": "gw",
        "h": "high", "high": "high", "r": "high", "reference": "high",
    }
    new_accuracy = aliases.get(sub)
    if new_accuracy not in options:
        if sub:
            print(f"'{sub}' is not one of the options.")
        return
    accuracy.set_accuracy(new_accuracy)
    print(
        f"Potentials set to {accuracy.ACCURACY_NAMES[new_accuracy]} "
        f"({new_accuracy}). Applies to POTCARs built from now on. Existing POTCARs "
        "are kept: to change a structure's, delete its POTCAR and rerun its "
        "convergence test (ENCUT is converged for the POTCAR it ran with)."
    )
    if pot_set is not None:
        _, notes = potcar_select.choose_potentials([], pot_set, new_accuracy)
        for note in notes:
            print(note)
    if overrides:
        print(
            "Hand-picked potentials still apply to "
            + ", ".join(overrides)
            + " ([c] in this menu clears them)."
        )


def pick_element_potentials(pot_set, pot_dir):
    """Hand-pick, element by element, which potential in pot_dir new POTCARs use.

    Lists every potential folder for each element (with its valence electrons
    and ENMAX from the POTCAR header), marking VASP's recommendation for the
    current accuracy. A pick holds for the rest of the session, whatever the
    accuracy, until reverted here or cleared.
    """
    elements = potcar_select.parse_elements(
        ask("Elements (e.g. 'Sn Se', or a formula like SnSe2): ")
    )
    if not elements:
        print("No elements given.")
        return
    current_accuracy = accuracy.get_accuracy()
    for element in elements:
        options = potcar_select.available_potentials(pot_dir, element)
        if not options:
            print(f"\n{element}: no potentials found in '{pot_dir}'.")
            continue
        (recommended,), _ = potcar_select.choose_potentials(
            [element], pot_set, current_accuracy
        )
        picked = accuracy.get_overrides().get(element)
        print(f"\n{element}: potentials in {pot_dir}")
        for number, (name, valence, enmax) in enumerate(options, start=1):
            valence_text = f"{valence:g} e-" if valence is not None else "? e-"
            enmax_text = f"ENMAX {enmax:g} eV" if enmax is not None else "ENMAX ?"
            marks = []
            if name == recommended:
                marks.append(f"recommended, {accuracy.ACCURACY_SHORT[current_accuracy]}")
            if name == picked:
                marks.append("hand-picked")
            mark_text = f"  ({'; '.join(marks)})" if marks else ""
            print(f"  [{number:>2}] {name:<12} {valence_text:<7} {enmax_text}{mark_text}")
        if recommended not in {name for name, _, _ in options}:
            print(f"  (the recommended {recommended} is not in this folder)")
        print("  [r] Use the recommended potential")
        print("  [Enter] Keep the current choice")
        pick = ask(f"Potential for {element}: ").strip().lower()
        if pick == "r":
            accuracy.clear_override(element)
            print(f"{element}: back to the recommendation ({recommended}).")
            if element in accuracy.get_config_overrides():
                print(
                    f"  (for this session - the config's pot_overrides sets {element} "
                    "again on restart)"
                )
        elif pick.isdigit() and 1 <= int(pick) <= len(options):
            name = options[int(pick) - 1][0]
            accuracy.set_override(element, name)
            print(f"{element}: using {name} for POTCARs built from now on.")
            if element not in accuracy.get_config_overrides():
                print(
                    f"  (this session only - add '{element}: {name}' under "
                    "pot_overrides in your workflow_config.yaml to keep it)"
                )
        elif pick:
            print(f"'{pick}' is not one of the options - {element} unchanged.")
    print(
        "\nExisting POTCARs are kept: delete a structure's POTCAR and rerun its "
        "convergence test to use the new choice."
    )


def main_menu():
    global struct_mode
    while True:
        clear_screen()
        print("\n=== Main Menu ===")
        menu_title("Main Menu", show=False)
        mag_state = magnetism.get_magnetism()
        output_state = "silent" if output.is_silent() else "verbose"
        pot_state = accuracy.ACCURACY_SHORT[accuracy.get_accuracy()]
        if accuracy.get_overrides():
            pot_state += f", {len(accuracy.get_overrides())} hand-picked"
        _print_main_menu_items(struct_mode, mag_state, output_state, pot_state)
        # top level: Esc just redraws, Ctrl+C quits (see main)
        choice = menu_choice("\nSelect an option: ", back=None)
        choice = MAIN_MENU_ALIASES.get(choice, choice)

        with cancellable():
            if choice in MAIN_MENU_ITEMS:
                MAIN_MENU_ITEMS[choice][1]()
            elif choice == "m":
                print(f"\nCurrent mode: {mode.SETTING_NAMES[struct_mode]} ({struct_mode}).")
                print(
                    "  [a] auto  - detect mol/mat from each structure at submission "
                    "(default)"
                )
                print("  [mol]     - force molecular-crystal INCAR defaults")
                print("  [mat]     - force extended-material INCAR defaults")
                print("  [d] Detect recommended mode from a structure file (preview)")
                print("  [Enter] Cancel")
                sub = ask("Choose: ").strip().lower()
                # the mode names themselves are the keys; the old single letters
                # (m = mol, t = mat) are still accepted for muscle memory
                new_setting = {
                    "a": "auto", "auto": "auto",
                    "mol": "mol", "m": "mol",
                    "mat": "mat", "t": "mat",
                }.get(sub)
                if new_setting:
                    struct_mode = new_setting
                    # propagate the choice to the single control point
                    mode.set_mode_setting(struct_mode)
                    if struct_mode == "auto":
                        print(
                            "Operation mode set to auto - mol/mat is detected from "
                            "each structure when a calculation is submitted."
                        )
                    else:
                        print(
                            f"Operation mode pinned to {mode.MODE_NAMES[struct_mode]} "
                            f"({struct_mode}). Default INCAR values have changed."
                        )
                elif sub == "d":
                    struct_path = get_file_path("POSCAR or CIF to analyse")
                    if validate_file(struct_path, silent=False):
                        check_mode_recommendation(struct_path)
                    else:
                        print("Structure file does not exist.")
                pause()
            elif choice == "s":
                current = magnetism.get_magnetism()
                print(
                    f"\nMagnetism treatment for generated INCARs. Currently "
                    f"{magnetism.MAGNETISM_NAMES[current]} ({current})."
                )
                print("  [a] auto  - detect from composition (default)")
                print("  [off]     - force non-magnetic (ISPIN=1, no MAGMOM)")
                print("  [on]      - force spin-polarised (ISPIN=2 + MAGMOM)")
                print("  [Enter] Cancel")
                sub = ask("Choose: ").strip().lower()
                # setting names as keys, as in the mode menu; the old letters
                # (o = off, n = on) are still accepted
                new_mag = {
                    "a": "auto", "auto": "auto",
                    "off": "off", "o": "off",
                    "on": "on", "n": "on",
                }.get(sub)
                if new_mag:
                    magnetism.set_magnetism(new_mag)
                    print(
                        f"Magnetism treatment set to "
                        f"{magnetism.MAGNETISM_NAMES[new_mag]} ({new_mag}). "
                        "Applies to INCARs generated from now on."
                    )
                pause()
            elif choice == "p":
                potential_menu()
                pause()
            elif choice == "c":
                cell_menu()
                pause()
            elif choice == "v":
                # flip verbosity via the single control point; this also (un)mutes
                # the benign ase/pymatgen CIF warnings
                output.set_silent(not output.is_silent())
                new_state = "silent" if output.is_silent() else "verbose"
                print(f"Output is now {new_state}.")
                pause()
            elif choice == "q":
                print("Exiting program.")
                break
            else:
                print("ERROR: Invalid selection in main menu.")
                pause()


# Run the full menu system
def _seed_pot_overrides():
    """Apply the config's pot_overrides before the first menu is drawn, so the
    main menu's hand-picked count is right; pause if there is a problem to
    read before the screen is cleared."""
    try:
        config = get_config()
    except Exception:
        # unregistered host: reported when a job script is first written
        return
    if config and potcar_select.load_config_overrides(config):
        pause()


def main():
    try:
        # j shows the queue from any menu, so checking on jobs never means
        # leaving the program
        register_global_key("j", hpc.show_queue)
        _seed_pot_overrides()
        main_menu()
    except KeyboardInterrupt:
        # Ctrl+C: at a question anywhere in the menus (prompts.Quit, after the
        # current option's changes were reversed), or while an option was
        # running - either way, leave without a traceback
        print("\nExiting program.")
