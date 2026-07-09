"""Read-only progress reporting for gogophono calculation batches.

Given a parent directory, this walks the structure folders produced by the
workflow and summarises how far each has progressed through the pipeline:

    convergence test  ->  threshold processing  ->  structure optimisation

Nothing here writes or submits anything; it only inspects the files/folders each
stage leaves behind:

* ``0_convergence_test/convergence_test.csv`` -- one row per completed
  ``(cutoff, k-mesh)`` test written by ``templates/python_jobs/run_conv.py``.
* ``0_convergence_test/{INCAR_CONV,KPOINTS_CONV}`` -- written once the
  convergence data have been processed and k-points/ENCUT selected.
* ``1_structure_optimisation/POSCAR.Opt`` -- written by ``run_opt.py`` when the
  optimisation converges; ``Opt-NNN`` folders are the per-restart run dirs.

Gas-phase reference molecules are reported separately: they skip convergence
entirely (they only provide a baseline energy for lattice-energy calculations)
and just run an optimisation, living in ``Gas_mols/1_<mol>_optimisation``.
"""

import math
from pathlib import Path

import gogophono.tools.vasp_parse as vp
from gogophono.convergence.conv_process import get_conv_val
from gogophono.io_menu.file_validation import validate_conv_dir, validate_opt_dir

CONV_DIR_NAME = "0_convergence_test"
OPT_DIR_NAME = "1_structure_optimisation"
PHON_DIR_NAME = "2_phonopy_calcs"
GAS_DIR_NAME = "Gas_mols"
CONV_CSV_NAME = "convergence_test.csv"

# Parameter sweep constants mirrored from templates/python_jobs/run_conv.py so we
# can report convergence as "completed / total tests". Keep in sync with that
# script; if it can't be reproduced we fall back to "total unknown".
_CUTOFF_STEP = 50.0
_CUTOFF_MAX = 1000.0
_KSPACING_MAX_MIN = (1.250, 0.100)


def find_structures(parent_dir):
    """Return the structure folders under ``parent_dir`` (those containing a
    ``0_convergence_test`` directory), sorted by name."""
    parent = Path(parent_dir)
    struct_dirs = {
        conv.parent for conv in parent.rglob(CONV_DIR_NAME) if conv.is_dir()
    }
    return sorted(struct_dirs, key=lambda d: d.name)


def _count_csv_rows(csv_path):
    """Number of data rows (non-empty lines minus the header) in a CSV."""
    with open(csv_path, "r") as handle:
        non_empty = sum(1 for line in handle if line.strip())
    return max(0, non_empty - 1)


def convergence_total(conv_dir):
    """Total number of ``(cutoff, k-mesh)`` tests a full convergence run performs
    for the structure in ``conv_dir``. Mirrors ``run_conv.py``; returns ``None``
    if it cannot be determined (missing POSCAR/POTCAR, parse error, ...)."""
    conv_dir = Path(conv_dir)
    poscar, potcar = conv_dir / "POSCAR", conv_dir / "POTCAR"
    if not (poscar.is_file() and potcar.is_file()):
        return None
    try:
        # run_conv.py uses the POTCAR's max ENMAX as the lowest cutoff to test,
        # rounded up to a whole step, then steps up to _CUTOFF_MAX.
        _, enmax = vp.get_default_cutoffs_from_potcar(str(potcar))
        cutoff_min = _CUTOFF_STEP * math.ceil(enmax / _CUTOFF_STEP)
        n_cutoffs = (
            int(math.floor((_CUTOFF_MAX + 1.0e-5 - cutoff_min) / _CUTOFF_STEP)) + 1
        )

        b_v, b_norm = vp.get_reciprocal_lattice_vectors_from_poscar(str(poscar))
        k_max, k_min = max(_KSPACING_MAX_MIN), min(_KSPACING_MAX_MIN)
        kpt_meshes = vp.generate_kpoint_meshes(b_v, b_norm, k_max, k_min)

        # cutoffs are swept at the first k-mesh, then k-meshes at the first cutoff
        n_tests = n_cutoffs + len(kpt_meshes) - 1
        return n_tests if n_tests > 0 else None
    except Exception:
        return None


def convergence_status(conv_dir):
    """Return ``(text, done, total)`` describing the convergence run."""
    csv_path = Path(conv_dir) / CONV_CSV_NAME
    if not csv_path.is_file():
        return ("queued / no output yet", 0, None)

    done = _count_csv_rows(csv_path)
    total = convergence_total(conv_dir)
    if total is None:
        return (f"running - {done} tests done (total unknown)", done, None)
    if done >= total:
        return (f"COMPLETE ({done}/{total} tests)", done, total)
    pct = int(round(100 * done / total))
    return (f"running ({done}/{total} tests, {pct}%)", done, total)


def processing_status(conv_dir):
    """Return text describing whether k-points/ENCUT have been selected."""
    if not validate_conv_dir(conv_dir):  # silent by default
        return "pending"
    try:
        kx, ky, kz, encut = get_conv_val(conv_dir)
        return f"DONE - k-points {kx}x{ky}x{kz}, ENCUT {encut} eV"
    except Exception:
        return "DONE"


def opt_dir_status(opt_dir):
    """Return text describing the optimisation in ``opt_dir`` (the folder that
    holds ``POSCAR.Opt``/``Opt-NNN`` directly). Shared by crystal-structure and
    gas-phase optimisations."""
    opt_dir = Path(opt_dir)
    if not opt_dir.is_dir():
        return "not started"
    if validate_opt_dir(opt_dir):  # POSCAR.Opt present and non-empty
        return "COMPLETE"
    cycles = list(opt_dir.glob("Opt-*"))
    if cycles:
        return f"running (restart cycle {len(cycles)})"
    return "queued / no output yet"


def optimisation_status(struct_dir):
    """Return text describing a crystal structure's optimisation."""
    return opt_dir_status(Path(struct_dir) / OPT_DIR_NAME)


def _count_displacements(phon_dir):
    """Number of displaced supercells (POSCAR-XXX) written by ``phonopy -d``."""
    return sum(
        1
        for p in Path(phon_dir).glob("POSCAR-*")
        if p.name.split("-")[-1].isdigit()
    )


def _count_completed_forces(phon_dir):
    """Number of displacement force runs (disp-XXX) that finished cleanly.

    Mirrors the force-set collection: each displacement runs VASP in its own
    ``disp-XXX`` folder, so a completed run leaves a finished OUTCAR there.
    """
    completed = 0
    for d in Path(phon_dir).glob("disp-*"):
        if d.is_dir() and d.name.split("-")[-1].isdigit():
            if vp.check_complete(d / "OUTCAR") != -1:
                completed += 1
    return completed


def phonopy_status(struct_dir):
    """Return a dict describing how far the phonopy pipeline has progressed for
    ``struct_dir`` (the folder that holds ``2_phonopy_calcs``).

    Reports each stage the phonopy workflow leaves a marker for:

    * displacements  -- ``POSCAR-XXX`` + ``phonopy_disp.yaml`` from ``phonopy -d``
    * force calcs    -- completed ``disp-XXX`` single points
    * FORCE_SETS     -- forces collected into ``FORCE_SETS``
    * Born calc      -- the optional DFPT run in ``born_calc``
    * BORN file      -- ``BORN`` generated from that DFPT run

    ``started`` is False when there is no ``2_phonopy_calcs`` folder at all, so
    callers can skip the phonopy block for structures that never reached it.
    """
    phon_dir = Path(struct_dir) / PHON_DIR_NAME
    if not phon_dir.is_dir():
        return {"started": False}

    # 1) displaced supercells
    n_disp = _count_displacements(phon_dir)
    has_disp_yaml = (phon_dir / "phonopy_disp.yaml").is_file()
    if n_disp and has_disp_yaml:
        disp_text = f"COMPLETE ({n_disp} displacement(s))"
    elif n_disp:
        disp_text = f"partial ({n_disp} POSCAR-XXX, no phonopy_disp.yaml)"
    else:
        disp_text = "not generated"
    displaced = bool(n_disp and has_disp_yaml)

    # 2) force single points (one completed run per displacement)
    n_forces = _count_completed_forces(phon_dir)
    if not displaced:
        force_text = "pending"
    elif n_forces >= n_disp:
        force_text = f"COMPLETE ({n_forces}/{n_disp})"
    elif n_forces:
        force_text = f"running ({n_forces}/{n_disp} completed)"
    else:
        force_text = "queued / no output yet"
    forces_done = displaced and n_forces >= n_disp

    # 3) FORCE_SETS
    force_sets = (phon_dir / "FORCE_SETS").is_file()
    force_sets_text = "DONE" if force_sets else "pending"

    # 4) Born (DFPT) calculation -- optional; only for polar/insulating systems
    born_calc_dir = phon_dir / "born_calc"
    if not born_calc_dir.is_dir():
        born_calc_text = "not started (optional)"
        born_calc_done = False
    elif vp.check_complete(born_calc_dir / "OUTCAR") != -1:
        born_calc_text = "COMPLETE"
        born_calc_done = True
    else:
        born_calc_text = "queued / running"
        born_calc_done = False

    # 5) BORN file generated from the DFPT run
    born_file = (phon_dir / "BORN").is_file()
    born_file_text = "DONE" if born_file else "pending"

    return {
        "started": True,
        "disp_text": disp_text,
        "displaced": displaced,
        "force_text": force_text,
        "forces_done": forces_done,
        "force_sets_text": force_sets_text,
        "force_sets": force_sets,
        "born_calc_text": born_calc_text,
        "born_calc_done": born_calc_done,
        "born_file_text": born_file_text,
        "born_file": born_file,
    }


def find_gas_optimisations(parent_dir):
    """Return gas-phase optimisation folders (``Gas_mols/1_<mol>_optimisation``)
    under ``parent_dir``, sorted by name. These have no convergence stage."""
    parent = Path(parent_dir)
    gas_opts = []
    for gas_root in parent.rglob(GAS_DIR_NAME):
        if not gas_root.is_dir():
            continue
        gas_opts.extend(
            opt_dir for opt_dir in gas_root.glob("1_*_optimisation") if opt_dir.is_dir()
        )
    return sorted(gas_opts, key=lambda d: d.name)


def structure_status(struct_dir):
    """Collect the three-stage status for a single structure folder."""
    conv_dir = Path(struct_dir) / CONV_DIR_NAME
    conv_text, done, total = convergence_status(conv_dir)
    proc_text = processing_status(conv_dir)
    opt_text = optimisation_status(struct_dir)
    return {
        "name": Path(struct_dir).name,
        "conv_text": conv_text,
        "conv_done": total is not None and done >= total,
        "proc_text": proc_text,
        "processed": proc_text != "pending",
        "opt_text": opt_text,
        "optimised": opt_text == "COMPLETE",
        "phonopy": phonopy_status(struct_dir),
    }


def report_progress(parent_dir):
    """Print a progress report for everything under ``parent_dir``.

    Crystal structures are reported through the full convergence -> processing
    -> optimisation pipeline; gas-phase reference molecules are reported
    separately with only their optimisation status.
    """
    parent = Path(parent_dir)
    structures = find_structures(parent)
    gas_opts = find_gas_optimisations(parent)

    if not structures and not gas_opts:
        print(
            f"No calculations found under {parent} "
            f"(looked for '{CONV_DIR_NAME}' and '{GAS_DIR_NAME}' folders)."
        )
        return

    print(f"\n=== Calculation progress: {parent} ===")

    if structures:
        print(f"\nCrystal structures ({len(structures)}):\n")
        n_conv = n_proc = n_opt = 0
        for i, struct in enumerate(structures, 1):
            try:
                status = structure_status(struct)
            except Exception as exc:
                print(f"[{i}] {Path(struct).name}: ERROR reading status: {exc}\n")
                continue
            n_conv += status["conv_done"]
            n_proc += status["processed"]
            n_opt += status["optimised"]
            print(f"[{i}] {status['name']}")
            print(f"    Convergence : {status['conv_text']}")
            print(f"    Processing  : {status['proc_text']}")
            print(f"    Optimisation: {status['opt_text']}")
            phonopy = status["phonopy"]
            if phonopy["started"]:
                print(f"    Phonopy:")
                print(f"      Displacements   : {phonopy['disp_text']}")
                print(f"      Force calcs     : {phonopy['force_text']}")
                print(f"      Force sets      : {phonopy['force_sets_text']}")
                print(f"      Born calc       : {phonopy['born_calc_text']}")
                print(f"      Born file       : {phonopy['born_file_text']}")
            print()
        total = len(structures)
        print(
            f"Crystal summary: {n_conv}/{total} convergence complete, "
            f"{n_proc}/{total} processed, {n_opt}/{total} optimised."
        )

    if gas_opts:
        print(f"\nGas-phase molecules ({len(gas_opts)}, optimisation only):\n")
        n_gas = 0
        for i, opt_dir in enumerate(gas_opts, 1):
            state = opt_dir_status(opt_dir)
            n_gas += state == "COMPLETE"
            # folder is "1_<mol>_optimisation"; show the <mol> part
            name = opt_dir.name
            if name.startswith("1_") and name.endswith("_optimisation"):
                name = name[len("1_") : -len("_optimisation")]
            print(f"[G{i}] {name}")
            print(f"    Optimisation: {state}")
            print()
        print(f"Gas summary: {n_gas}/{len(gas_opts)} optimised.")
