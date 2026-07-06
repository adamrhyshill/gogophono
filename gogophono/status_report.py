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
"""

import math
from pathlib import Path

import gogophono.tools.vasp_parse as vp
from gogophono.convergence.conv_process import get_conv_val
from gogophono.io_menu.file_validation import validate_conv_dir, validate_opt_dir

CONV_DIR_NAME = "0_convergence_test"
OPT_DIR_NAME = "1_structure_optimisation"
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


def optimisation_status(struct_dir):
    """Return text describing the structure optimisation."""
    opt_dir = Path(struct_dir) / OPT_DIR_NAME
    if not opt_dir.is_dir():
        return "not started"
    if validate_opt_dir(opt_dir):  # POSCAR.Opt present and non-empty
        return "COMPLETE"
    cycles = list(opt_dir.glob("Opt-*"))
    if cycles:
        return f"running (restart cycle {len(cycles)})"
    return "queued / no output yet"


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
    }


def report_progress(parent_dir):
    """Print a per-structure progress report for everything under ``parent_dir``."""
    parent = Path(parent_dir)
    structures = find_structures(parent)
    if not structures:
        print(
            f"No structures found under {parent} "
            f"(looked for '{CONV_DIR_NAME}' folders)."
        )
        return

    print(f"\n=== Calculation progress: {parent} ===")
    print(f"Found {len(structures)} structure(s).\n")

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
        print()

    total = len(structures)
    print(
        f"Summary: {n_conv}/{total} convergence complete, "
        f"{n_proc}/{total} processed, {n_opt}/{total} optimised."
    )
