"""Read-only progress reporting for gogophono calculation batches.

Given a parent directory, this walks the structure folders produced by the
workflow and summarises how far each has progressed through the pipeline:

    convergence test  ->  threshold processing  ->  magnetic order screen
                      ->  structure optimisation  ->  phonopy calculations

Nothing here writes or submits anything; it only inspects the files/folders each
stage leaves behind:

* ``0_convergence_test/convergence_points.json`` -- the ``(cutoff, k-mesh)``
  points of the test, each run as one array task by
  ``templates/python_jobs/run_conv.py``; a finished point leaves
  ``point_result.json`` in its folder (``convergence/conv_points.py``).
  ``convergence_test.csv`` holds one row per finished point (a test set up
  before points were planned has only the CSV).
* ``0_convergence_test/{INCAR_CONV,KPOINTS_CONV}`` -- written once the
  convergence data have been processed and k-points/ENCUT selected.
* ``1_structure_optimisation/POSCAR.Opt`` -- written by ``run_opt.py`` when the
  optimisation converges; ``Opt-NNN`` folders are the per-restart run dirs. A
  structure may also carry reoptimisation folders (``1A_...``, ``1B_...``); the
  report shows which one the rest of the workflow selects as the latest.

Because we only read files (never the live queue), a stage is reported as
FAILED only when a dead run leaves a positive failure marker behind; an
incomplete run with no such marker is reported as still running, to avoid
false alarms on healthy jobs.

Gas-phase reference molecules are reported separately: they skip convergence
entirely (they only provide a baseline energy for lattice-energy calculations)
and just run an optimisation, living in ``Gas_mols/1_<mol>_optimisation``.
"""

import os
from pathlib import Path

import gogophono.tools.vasp_parse as vp
from gogophono.tools import supersede
from gogophono.convergence import conv_points
from gogophono.convergence.conv_process import get_conv_val
from gogophono.io_menu.file_validation import (
    validate_conv_dir,
    validate_opt_dir,
    find_opt_dirs,
    find_opt_final,
)

CONV_DIR_NAME = "0_convergence_test"
OPT_DIR_NAME = "1_structure_optimisation"
PHON_DIR_NAME = "2_phonopy_calcs"
PHON3PY_DIR_NAME = "3_phono3py_calcs"
GAS_DIR_NAME = "Gas_mols"
CONV_CSV_NAME = "convergence_test.csv"


# --- Failure detection -----------------------------------------------------
# Substrings (matched case-insensitively) that mean a VASP run or its SLURM job
# died, rather than merely being mid-run. Kept specific: none of these appear in
# a normal, progressing calculation, so their presence is a reliable FAILED
# signal even though we cannot see the queue.
_FAILURE_SIGNATURES = (
    "vasp run failed to complete",  # run_opt.py / run_single.py drivers
    "vasp run failed in",  # run_phon_sp.py driver
    "error: job failed",  # run_conv.py driver
    "very bad news",  # VASP fatal internal error
    "internal error in subroutine",  # VASP fatal internal error
    "zbrent: fatal error",  # VASP line-minimiser blow-up
    "due to time limit",  # SLURM walltime kill
    "oom-kill",  # SLURM out-of-memory kill
    "out of memory",
    "slurmstepd: error",  # SLURM step failure
    "segmentation fault",
)

# Files in a run folder that may carry an error message.
_FAILURE_SCAN_GLOBS = ("slurm-*", "*.out", "OUTCAR", "vasp.out", "std*")

# Only the tail of each file is read - VASP/SLURM errors surface at the end, and
# OUTCARs can be large.
_FAILURE_SCAN_TAIL_BYTES = 65536


def _file_tail_lower(path, n_bytes=_FAILURE_SCAN_TAIL_BYTES):
    """Return the lower-cased tail (last ``n_bytes``) of a text file, or ''."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as handle:
            if size > n_bytes:
                handle.seek(-n_bytes, os.SEEK_END)
            data = handle.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="ignore").lower()


def failure_logs(run_dir):
    """The output files directly in ``run_dir`` that carry a failure marker.

    Only the top level of ``run_dir`` is scanned (not sub-run folders), so a
    driver's ``slurm-*.out`` / per-task ``*.out`` logs are inspected without
    reaching into nested run directories that have their own state.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return []
    found, seen = [], set()
    for pattern in _FAILURE_SCAN_GLOBS:
        for path in run_dir.glob(pattern):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            if any(sig in _file_tail_lower(path) for sig in _FAILURE_SIGNATURES):
                found.append(path)
    return sorted(found)


def has_failure_signature(run_dir):
    """True if any output file directly in ``run_dir`` carries a failure marker
    (see :func:`failure_logs`)."""
    return bool(failure_logs(run_dir))


def run_state(run_dir):
    """Classify a single VASP run directory from the files it leaves behind.

    Returns one of:
      * ``"complete"``    - OUTCAR ends cleanly (``check_complete`` succeeded)
      * ``"failed"``      - a failure signature is present in the run's output
      * ``"running"``     - started but neither complete nor visibly failed
      * ``"not_started"`` - no OUTCAR / job output yet
    """
    run_dir = Path(run_dir)
    if vp.check_complete(run_dir / "OUTCAR") != -1:
        return "complete"
    started = (run_dir / "OUTCAR").is_file() or any(
        any(run_dir.glob(pattern)) for pattern in ("slurm-*", "*.out")
    )
    if not started:
        return "not_started"
    if has_failure_signature(run_dir):
        return "failed"
    return "running"


def _is_failed_text(text):
    """True if a status string reports a failure."""
    return "FAIL" in text.upper()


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
    for the structure in ``conv_dir``: the planned points, or for a test set up
    before points were planned, the points it would plan now. Returns ``None``
    if it cannot be determined (missing POSCAR/POTCAR, parse error, ...)."""
    conv_dir = Path(conv_dir)
    points = conv_points.read_plan(conv_dir)
    if points is not None:
        return len(points) or None
    if not ((conv_dir / "POSCAR").is_file() and (conv_dir / "POTCAR").is_file()):
        return None
    try:
        return len(conv_points.plan_points(conv_dir)[0]) or None
    except Exception:
        return None


def convergence_status(conv_dir):
    """Return ``(text, done, total)`` describing the convergence run."""
    from gogophono.convergence import inherit

    conv_dir = Path(conv_dir)
    csv_path = conv_dir / CONV_CSV_NAME
    record = inherit.inherited_from(conv_dir)
    if record is not None and not csv_path.is_file():
        # a derived structure reusing its parent's settings: nothing to run, so
        # it counts as done (0 of 0 tests)
        return (inherit.describe_inherited(record), 0, 0)
    points = conv_points.read_plan(conv_dir)
    if points is not None:
        # an array of points: count their results (the CSV can lag behind
        # when points finish together)
        done = len(conv_points.finished_indices(conv_dir, points))
    elif csv_path.is_file():
        done = _count_csv_rows(csv_path)
    else:
        done = 0
    if not done:
        # no results yet: either still queued, or died before writing any row
        if has_failure_signature(conv_dir):
            return ("FAILED (no convergence output written)", 0, None)
        return ("queued / no output yet", 0, None)

    total = convergence_total(conv_dir)
    if total is not None and done >= total:
        return (f"COMPLETE ({done}/{total} tests)", done, total)

    # incomplete - distinguish a dead sweep from one still running
    state = "FAILED" if has_failure_signature(conv_dir) else "running"
    if total is None:
        return (f"{state} - {done} tests done (total unknown)", done, None)
    pct = int(round(100 * done / total))
    return (f"{state} ({done}/{total} tests, {pct}%)", done, total)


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
    gas-phase optimisations.

    Detects failure: the driver reports a crashed VASP run to the opt folder's
    SLURM log, and VASP's own fatal errors land in the latest cycle's OUTCAR.
    """
    opt_dir = Path(opt_dir)
    if not opt_dir.is_dir():
        return "not started"
    if validate_opt_dir(opt_dir):  # POSCAR.Opt present and non-empty
        return "COMPLETE"
    cycles = sorted(opt_dir.glob("Opt-*"))
    if not cycles:
        if has_failure_signature(opt_dir):
            return "FAILED (no optimisation cycles produced)"
        return "queued / no output yet"

    # Opt-NNN is zero-padded, so the lexically last folder is the newest cycle
    latest = cycles[-1]
    n_cycles = len(cycles)
    state = run_state(latest)
    if state == "failed" or has_failure_signature(opt_dir):
        return f"FAILED in restart cycle {n_cycles} ({latest.name})"
    if state == "complete":
        # a finished cycle with no POSCAR.Opt means more restarts were expected
        return f"running (restart cycle {n_cycles} done, {latest.name})"
    return f"running (restart cycle {n_cycles}, {latest.name})"


def optimisation_report(struct_dir):
    """Report the optimisation stage for ``struct_dir``.

    A structure may have several optimisation folders: the original
    ``1_structure_optimisation`` plus reoptimisations ``1A_...``, ``1B_...``.
    ``find_opt_final`` is what the rest of the workflow (e.g. the phonopy menu)
    uses to pick the one to carry forward, so the report names *that* choice as
    the latest and lists the others so their failures stay visible.

    Returns a dict with ``selected_name``, ``selected_text``, ``optimised``,
    ``failed`` and ``others`` (a list of ``(name, text)``).
    """
    struct_dir = Path(struct_dir)
    opt_dirs = find_opt_dirs(struct_dir)
    if not opt_dirs:
        return {
            "selected_name": None,
            "selected_text": "not started",
            "optimised": False,
            "failed": False,
            "others": [],
        }

    per_dir = {d.name: opt_dir_status(d) for d in opt_dirs}
    selected_name = Path(find_opt_final(struct_dir)).name
    if selected_name not in per_dir:
        # find_opt_final fell back to the parent (unlabelled folders); pick the
        # lexically greatest real optimisation folder instead
        selected_name = max(per_dir)

    selected_text = per_dir[selected_name]
    others = [
        (name, text) for name, text in sorted(per_dir.items()) if name != selected_name
    ]
    # the pipeline's health follows the *selected* optimisation; a superseded
    # earlier attempt that failed is still listed in ``others`` for visibility
    # but does not, on its own, mark the structure as failed
    return {
        "selected_name": selected_name,
        "selected_text": selected_text,
        "optimised": selected_text == "COMPLETE",
        "failed": _is_failed_text(selected_text),
        "others": others,
    }


def _force_run_tally(phon_dir):
    """(completed, failed, total) over the disp-XXX force run folders."""
    completed = failed = total = 0
    for d in Path(phon_dir).glob("disp-*"):
        if d.is_dir() and d.name.split("-")[-1].isdigit():
            total += 1
            state = run_state(d)
            if state == "complete":
                completed += 1
            elif state == "failed":
                failed += 1
    return completed, failed, total


def _count_displacements(phon_dir):
    """Number of displaced supercells (POSCAR-XXX) written by ``phonopy -d``."""
    return sum(
        1
        for p in Path(phon_dir).glob("POSCAR-*")
        if p.name.split("-")[-1].isdigit()
    )


def phonopy_status(struct_dir):
    """Return a dict describing how far the phonopy pipeline has progressed for
    ``struct_dir`` (the folder that holds ``2_phonopy_calcs``).

    Reports each stage the phonopy workflow leaves a marker for, flagging any
    that have failed:

    * displacements  -- ``POSCAR-XXX`` + ``phonopy_disp.yaml`` from ``phonopy -d``
    * force calcs    -- completed ``disp-XXX`` single points (+ any that failed)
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

    # 2) force single points (one completed run per displacement). A walltime /
    # OOM kill of the array shows up in the phon folder's own logs (slurm / the
    # per-displacement .out files), so fold that in as a failure signal too.
    n_forces, n_failed, _ = _force_run_tally(phon_dir)
    folder_failed = has_failure_signature(phon_dir)
    forces_failed = bool(n_failed) or (folder_failed and displaced and n_forces < n_disp)
    if not displaced:
        force_text = "pending"
    elif n_forces >= n_disp:
        force_text = f"COMPLETE ({n_forces}/{n_disp})"
    elif forces_failed:
        detail = f"{n_failed} failed, " if n_failed else ""
        force_text = f"FAILED ({detail}{n_forces}/{n_disp} complete)"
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
        born_calc_failed = False
    else:
        state = run_state(born_calc_dir)
        born_calc_text = {
            "complete": "COMPLETE",
            "failed": "FAILED",
            "running": "queued / running",
            "not_started": "queued / no output yet",
        }[state]
        born_calc_done = state == "complete"
        born_calc_failed = state == "failed"

    # 5) BORN file generated from the DFPT run
    born_file = (phon_dir / "BORN").is_file()
    born_file_text = "DONE" if born_file else "pending"

    # 6) the last recorded stability verdict (never recomputed here)
    stability = stability_status(struct_dir) if force_sets else None

    return {
        "started": True,
        "disp_text": disp_text,
        "displaced": displaced,
        "force_text": force_text,
        "forces_done": forces_done,
        "forces_failed": forces_failed,
        "force_sets_text": force_sets_text,
        "force_sets": force_sets,
        "born_calc_text": born_calc_text,
        "born_calc_done": born_calc_done,
        "born_calc_failed": born_calc_failed,
        "born_file_text": born_file_text,
        "born_file": born_file,
        "stability_text": (
            stability["text"] if stability else "pending (needs FORCE_SETS)"
        ),
        "unstable": bool(stability and stability["unstable"]),
        "stability_stale": bool(stability and stability["stale"]),
        "failed": forces_failed or born_calc_failed,
    }


def stability_status(struct_dir):
    """The last recorded harmonic stability verdict for a structure.

    Read from the record every stability check leaves in the phonopy folder
    (``phonon_stability.json``), falling back to the verdict the phono3py setup
    gate recorded; nothing is recomputed. Returns ``{"text", "unstable",
    "stale", "assessment"}``. ``unstable`` is only True for an up-to-date verdict;
    ``stale`` means FORCE_SETS changed after the check.
    """
    import json

    from gogophono.phonopy_calcs import phonopy_process as pp

    record = pp.read_stability_record(Path(struct_dir) / PHON_DIR_NAME)
    if record is None:
        # older runs: the phono3py gate's record (no q-point or timestamp)
        legacy = Path(struct_dir) / PHON3PY_DIR_NAME / "harmonic_stability.json"
        try:
            record = json.loads(legacy.read_text(encoding="utf-8"))
            record["stale"] = False
        except (OSError, ValueError):
            record = None
    if not isinstance(record, dict) or "n_imaginary" not in record:
        return {
            "text": "not checked (Workflow -> Batch phonons -> 3. stability check)",
            "unstable": False,
            "stale": False,
            "assessment": None,
        }

    n_imag = record.get("n_imaginary", 0)
    min_freq = record.get("min_freq")
    label = record.get("assessment") or ("stable" if not n_imag else "unstable")
    q = record.get("min_qpoint")
    where = f" at q = ({', '.join(f'{x:g}' for x in q)})" if q else ""
    freq = f"min {min_freq:.3f} THz" if min_freq is not None else "min unknown"
    when = []
    if record.get("mesh"):
        when.append("x".join(str(n) for n in record["mesh"]))
    if record.get("checked"):
        when.append(record["checked"].replace("T", " ")[:16])
    checked = f" [{', '.join(when)}]" if when else ""

    if n_imag:
        extent = pp.describe_imaginary_extent(record)
        text = f"UNSTABLE - {label}: {extent}, {freq}{where}{checked}"
    else:
        text = f"stable ({freq}){checked}"
    stale = bool(record.get("stale"))
    if stale:
        text += " - OUT OF DATE: forces recomputed since, rerun the check"
    return {
        "text": text,
        "unstable": bool(n_imag) and not stale,
        "stale": stale,
        "assessment": label,
    }


def phono3py_status(struct_dir):
    """How far the phono3py (lattice thermal conductivity) branch has got.

    Read-only, like the rest of this module - it never recomputes anything, so
    the harmonic stability shown is the verdict recorded at setup time:

    * stability      -- imaginary harmonic modes found by the setup gate
    * displacements  -- POSCAR-XXXXX + phono3py_disp.yaml
    * force calcs    -- completed disp-XXXXX single points (+ any that failed)
    * FORCES_FC3 / fc2.hdf5 / fc3.hdf5
    * kappa          -- meshes run per treatment, and the selected mesh
    * export         -- kappa_lattice_vs_T.csv, the input to the AMSET/zT stage

    ``started`` is False when there is no 3_phono3py_calcs folder.
    """
    import json

    from gogophono.phono3py_calcs import phono3py_process as p3

    phon3 = Path(struct_dir) / PHON3PY_DIR_NAME
    if not phon3.is_dir():
        return {"started": False}

    stability_text = "not recorded"
    record = phon3 / p3.STABILITY_RECORD
    if record.is_file():
        try:
            with open(record) as handle:
                stability = json.load(handle)
            from gogophono.phonopy_calcs.phonopy_process import (
                describe_imaginary_extent,
            )

            n_imag = stability.get("n_imaginary", 0)
            stability_text = (
                "stable"
                if n_imag == 0
                else f"UNSTABLE ({describe_imaginary_extent(stability)}, min "
                f"{stability.get('min_freq', float('nan')):.2f} THz)"
            )
        except (OSError, ValueError):
            pass

    n_disp = _count_displacements(phon3)
    displaced = bool(n_disp and (phon3 / "phono3py_disp.yaml").is_file())
    disp_text = f"COMPLETE ({n_disp} pair displacement(s))" if displaced else (
        "not generated"
    )

    n_forces, n_failed, _ = _force_run_tally(phon3)
    if not displaced:
        force_text = "pending"
    elif n_forces >= n_disp:
        force_text = f"COMPLETE ({n_forces}/{n_disp})"
    elif n_failed:
        force_text = f"FAILED ({n_failed} failed, {n_forces}/{n_disp} complete)"
    elif n_forces:
        force_text = f"running ({n_forces}/{n_disp} completed)"
    else:
        force_text = "queued / no output yet"

    def _done(name):
        return "DONE" if (phon3 / name).is_file() else "pending"

    kappa_parts = []
    for mode in p3.TRANSPORT_MODES:
        n_mode = len(p3._kappa_files(phon3, mode))
        if n_mode:
            kappa_parts.append(f"{mode.upper()} {n_mode} mesh(es)")
    kappa_text = ", ".join(kappa_parts) if kappa_parts else "none run"

    opt_dir = find_opt_final(Path(struct_dir))
    selection = p3.read_kappa_selection(opt_dir, "rta")
    if selection and selection.get("mesh"):
        mesh = "x".join(str(n) for n in selection["mesh"])
        selection_text = mesh + (
            " (converged)" if selection.get("converged") else " (NOT converged)"
        )
    else:
        selection_text = "pending"
    analysis = Path(struct_dir) / "analysis" / "lattice_thermal"
    export_text = "DONE" if (analysis / "kappa_lattice_vs_T.csv").is_file() else (
        "pending"
    )

    return {
        "started": True,
        "stability_text": stability_text,
        "disp_text": disp_text,
        "force_text": force_text,
        "forces_fc3_text": _done("FORCES_FC3"),
        "fc_text": f"fc2 {_done('fc2.hdf5')}, fc3 {_done('fc3.hdf5')}",
        "kappa_text": kappa_text,
        "selection_text": selection_text,
        "export_text": export_text,
        "failed": bool(n_failed),
    }


_JOB_STATE_TEXT = {
    "complete": "COMPLETE",
    "submitted": "queued / running",
    "unknown": "queued / running (or stopped)",
    "prepared": "prepared, NOT submitted",
    "none": "not started",
}


_ELEC_SHORT = {
    "wavefunction": "Band structure",
    "hybrid_gap": "HSE06 gap run",
    "elastic": "Elastic",
    "deformation": "Deformation",
    "dielectric": "Dielectric check",
}


def _print_zt_stages(status):
    """The stages after the phonons, for an optimised structure: phono3py (if
    not shown already), Branch B, the POP frequency and AMSET - each saying
    what it still needs, and the workflow option that makes it."""
    if not status["phono3py"]["started"]:
        print("    Phono3py    : not started (Workflow 5, after the phonons, 3)")
    elec = status["electrical"]
    if elec.get("error"):
        print(f"    Electrical  : {elec['text']}")
    elif not elec["started"]:
        print("    Electrical  : not started (Branch B: Workflow 6 -> 1)")
    else:
        print("    Electrical (Branch B):")
        for label, text in elec["rows"]:
            print(f"      {label:<16}: {text}")
        print(f"      {'Band gaps':<16}: {elec['gaps_text']}")
        collected = (
            "written (amset_material_settings.yaml)" if elec["collected"]
            else "not collected yet (6 -> 2)"
        )
        print(f"      {'AMSET settings':<16}: {collected}")
    print(f"    POP freq.   : {status['pop']['text']}")
    amset = status["amset"]
    if amset.get("error"):
        print(f"    AMSET       : {amset['text']}")
    elif not amset["started"]:
        print(
            "    AMSET       : not started - needs Branch B (6) and the POP "
            "frequency (9 -> 7)"
        )
    elif not amset["ready"]:
        print("    AMSET       : NOT READY - still needs:")
        for m in amset["missing"]:
            print(f"      {m.label:<29} {m.step}")
    else:
        line = f"    AMSET       : inputs ready; {amset['progress_text']}"
        if amset["next_step"]:
            line += f" - next: {amset['next_step']}"
        print(line)
    if amset.get("started") and amset.get("optional"):
        for m in amset["optional"]:
            print(f"      optional: {m.label} - {m.step} (else bands unscissored)")


def pop_status(struct_dir):
    """The POP frequency AMSET needs: a phonon property (FORCE_SETS + BORN).

    ``text`` says the value, or what it is still waiting for and the workflow
    option that makes it.
    """
    from gogophono.tensors import electrical

    struct_dir = Path(struct_dir)
    pop = electrical._read_pop_frequency(find_opt_final(struct_dir))
    if pop is not None:
        return {"done": True, "value": pop, "text": f"{pop:.4f} THz"}
    phon = struct_dir / PHON_DIR_NAME
    needs = [
        name for name, ok in (
            ("FORCE_SETS (3)", (phon / "FORCE_SETS").is_file()),
            ("BORN (4)", (phon / "BORN").is_file()),
        ) if not ok
    ]
    if needs:
        text = f"pending - needs {' and '.join(needs)} first, then 9 -> 7"
    else:
        text = "pending - FORCE_SETS and BORN are ready: run 9 -> 7"
    return {"done": False, "value": None, "text": text}


def electrical_status(struct_dir):
    """How far Branch B (the electrical property calculations) has got.

    ``started`` is False when there is no 3_electrical_calcs folder.
    ``collected`` is True once its results have been read into the AMSET
    material settings file (workflow 6 -> 2).
    """
    from gogophono.tensors import electrical

    struct_dir = Path(struct_dir)
    if not (struct_dir / electrical.ELEC_DIR_NAME).is_dir():
        return {"started": False}
    states = electrical.property_states(struct_dir)
    opt_dir = find_opt_final(struct_dir)
    rows = [
        (_ELEC_SHORT.get(prop, prop), _JOB_STATE_TEXT.get(state, state))
        for prop, state in states.items()
    ]
    record = electrical._read_band_gap_record(opt_dir) or {}
    gaps = [
        f"{label} {record[run]['gap']:.3f} eV"
        for run, label in (("wavefunction", "semi-local"), ("hybrid_gap", "HSE06"))
        if (record.get(run) or {}).get("gap") is not None
    ]
    n_done = sum(state == "complete" for state in states.values())
    settings = electrical.analysis_folder(opt_dir) / electrical.SETTINGS_NAME
    return {
        "started": True,
        "rows": rows,
        "gaps_text": ", ".join(gaps) if gaps else "not read yet",
        "n_done": n_done,
        "n_total": len(states),
        "collected": settings.is_file(),
    }


def amset_status(struct_dir):
    """Whether the AMSET stage can run, and how far it has got.

    ``ready`` is the same check the AMSET submission makes; ``missing`` lists
    each input still needed with the workflow option that makes it. ``started``
    is False when nothing AMSET needs exists yet (no Branch B folder, no POP
    frequency, no AMSET folder): one line covers that case.
    """
    from gogophono.tensors import electrical
    from gogophono.transport import amset_runs

    struct_dir = Path(struct_dir)
    opt_dir = find_opt_final(struct_dir)
    started = any((
        (struct_dir / electrical.ELEC_DIR_NAME).is_dir(),
        (struct_dir / amset_runs.AMSET_DIR_NAME).is_dir(),
        electrical._read_pop_frequency(opt_dir) is not None,
    ))
    if not started:
        return {"started": False, "ready": False, "results": False}
    ready = amset_runs.readiness(opt_dir, "workflow")
    text, step = amset_runs.stage_progress(opt_dir, "workflow")
    results = (amset_runs.analysis_folder(opt_dir) / amset_runs.TRANSPORT_CSV).is_file()
    return {
        "started": True,
        "ready": ready.ready,
        "missing": ready.missing,
        "optional": ready.optional,
        "progress_text": text,
        "next_step": step,
        "results": results,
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


def screen_status(struct_dir, processed=True):
    """Report the magnetic order screen for ``struct_dir`` (read-only).

    Returns a dict with ``text``, ``relevant`` (False when the structure never
    needs a screen and nothing was recorded, so the line can be left out),
    ``done``, ``needed`` and ``failed``. ``processed`` says whether the
    convergence thresholds are computed - the screen runs only after that.
    """
    from gogophono.convergence import magnetic_screen as ms
    from gogophono.tools import symmetry

    struct_dir = Path(struct_dir)
    result = {"text": "", "relevant": True, "done": False, "needed": False, "failed": False}
    record = symmetry.read_record(struct_dir)
    if not record:
        return dict(result, relevant=False)
    screened = record.get("screened")
    if screened:
        name = screened.get("result", "done")
        if screened.get("source") == "convergence test":
            text = "DONE - non-magnetic (moments vanished in the convergence test)"
        elif name == "non-magnetic":
            text = "DONE - non-magnetic (lowest-energy candidate lost its moments)"
        else:
            output = record.get("output", {})
            group = (record.get("magnetic_space_group") or {}).get("symbol")
            text = (
                f"DONE - {name} ({output.get('atoms', '?')} atoms, "
                f"{output.get('cell', '?')} cell"
                + (f", {group}" if group else "") + ")"
            )
        return dict(result, text=text, done=True, needed=True)

    manifest = struct_dir / ms.MAG_DIR_NAME / ms.MANIFEST_NAME
    if manifest.is_file():
        import json

        try:
            names = [c["name"] for c in json.loads(manifest.read_text())["candidates"]]
        except (OSError, ValueError, KeyError, TypeError):
            return dict(result, text="FAILED (unreadable screen.json)", failed=True)
        states = {n: run_state(struct_dir / ms.MAG_DIR_NAME / n) for n in names}
        n_done = sum(s == "complete" for s in states.values())
        failed = [n for n, s in states.items() if s == "failed"]
        if failed:
            text = (
                f"FAILED ({len(failed)} of {len(names)} candidate runs: "
                f"{', '.join(failed)}; {n_done} finished)"
            )
        elif n_done == len(names):
            text = (
                f"all {len(names)} candidate runs finished - run Batch convergence "
                "-> 3 to pick the ground state"
            )
        else:
            text = f"running ({n_done}/{len(names)} candidate runs finished)"
        return dict(result, text=text, needed=True, failed=bool(failed))

    if (struct_dir / OPT_DIR_NAME).exists():
        # optimised without a screen (set up before it, or with it switched
        # off): nothing for the screen to do any more
        return dict(result, relevant=False)
    if not processed:
        state, detail = "pending", ""
    else:
        try:
            state, detail = ms.classify(struct_dir)
        except Exception as exc:
            return dict(result, text=f"unknown ({exc})")
    if state == "pending":
        needs = record.get("magnetic_elements") and record.get("magnetic") is None
        if not needs:
            return dict(result, relevant=False)
        return dict(result, text="after the convergence thresholds", needed=True)
    if state == "non-magnetic":
        return dict(
            result, needed=True,
            text="non-magnetic (moments vanished in the convergence test; recorded "
            "at the screen or optimisation step)",
        )
    if state == "screen":
        return dict(
            result, needed=True,
            text="to set up - Batch convergence -> 3. Magnetic order screen",
        )
    # not needed: only worth a line when the reason is not obvious
    if detail in ("no magnetic elements", "set up before structures were standardised"):
        return dict(result, relevant=False)
    return dict(result, text=f"not needed ({detail})")


def structure_status(struct_dir):
    """Collect the full pipeline status for a single structure folder."""
    conv_dir = Path(struct_dir) / CONV_DIR_NAME
    conv_text, done, total = convergence_status(conv_dir)
    proc_text = processing_status(conv_dir)
    screen = screen_status(struct_dir, processed=proc_text != "pending")
    opt = optimisation_report(struct_dir)
    phonopy = phonopy_status(struct_dir)
    phono3py = phono3py_status(struct_dir)
    # the zT stages after the phonons; each runs on the optimised cell, so
    # they are only looked at once there is one
    elec = {"started": False}
    pop = {"done": False, "text": ""}
    amset = {"started": False, "ready": False, "results": False}
    if opt["optimised"]:
        for name, read in (
            ("electrical", electrical_status), ("pop", pop_status),
            ("amset", amset_status),
        ):
            try:
                value = read(struct_dir)
            except Exception as exc:
                value = {"started": True, "error": str(exc), "done": False,
                         "ready": False, "results": False, "text": f"unknown ({exc})"}
            if name == "electrical":
                elec = value
            elif name == "pop":
                pop = value
            else:
                amset = value
    return {
        "name": Path(struct_dir).name,
        "conv_text": conv_text,
        "conv_done": total is not None and done >= total,
        "conv_failed": _is_failed_text(conv_text),
        "proc_text": proc_text,
        "processed": proc_text != "pending",
        "screen": screen,
        "opt": opt,
        "optimised": opt["optimised"],
        "opt_failed": opt["failed"],
        "phonopy": phonopy,
        "phono3py": phono3py,
        "electrical": elec,
        "pop": pop,
        "amset": amset,
        "failed": _is_failed_text(conv_text)
        or screen["failed"]
        or opt["failed"]
        or (phonopy.get("started") and phonopy.get("failed"))
        or (phono3py.get("started") and phono3py.get("failed")),
    }


def report_progress(parent_dir):
    """Print a progress report for everything under ``parent_dir``.

    Crystal structures are reported through the full convergence -> processing
    -> optimisation -> phonopy -> phono3py pipeline, then the zT stages (Branch
    B, the POP frequency, AMSET), each naming what it still needs and the
    workflow option that makes it; gas-phase reference molecules are
    reported separately with only their optimisation status. Any stage that has
    failed is flagged, and the optimisation line names which optimisation folder
    is selected as the latest.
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
        n_conv = n_proc = n_opt = n_failed = 0
        n_screen_needed = n_screen_done = 0
        n_unstable = n_superseded = n_unreplaced = 0
        n_elec_collected = n_pop = n_amset_ready = n_amset_results = 0
        for i, struct in enumerate(structures, 1):
            try:
                status = structure_status(struct)
            except Exception as exc:
                print(f"[{i}] {Path(struct).name}: ERROR reading status: {exc}\n")
                continue
            n_conv += status["conv_done"]
            n_proc += status["processed"]
            n_opt += status["optimised"]
            n_failed += bool(status["failed"])

            flag = "  [!] has failures" if status["failed"] else ""
            phonopy = status["phonopy"]
            replaced = supersede.superseded_by(struct)
            if phonopy.get("unstable"):
                n_unstable += 1
                flag += "  [!] UNSTABLE"
                if replaced:
                    n_superseded += 1
                    flag += f" -> superseded by {replaced.get('superseded_by', '?')}"
                else:
                    n_unreplaced += 1
            elif phonopy.get("stability_stale"):
                flag += "  [?] stability check out of date"
            elif replaced:
                n_superseded += 1
                flag += f"  -> superseded by {replaced.get('superseded_by', '?')}"
            print(f"[{i}] {status['name']}{flag}")
            if replaced:
                reason = replaced.get("reason") or "soft mode followed"
                print(
                    f"    Superseded  : by {replaced.get('superseded_by', '?')} "
                    f"({reason}; batch stages skip this structure)"
                )
            print(f"    Convergence : {status['conv_text']}")
            print(f"    Processing  : {status['proc_text']}")
            screen = status["screen"]
            n_screen_needed += screen["needed"]
            n_screen_done += screen["done"]
            if screen["relevant"]:
                print(f"    Magnetic    : {screen['text']}")

            opt = status["opt"]
            if opt["selected_name"]:
                print(
                    f"    Optimisation: {opt['selected_text']}  "
                    f"(latest selected: {opt['selected_name']})"
                )
            else:
                print(f"    Optimisation: {opt['selected_text']}")
            for name, text in opt["others"]:
                print(f"        other: {name}: {text}")

            if phonopy["started"]:
                print("    Phonopy:")
                print(f"      Displacements   : {phonopy['disp_text']}")
                print(f"      Force calcs     : {phonopy['force_text']}")
                print(f"      Force sets      : {phonopy['force_sets_text']}")
                print(f"      Stability       : {phonopy['stability_text']}")
                print(f"      Dielectric calc : {phonopy['born_calc_text']}")
                print(f"      Born file       : {phonopy['born_file_text']}")
            phono3py = status["phono3py"]
            if phono3py["started"]:
                print("    Phono3py (lattice thermal conductivity):")
                print(f"      Harmonic        : {phono3py['stability_text']}")
                print(f"      Displacements   : {phono3py['disp_text']}")
                print(f"      Force calcs     : {phono3py['force_text']}")
                print(f"      FORCES_FC3      : {phono3py['forces_fc3_text']}")
                print(f"      Force consts    : {phono3py['fc_text']}")
                print(f"      Kappa runs      : {phono3py['kappa_text']}")
                print(f"      Selected mesh   : {phono3py['selection_text']}")
                print(f"      kappa(T) export : {phono3py['export_text']}")
            if status["optimised"]:
                _print_zt_stages(status)
                n_elec_collected += bool(status["electrical"].get("collected"))
                n_pop += bool(status["pop"].get("done"))
                n_amset_ready += bool(status["amset"].get("ready"))
                n_amset_results += bool(status["amset"].get("results"))
            print()
        total = len(structures)
        screens = (
            f"{n_screen_done}/{n_screen_needed} magnetic orders settled, "
            if n_screen_needed else ""
        )
        print(
            f"Crystal summary: {n_conv}/{total} convergence complete, "
            f"{n_proc}/{total} processed, {screens}{n_opt}/{total} optimised, "
            f"{n_failed}/{total} with failures."
        )
        if n_opt:
            print(
                f"zT stages: {n_elec_collected}/{n_opt} Branch B collected (6 -> 2), "
                f"{n_pop}/{n_opt} POP frequencies (9 -> 7), "
                f"{n_amset_ready}/{n_opt} ready for AMSET (7), "
                f"{n_amset_results}/{n_opt} with transport results."
            )
            if n_amset_ready < n_opt:
                print(
                    "  A structure not ready for AMSET lists what it still needs "
                    "above, with the option that makes it."
                )
        if n_unstable or n_superseded:
            print(
                f"Stability: {n_unstable}/{total} unstable (last recorded check), "
                f"{n_superseded} superseded by a soft-mode distortion."
            )
            if n_unreplaced:
                print(
                    f"  {n_unreplaced} unstable structure(s) not yet replaced: "
                    "Workflow -> Batch phonons -> 4. Follow soft modes writes their "
                    "distorted structures."
                )

    if gas_opts:
        print(f"\nGas-phase molecules ({len(gas_opts)}, optimisation only):\n")
        n_gas = n_gas_failed = 0
        for i, opt_dir in enumerate(gas_opts, 1):
            state = opt_dir_status(opt_dir)
            n_gas += state == "COMPLETE"
            n_gas_failed += _is_failed_text(state)
            # folder is "1_<mol>_optimisation"; show the <mol> part
            name = opt_dir.name
            if name.startswith("1_") and name.endswith("_optimisation"):
                name = name[len("1_") : -len("_optimisation")]
            print(f"[G{i}] {name}")
            print(f"    Optimisation: {state}")
            print()
        print(
            f"Gas summary: {n_gas}/{len(gas_opts)} optimised, "
            f"{n_gas_failed}/{len(gas_opts)} with failures."
        )
