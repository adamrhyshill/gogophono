"""Read-only progress reporting for gogophono calculation batches.

Given a parent directory, this walks the structure folders produced by the
workflow and summarises how far each has progressed through the pipeline:

    convergence test  ->  threshold processing  ->  magnetic order screen
                      ->  structure optimisation  ->  phonopy calculations
                      ->  BORN  ->  POP frequency, phono3py, electrical
                      ->  AMSET  ->  zT

as a checklist per structure (see :func:`report_progress`).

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
from gogophono.tools import submission, supersede
from gogophono.convergence import conv_points
from gogophono.convergence.conv_process import (
    CONV_SCRIPT_NAME,
    get_conv_val,
    read_processed_record,
)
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
# how a stage whose jobs were set up but never queued (a dry run, a refused
# submission, a setup that stopped part way) starts its status text
NOT_SUBMITTED = "NOT submitted"

# the job scripts each stage records its submission against (see
# tools/submission.py), for telling "queued" from "never submitted"
PHON_FORCES_SUB_GLOB = "phonopy_forces_VASP*.sub"
BORN_SUB_NAME = "phonopy_born_VASP.sub"
KAPPA_SUB_NAME = "phono3py_kappa_rta.sub"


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
    if vp.outcar_complete(run_dir / "OUTCAR"):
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


def _is_stage_folder(name):
    """True for the folders a stage leaves inside a structure folder: numbered
    (``0_convergence_test``, ``1A_structure_optimisation``, ``2_phonopy_calcs``,
    ``3_phono3py_calcs``, ``4_amset_calcs``, ...) or ``analysis`` / ``qha_calcs``."""
    return name[:1].isdigit() or name in ("analysis", "qha_calcs")


def scan_tree(parent_dir):
    """``(structures, gas_opts)`` under ``parent_dir``, from one walk of the tree.

    A structure folder holds a ``0_convergence_test`` folder; a gas-phase
    optimisation is a ``1_*_optimisation`` folder inside a ``Gas_mols`` folder.
    The walk does not go into a structure's stage folders or a gas optimisation:
    those hold the run folders (thousands of displacements, each with its own
    files), and nothing being looked for lives there - derived structures are
    written beside their parent, not inside it. Directory links are followed,
    as ``Path.rglob`` does. Both lists are sorted by name.
    """
    structures, gas_opts = [], []
    for root, dirs, _ in os.walk(parent_dir, followlinks=True):
        here = Path(root)
        if CONV_DIR_NAME in dirs:
            structures.append(here)
            dirs[:] = [d for d in dirs if not _is_stage_folder(d)]
        if here.name == GAS_DIR_NAME:
            found = [d for d in dirs if d.startswith("1_") and d.endswith("_optimisation")]
            gas_opts.extend(here / d for d in found)
            dirs[:] = [d for d in dirs if d not in found]
    return (
        sorted(structures, key=lambda d: d.name),
        sorted(gas_opts, key=lambda d: d.name),
    )


def find_structures(parent_dir):
    """Return the structure folders under ``parent_dir`` (those containing a
    ``0_convergence_test`` directory), sorted by name."""
    return scan_tree(parent_dir)[0]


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
        # no results yet: still queued, died before writing any row, or never
        # handed to the scheduler at all (the submission record says which)
        if has_failure_signature(conv_dir):
            return ("FAILED (no convergence output written)", 0, None)
        state = submission.job_state(conv_dir, CONV_SCRIPT_NAME)
        if state == "none":
            return (f"{NOT_SUBMITTED} (setup stopped before the job script)", 0, None)
        if state == "prepared":
            return (f"{NOT_SUBMITTED} (dry run or refused submission)", 0, None)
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


def _unstarted_text(folder, script_glob, has_output=False):
    """Status text for jobs in ``folder`` that have left no output: queued,
    or never handed to the scheduler (from the submission record beside the
    job script - see :func:`gogophono.tools.submission.job_state`)."""
    state = submission.job_state(folder, script_glob, has_output=has_output)
    if state == "prepared":
        return f"{NOT_SUBMITTED} (dry run or refused submission)"
    if state == "none":
        return f"{NOT_SUBMITTED} (no job script)"
    return "queued / no output yet"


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


def _forces_collected(folder, collected, disp_yaml):
    """True when the forces of ``folder`` were collected (``collected``, i.e.
    FORCE_SETS / FORCES_FC3) after its displacements (``disp_yaml``) were last
    written. Collecting needs every run's forces (phonopy and phono3py reject a
    count that does not match the displacements), so such a file says all the
    runs finished without opening each one's output."""
    try:
        return (
            (folder / collected).stat().st_mtime
            >= (folder / disp_yaml).stat().st_mtime
        )
    except OSError:
        return False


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
    # Once FORCE_SETS is collected the runs are all done: skip reading them.
    if displaced and _forces_collected(phon_dir, "FORCE_SETS", "phonopy_disp.yaml"):
        n_forces, n_failed, forces_failed = n_disp, 0, False
    else:
        n_forces, n_failed, _ = _force_run_tally(phon_dir)
        forces_failed = bool(n_failed) or (
            displaced and n_forces < n_disp and has_failure_signature(phon_dir)
        )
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
        force_text = _unstarted_text(
            phon_dir, PHON_FORCES_SUB_GLOB,
            has_output=any(d.is_dir() for d in phon_dir.glob("disp-*")),
        )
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
        }.get(state) or _unstarted_text(born_calc_dir, BORN_SUB_NAME)
        born_calc_done = state == "complete"
        born_calc_failed = state == "failed"

    # 5) BORN file generated from the DFPT run - done only once phonopy can
    # read it: a broken one (e.g. stray output saved into it) stops every run
    from gogophono.phonopy_calcs import phonopy_process as pp

    born_problem = pp.born_problem(phon_dir / "BORN")
    born_file = born_problem is None
    born_file_bad = born_problem not in (None, "not found")
    born_file_text = (
        "DONE" if born_file
        else f"UNREADABLE ({born_problem})" if born_file_bad
        else "pending"
    )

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
        "born_file_bad": born_file_bad,
        "born_calc_set_up": (born_calc_dir / "INCAR").is_file(),
        "stability_text": (
            stability["text"] if stability else "pending (needs FORCE_SETS)"
        ),
        "unstable": bool(stability and stability["unstable"]),
        "stability_stale": bool(stability and stability["stale"]),
        "failed": forces_failed or born_calc_failed or born_file_bad,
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
            "text": "not checked (Workflow 3 > 3)",
            "unstable": False,
            "stale": False,
            "assessment": None,
            "checked": False,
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
        "checked": True,
    }


def phonon_verdict(struct_dir):
    """What the harmonic phonons say about starting Branch B on ``struct_dir``.

    ``"stable"`` - an up-to-date stability check found no imaginary modes;
    ``"unstable"`` - it found some; ``"unchecked"`` - FORCE_SETS is there but
    has no stability check since it was last written; ``"no_phonons"`` - no
    FORCE_SETS yet. Read from the recorded verdict; nothing is recomputed.
    """
    if not (Path(struct_dir) / PHON_DIR_NAME / "FORCE_SETS").is_file():
        return "no_phonons"
    stability = stability_status(struct_dir)
    if not stability["checked"] or stability["stale"]:
        return "unchecked"
    return "unstable" if stability["unstable"] else "stable"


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

    # once FORCES_FC3 is collected the runs are all done: skip reading them
    if displaced and _forces_collected(phon3, "FORCES_FC3", "phono3py_disp.yaml"):
        n_forces, n_failed = n_disp, 0
    else:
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
        force_text = {
            "prepared": f"{NOT_SUBMITTED} (dry run or refused submission)",
        }.get(p3.forces_submission_state(phon3), "queued / no output yet")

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
    # the RTA sweep: meshes submitted with no result yet (queued, running or
    # stopped), results the mesh choice has not seen, and whether the sweep's
    # job script was ever queued
    queued_meshes = p3._queued_kappa_meshes(phon3, "rta")
    new_files = p3.kappa_files_since_selection(opt_dir, "rta")
    sweep_state = submission.job_state(phon3, KAPPA_SUB_NAME)
    # meshes the choice was made without, on purpose (a partial collect):
    # they do not hold the stage back, but a result from one asks for the
    # sweep to be collected again (new_files)
    accepted = [list(m) for m in (selection or {}).get("unfinished_meshes") or []]
    n_without = sum(list(m) in accepted for m in queued_meshes)
    analysis = Path(struct_dir) / "analysis" / "lattice_thermal"
    export_text = "DONE" if (analysis / "kappa_lattice_vs_T.csv").is_file() else (
        "pending"
    )

    return {
        "started": True,
        "stability_text": stability_text,
        "disp_text": disp_text,
        "displaced": displaced,
        "forces_done": displaced and n_forces >= n_disp,
        "fc_done": (phon3 / "fc2.hdf5").is_file() and (phon3 / "fc3.hdf5").is_file(),
        "n_kappa": sum(len(p3._kappa_files(phon3, m)) for m in p3.TRANSPORT_MODES),
        "n_rta": len(p3._kappa_files(phon3, "rta")),
        "n_queued": len(queued_meshes),
        "n_without": n_without,
        "n_new": len(new_files),
        "sweep_unsent": sweep_state == "prepared",
        "forces_unsent": force_text.startswith(NOT_SUBMITTED),
        "selected": bool(selection and selection.get("mesh")),
        "exported": export_text == "DONE",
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


def pop_path(struct_dir):
    """Where the POP frequency is written for ``struct_dir``."""
    from gogophono.phonopy_calcs import phonopy_process as pp

    return pp._analysis_folder(find_opt_final(Path(struct_dir)), "phonons") / (
        "pop_frequency.yaml"
    )


def pop_state(struct_dir):
    """Whether the POP frequency of ``struct_dir`` needs (re)computing.

    ``"current"`` - written after both of its inputs; ``"stale"`` - FORCE_SETS
    or BORN has changed since; ``"missing"`` - both inputs are there but it has
    not been computed; ``"blocked"`` - FORCE_SETS or BORN is still missing
    (an unreadable BORN counts as missing).
    """
    from gogophono.phonopy_calcs import phonopy_process as pp

    phon = Path(struct_dir) / PHON_DIR_NAME
    inputs = [phon / "FORCE_SETS", phon / "BORN"]
    path = pop_path(struct_dir)
    if not (inputs[0].is_file() and pp.born_ok(inputs[1])):
        return "current" if path.is_file() else "blocked"
    if not path.is_file():
        return "missing"
    newest = max(f.stat().st_mtime for f in inputs)
    return "current" if path.stat().st_mtime >= newest else "stale"


def pop_status(struct_dir):
    """The POP frequency AMSET needs: a phonon property (FORCE_SETS + BORN).

    It is not a job of its own: the workflow computes it, in seconds, as soon
    as both inputs exist (see :func:`gogophono.workflow.workflow.
    batch_pop_frequencies`). ``state`` is :func:`pop_state`; ``text`` gives the
    value, or what it is still waiting for.
    """
    from gogophono.tensors import electrical

    struct_dir = Path(struct_dir)
    state = pop_state(struct_dir)
    pop = electrical._read_pop_frequency(find_opt_final(struct_dir))
    if pop is not None and state == "current":
        return {"done": True, "state": state, "value": pop, "text": f"{pop:.4f} THz"}
    if state == "stale":
        text = (
            f"{pop:.4f} THz is out of date (FORCE_SETS or BORN changed since)"
            if pop is not None else "out of date (FORCE_SETS or BORN changed since)"
        )
    elif state == "missing" or pop is None and state == "current":
        text = "FORCE_SETS and BORN are ready - not computed yet"
    else:
        from gogophono.phonopy_calcs import phonopy_process as pp

        phon = struct_dir / PHON_DIR_NAME
        needs = [
            name for name, ok in (
                ("FORCE_SETS (stage 3)", (phon / "FORCE_SETS").is_file()),
                ("BORN (stage 4)", pp.born_ok(phon / "BORN")),
            ) if not ok
        ]
        text = f"waits on {' and '.join(needs)}; computed automatically then"
    return {"done": False, "state": state, "value": pop, "text": text}


# ---------------------------------------------------------------------------
# The stage checklist of the progress report
#
# Every structure goes through the same stages; each is one line saying
# whether it is done, running, ready for its next step (and which menu option
# that is), waiting on an earlier stage, or failed. Menu options are written
# as paths from the Workflow menu: "Workflow 6 > 2" is option 6 on the Workflow
# menu, then option 2 on the menu that opens.

STAGE_TAGS = {
    "done": "done",
    "run": "running",
    "next": "TO DO",
    "wait": "waiting",
    "fail": "FAILED",
}
TAG_ORDER = ("done", "run", "next", "wait", "fail")
LINE_WIDTH = 100

# action -> (menu path, what it does)
ACTIONS = {
    "conv_submit": ("Workflow 1 > 1", "set up + submit convergence tests"),
    "conv_process": ("Workflow 1 > 2", "compute convergence thresholds"),
    "screen": ("Workflow 1 > 3", "magnetic order screen"),
    "conv_resubmit": ("Workflow 1 > 4", "(re)submit unfinished convergence tests"),
    "opt_submit": ("Workflow 2 > 1", "submit optimisations"),
    "opt_restart": ("Workflow 2 > 5", "restart stalled optimisations"),
    "phon_submit": ("Workflow 3 > 1", "phonopy setup + force calcs"),
    "phon_sets": ("Workflow 3 > 2", "force sets + force constants"),
    "phon_stability": ("Workflow 3 > 3", "stability check"),
    "phon_soft": ("Workflow 3 > 4", "follow soft modes"),
    "phon_resubmit": ("Workflow 3 > 6", "resubmit unfinished phonon force calcs"),
    "born_submit": ("Workflow 4 > 1", "submit BORN / dielectric runs"),
    "born_generate": ("Workflow 4 > 2", "generate BORN files"),
    "born_rebuild": ("Workflow 4 > 3", "rebuild BORN from the converged mesh"),
    "p3_submit": ("Workflow 5 > 1", "phono3py displacements + force calcs"),
    "p3_fc": ("Workflow 5 > 2", "phono3py force constants"),
    "p3_sweep": ("Workflow 5 > 3", "q-point convergence sweep"),
    "p3_collect": ("Workflow 5 > 4", "collect the sweep + export kappa(T)"),
    "p3_resubmit": ("Workflow 5 > 7", "resubmit unfinished phono3py force calcs"),
    "elec_submit": ("Workflow 6 > 1", "submit the Branch B calculations"),
    "elec_collect": ("Workflow 6 > 2", "collect Branch B into the AMSET settings"),
    "pop": ("Workflow 7 > 6", "compute POP frequencies"),
    "amset_conv": ("Workflow 7 > 1", "submit AMSET convergence runs"),
    "amset_compare": ("Workflow 7 > 2", "compare AMSET interpolation factors"),
    "amset_prod": ("Workflow 7 > 3", "submit AMSET production runs"),
    "amset_collect": ("Workflow 7 > 4", "collect AMSET transport results"),
    "zt": ("Workflow 7 > 7", "zT tables + figures"),
}
# AMSET's own next steps (amset_runs.stage_progress) name their option; map
# each back to its action so the report can group structures by it
_AMSET_ACTION = {
    "Workflow 7 > 1": "amset_conv", "Workflow 7 > 2": "amset_compare",
    "Workflow 7 > 3": "amset_prod", "Workflow 7 > 4": "amset_collect",
}

LEGEND = (
    "How to read this: each structure lists its stages in order, one line each.\n"
    "  done     finished                 running  jobs queued or running\n"
    "  TO DO    ready - run the option   waiting  needs an earlier stage first\n"
    "  FAILED   needs attention\n"
    "Options are menu paths from the Workflow menu: 'Workflow 6 > 2' means\n"
    "option 6 on the Workflow menu, then option 2 on the menu that opens. Each\n"
    "batch option acts on every structure that is ready for it."
)


class Stage:
    """One line of the checklist: ``tag`` (a :data:`STAGE_TAGS` key), the
    stage ``name``, a ``text`` saying where it stands, and the ``action`` (an
    :data:`ACTIONS` key) to run now - or, for a running stage, ``then``, the
    one to run once its jobs finish. ``details`` are indented lines printed
    under a stage that is not done."""

    def __init__(self, tag, name, text, action=None, then=None, details=()):
        self.tag, self.name, self.text = tag, name, text
        self.action, self.then, self.details = action, then, list(details)

    def line(self):
        """The stage's line; its option goes on a second line when both
        will not fit in one."""
        line = f"    {STAGE_TAGS[self.tag]:<8} {self.name:<18} {self.text}"
        key = self.action or self.then
        if not key:
            return line
        path, what = ACTIONS[key]
        action = f"-> {'then ' if self.then else ''}{path} ({what})"
        if len(line) + 1 + len(action) <= LINE_WIDTH:
            return f"{line} {action}"
        return f"{line}\n{'':<32}{action}"


def _stage_convergence(status):
    conv, proc = status["conv_text"], status["proc_text"]
    screen = status["screen"]
    details = [f"Magnetic screen: {screen['text']}"] if screen["relevant"] else []
    record = status.get("conv_record") or {}
    used, n_done = record.get("points_used"), status.get("conv_n_done", 0)
    total = status.get("conv_n_total") or record.get("points_total") or "?"
    if status["processed"] and used is not None and n_done > used:
        # points finished after the thresholds were set from part of the sweep
        return Stage(
            "next", "1 Convergence",
            f"thresholds set from {used} of {total} points; {n_done} have "
            "finished now - compute them again", "conv_process",
            details=details
            + ["An optimisation already set up keeps the settings it was given."],
        )
    k_text = proc.replace("DONE - ", "").replace("DONE", "").strip()
    if status["processed"] and not status["conv_done"] and used is not None:
        # thresholds set on purpose from part of the sweep (a partial
        # collect): done, labelled, until more points finish
        rest = "FAILED" if status["conv_failed"] else "unfinished"
        text = f"thresholds set from {used} of {total} points (the rest {rest})"
    else:
        if status["conv_failed"]:
            return Stage("fail", "1 Convergence", conv, "conv_resubmit",
                         details=details)
        if conv.startswith(NOT_SUBMITTED):
            if status["opt"]["selected_text"] != "not started":
                # past this stage already, whatever the folder holds now
                return Stage("done", "1 Convergence",
                             "no test results here (the optimisation went ahead)")
            return Stage("next", "1 Convergence", conv, "conv_resubmit",
                         details=details)
        if not status["conv_done"]:
            return Stage("run", "1 Convergence", conv, then="conv_process",
                         details=details)
        if not status["processed"]:
            return Stage("next", "1 Convergence", "tests finished", "conv_process")
        text = conv
    text += f"; {k_text}" if k_text else ""
    if screen["needed"] and not screen["done"]:
        if screen["failed"]:
            return Stage("fail", "1 Convergence", "magnetic screen failed",
                         "screen", details=details)
        if "to set up" in screen["text"] or "candidate runs finished" in screen["text"]:
            return Stage("next", "1 Convergence", "magnetic order screen to run",
                         "screen", details=details)
        if "running" in screen["text"]:
            return Stage("run", "1 Convergence", "magnetic order screen running",
                         then="screen", details=details)
    return Stage("done", "1 Convergence", text)


def _stage_optimisation(status, earlier_done):
    opt = status["opt"]
    details = [f"other: {name}: {text}" for name, text in opt["others"]]
    if status["optimised"]:
        return Stage("done", "2 Optimisation",
                     f"COMPLETE ({opt['selected_name']})", details=details)
    if opt["failed"]:
        return Stage("fail", "2 Optimisation", opt["selected_text"], "opt_restart",
                     details=details)
    if opt["selected_text"] == "not started":
        if earlier_done:
            return Stage("next", "2 Optimisation", "not started", "opt_submit")
        return Stage("wait", "2 Optimisation", "after the convergence (stage 1)")
    return Stage("run", "2 Optimisation", opt["selected_text"], details=details)


# under a force-run stage still counted as running: the report cannot see the
# queue, so it cannot tell runs still queued from ones whose job has stopped
_STOPPED_HINT = "If no job is left in the queue, %s resubmits the unfinished runs"


def _stage_phonons(status, replaced):
    ph = status["phonopy"]
    if not status["optimised"]:
        return Stage("wait", "3 Phonons", "after the optimisation (stage 2)")
    if not ph["started"]:
        return Stage("next", "3 Phonons", "not started", "phon_submit")
    details = [
        f"Displacements : {ph['disp_text']}",
        f"Force calcs   : {ph['force_text']}",
        f"Force sets    : {ph['force_sets_text']}",
    ]
    if ph["force_sets"]:
        text = f"FORCE_SETS done; stability: {ph['stability_text']}"
        if ph.get("unstable") and not replaced:
            return Stage("fail", "3 Phonons", text, "phon_soft")
        if "not checked" in ph["stability_text"]:
            return Stage("done", "3 Phonons", "FORCE_SETS done; stability not "
                         "checked yet (Branch B and phono3py check it before "
                         "they start)", "phon_stability")
        if ph.get("stability_stale"):
            return Stage("done", "3 Phonons", text, "phon_stability")
        return Stage("done", "3 Phonons", text)
    if ph["forces_failed"]:
        return Stage("fail", "3 Phonons", f"force calcs {ph['force_text']}",
                     "phon_resubmit", details=details)
    if ph["forces_done"]:
        return Stage("next", "3 Phonons", "force calcs finished", "phon_sets")
    if ph["force_text"].startswith(NOT_SUBMITTED):
        return Stage("next", "3 Phonons", f"force calcs {ph['force_text']}",
                     "phon_submit", details=details)
    return Stage("run", "3 Phonons", f"force calcs {ph['force_text']}",
                 then="phon_sets", details=details + [_STOPPED_HINT % "Workflow 3 > 6"])


def _stage_born(status):
    ph = status["phonopy"]
    born = status.get("born") or {}
    if not status["optimised"] or not ph["started"]:
        return Stage("wait", "4 BORN", "after the phonon setup (Workflow 3 > 1)")
    if ph["born_file"]:
        rebuild = born.get("rebuild")
        if rebuild:
            return Stage(
                "next", "4 BORN",
                f"BORN built on a coarse mesh: epsilon_inf {100 * rebuild['change']:.1f}% "
                f"off the converged {rebuild['label']}", "born_rebuild",
            )
        return Stage("done", "4 BORN", "BORN file written")
    if ph.get("born_file_bad") and ph["born_calc_done"]:
        return Stage("fail", "4 BORN", "BORN file unreadable - build it again "
                     "from the finished dielectric run", "born_generate")
    if ph["born_calc_failed"]:
        return Stage("fail", "4 BORN", "dielectric run FAILED", "born_submit")
    if ph["born_calc_done"]:
        return Stage("next", "4 BORN", "dielectric run finished", "born_generate")
    if ph["born_calc_text"].startswith("not started"):
        if born.get("kind") == "metal":
            return Stage("done", "4 BORN", "not needed - a metal (semi-local gap "
                         f"{born['gap']:.3f} eV)")
        if born.get("semiconductor"):
            return Stage("next", "4 BORN",
                         f"not submitted (a semiconductor: {born['semiconductor']})",
                         "born_submit")
        if born.get("kind") == "missing":
            return Stage("next", "4 BORN", f"not submitted (gap {born['gap']:.3f} eV)",
                         "born_submit")
        return Stage("next", "4 BORN", "not submitted (skip for a metal)",
                     "born_submit")
    if ph["born_calc_text"].startswith(NOT_SUBMITTED):
        return Stage("next", "4 BORN", f"dielectric run {ph['born_calc_text']}",
                     "born_submit")
    return Stage("run", "4 BORN", f"dielectric run {ph['born_calc_text']}",
                 then="born_generate")


def _stage_pop(status):
    pop = status["pop"]
    name = "  POP frequency"
    if pop.get("error"):
        return Stage("fail", name, pop["text"])
    if pop.get("done"):
        return Stage("done", name, pop["text"] + " (from stages 3 + 4)")
    if pop.get("state") in ("missing", "stale"):
        return Stage("next", name, pop["text"], "pop")
    return Stage("wait", name, pop.get("text") or "after stages 3 and 4")


def _stage_phono3py(status):
    p3s = status["phono3py"]
    name = "5 Phono3py (A)"
    if not status["phonopy"].get("force_sets"):
        return Stage("wait", name, "after the phonons (stage 3)")
    if not p3s["started"]:
        if status["phonopy"].get("unstable"):
            return Stage("wait", name, _UNSTABLE_WAIT)
        return Stage("next", name, "not started", "p3_submit")
    details = [
        f"Displacements : {p3s['disp_text']}",
        f"Force calcs   : {p3s['force_text']}",
        f"Force consts  : {p3s['fc_text']}",
        f"Kappa runs    : {p3s['kappa_text']}",
        f"Selected mesh : {p3s['selection_text']}",
    ]
    n_queued, n_new = p3s.get("n_queued", 0), p3s.get("n_new", 0)
    still = f"{n_queued} mesh(es) still queued or running"
    if p3s["selected"] or p3s["exported"]:
        # a mesh choice made without a result it could have had asks for the
        # sweep to be collected again; meshes it was made without on purpose
        # (a partial collect) only label it
        mesh = p3s["selection_text"]
        n_without = p3s.get("n_without", 0)
        if n_new:
            return Stage("next", name,
                         f"{n_new} mesh(es) finished after {mesh} was chosen",
                         "p3_collect", details=details)
        if n_queued > n_without:
            return Stage("run", name,
                         f"mesh {mesh} chosen; {n_queued - n_without} mesh(es) "
                         "submitted since are queued or running",
                         then="p3_collect", details=details)
        without = (
            f"; chosen without {n_without} unfinished mesh(es)" if n_without else ""
        )
        if p3s["exported"]:
            return Stage("done", name, f"kappa(T) exported (mesh {mesh}){without}")
        return Stage("next", name, f"mesh {mesh} selected{without}", "p3_collect")
    if p3s["failed"]:
        return Stage("fail", name, f"force calcs {p3s['force_text']}",
                     "p3_resubmit", details=details)
    if not p3s["displaced"]:
        return Stage("next", name, "no displacements yet", "p3_submit")
    if p3s.get("forces_unsent"):
        return Stage("next", name, f"force calcs {p3s['force_text']}",
                     "p3_submit", details=details)
    if not p3s["forces_done"]:
        return Stage("run", name, f"force calcs {p3s['force_text']}",
                     then="p3_fc", details=details + [_STOPPED_HINT % "Workflow 5 > 7"])
    if not p3s["fc_done"]:
        return Stage("next", name, "force calcs finished", "p3_fc")
    if not p3s.get("n_rta", p3s["n_kappa"]):
        if n_queued:
            return Stage("run", name, f"RTA sweep: {still}, none finished yet",
                         then="p3_collect", details=details)
        if p3s.get("sweep_unsent"):
            return Stage("next", name, f"RTA sweep {NOT_SUBMITTED} (dry run)",
                         "p3_sweep", details=details)
        return Stage("next", name, "force constants done", "p3_sweep")
    if n_queued:
        return Stage("run", name, f"RTA sweep: {p3s['kappa_text']}; {still}",
                     then="p3_collect", details=details)
    return Stage("next", name, f"RTA sweep finished ({p3s['kappa_text']})",
                 "p3_collect", details=details)


# a structure with imaginary modes goes no further until they are followed
_UNSTABLE_WAIT = "unstable - follow its soft modes first (stage 3)"
# Branch B calculations a structure does without unless asked for: the HSE06
# gap is the costliest of them, and AMSET runs without it (bands unscissored)
_OPTIONAL_ELECTRICAL = ("hybrid_gap",)


def _branch_b_can_start(status):
    """Branch B starts once the BORN run is set up - its dielectric check
    starts from it - or when a metal needs none."""
    ph = status["phonopy"]
    return bool(
        ph.get("born_calc_set_up") or ph.get("born_file")
        or (status.get("born") or {}).get("kind") == "metal"
    )


def _stage_electrical(status):
    elec = status["electrical"]
    name = "6 Electrical (B)"
    if not status["optimised"]:
        return Stage("wait", name, "after the optimisation (stage 2)")
    if elec.get("error"):
        return Stage("fail", name, elec["text"])
    if not elec["started"]:
        # Branch B starts on a structure whose phonons are stable: one that
        # turns out unstable is replaced by its distortion, and its Branch B
        # runs (the HSE06 gap among them) would be wasted
        ph = status["phonopy"]
        if not ph.get("force_sets"):
            return Stage("wait", name, "after the phonons (stage 3) - Branch B "
                         "starts once they are shown stable")
        if ph.get("unstable"):
            return Stage("wait", name, _UNSTABLE_WAIT)
        if not _branch_b_can_start(status):
            return Stage("wait", name, "after the BORN run is set up (Workflow 4 > 1)"
                         " - its dielectric check starts from it")
        if ph.get("stability_stale") or "not checked" in ph.get("stability_text", ""):
            return Stage("next", name, "not started (submitting runs the phonon "
                         "stability check first)", "elec_submit")
        return Stage("next", name, "not started", "elec_submit")
    states = dict(elec.get("states", {}))
    details = [f"{label:<16}: {text}" for label, text in elec["rows"]]
    details.append(f"{'Band gaps':<16}: {elec['gaps_text']}")
    # an optional calculation never set up is left out of the count
    for prop in _OPTIONAL_ELECTRICAL:
        if states.get(prop) == "none":
            del states[prop]
            details.append(
                f"optional: {_ELEC_SHORT.get(prop, prop)} not run (pick it in "
                "Workflow 6 > 1 to scissor the bands)"
            )
    n_done = sum(state == "complete" for state in states.values())
    counted = f"{n_done}/{len(states)} calculations finished"
    unsent = [s for s in states.values() if s in ("prepared", "none")]
    running = [s for s in states.values() if s in ("submitted", "unknown")]
    if unsent:
        return Stage("next", name, f"{counted}, {len(unsent)} not submitted",
                     "elec_submit", details=details)
    if running:
        return Stage("run", name, counted, then="elec_collect", details=details)
    if not elec["collected"]:
        return Stage("next", name, counted, "elec_collect", details=details)
    return Stage("done", name, f"{counted}; AMSET settings written")


def _stage_amset(status):
    amset = status["amset"]
    name = "7 AMSET"
    if not status["optimised"]:
        return Stage("wait", name, "after stages 5, 6 and the POP frequency")
    if amset.get("error"):
        return Stage("fail", name, amset["text"])
    if not amset["started"]:
        return Stage("wait", name, "needs Branch B (stage 6) and the POP frequency")
    optional = [
        f"optional: {m.label} - {m.step} (else the bands are unscissored)"
        for m in amset.get("optional") or ()
    ]
    if not amset["ready"]:
        missing = ", ".join(m.label for m in amset["missing"])
        steps = [f"{m.label:<29} {m.step}" for m in amset["missing"]]
        if (status.get("born") or {}).get("kind") == "metal":
            from gogophono.phonopy_calcs.phonopy_process import SEMICONDUCTOR_MARKER

            # a metal has no dielectric tensors or POP frequency to give
            return Stage(
                "wait", name, "treated as a metal - it has no dielectric or POP "
                "frequency for AMSET",
                details=[
                    "If it is a semiconductor whose gap PBE closes: run the HSE06 "
                    "gap (Workflow 6 > 1),",
                    f"or create an empty file named {SEMICONDUCTOR_MARKER} in the "
                    "structure's folder;",
                    "then it needs a BORN run (Workflow 4 > 1) like any "
                    "semiconductor.",
                ],
            )
        return Stage("wait", name, f"needs: {missing}", details=steps + optional)
    if amset.get("results"):
        return Stage("done", name, amset["progress_text"])
    step = amset.get("next_step") or ""
    action = next((a for path, a in _AMSET_ACTION.items() if path in step), None)
    if action:
        return Stage("next", name, amset["progress_text"], action, details=optional)
    return Stage("run", name, amset["progress_text"], details=optional)


def _stage_zt(status, struct_dir, p3_stage=None, amset_stage=None):
    from gogophono.transport import zt

    name = "  zT"
    if not status["optimised"]:
        return Stage("wait", name, "after stages 5 and 7")
    opt_path = find_opt_final(Path(struct_dir))
    zt_csv = zt.zt_csv_path(opt_path)
    inputs = [zt.transport_csv_path(opt_path), zt.kappa_csv_path(opt_path)]
    have_t, have_k = (p.is_file() for p in inputs)
    # zT is built from the two stages' results; while either is being
    # collected again (or still running after a partial collect), wait for it
    redoing = [
        f"{label} ({stage.name.split()[0]})"
        for label, stage in (("kappa(T)", p3_stage), ("AMSET", amset_stage))
        if stage is not None and stage.tag != "done"
    ]
    if zt_csv.is_file():
        if redoing:
            return Stage("wait", name, f"{zt.ZT_CSV} written, but the "
                         f"{' and '.join(redoing)} results are being redone")
        if have_t and have_k and zt_csv.stat().st_mtime < max(
            p.stat().st_mtime for p in inputs
        ):
            return Stage("next", name, "AMSET or kappa(T) results changed since "
                         f"{zt.ZT_CSV} was written", "zt")
        return Stage("done", name, f"{zt.ZT_CSV} written (figures: Workflow z)")
    if have_t and have_k:
        if redoing:
            return Stage("wait", name,
                         f"after the {' and '.join(redoing)} results are redone")
        return Stage("next", name, "AMSET and kappa(T) results ready", "zt")
    needs = [
        text for text, ok in (("AMSET results (7)", have_t),
                              ("the kappa(T) export (5)", have_k)) if not ok
    ]
    return Stage("wait", name, f"needs {' and '.join(needs)}")


def structure_stages(status, struct_dir, replaced=None):
    """The checklist of one structure, as a list of :class:`Stage`."""
    conv = _stage_convergence(status)
    screen = status["screen"]
    # thresholds computed while the sweep still runs (chosen on purpose) are
    # enough for the optimisation: it reads them, not the sweep
    opt_ready = conv.tag == "done" or (
        conv.tag == "run" and status["processed"]
        and not (screen["needed"] and not screen["done"])
    )
    p3 = _stage_phono3py(status)
    amset = _stage_amset(status)
    return [
        conv,
        _stage_optimisation(status, opt_ready),
        _stage_phonons(status, replaced),
        _stage_born(status),
        _stage_pop(status),
        p3,
        _stage_electrical(status),
        amset,
        _stage_zt(status, struct_dir, p3, amset),
    ]


def _next_line(stages, replaced):
    if replaced:
        return "Next: nothing - superseded (the batch options skip it)"
    todo = [ACTIONS[s.action][0] for s in stages
            if s.tag in ("next", "fail") and s.action]
    todo = list(dict.fromkeys(todo))
    if todo:
        return "Next: " + ", ".join(todo)
    if all(s.tag == "done" for s in stages):
        return "Next: nothing - every stage is done"
    if any(s.tag == "run" for s in stages):
        return "Next: nothing to run until the running jobs finish"
    return "Next: nothing to run yet"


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
        "states": states,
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
    # results count once they cover what has finished: every run, or the
    # part collected on purpose with nothing finished since
    results = amset_runs.results_state(opt_dir) in ("current", "partial")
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
    return scan_tree(parent_dir)[1]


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


def born_facts(struct_dir):
    """What the BORN stage needs to know beyond the files: ``kind`` (from
    :func:`phonopy_process.born_status`), the semi-local ``gap``, the
    ``semiconductor`` reason for a gapless one treated as gapped, and a due
    ``rebuild`` (:func:`electrical.born_rebuild_state`)."""
    from gogophono.phonopy_calcs import phonopy_process as pp
    from gogophono.tensors import electrical

    opt_dir = find_opt_final(Path(struct_dir))
    kind, gap = pp.born_status(opt_dir)
    facts = {"kind": kind, "gap": gap, "semiconductor": None, "rebuild": None}
    if kind == "missing" and gap is not None and gap <= pp.METALLIC_GAP:
        facts["semiconductor"] = pp.semiconductor_reason(opt_dir)
    if kind == "present":
        facts["rebuild"] = electrical.born_rebuild_state(opt_dir)
    return facts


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
    born = {}
    if opt["optimised"] and phonopy.get("started"):
        try:
            born = born_facts(struct_dir)
        except Exception:
            born = {}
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
        "conv_n_done": done,
        "conv_n_total": total,
        "conv_record": read_processed_record(conv_dir),
        "conv_done": total is not None and done >= total,
        "conv_failed": _is_failed_text(conv_text),
        "proc_text": proc_text,
        "processed": proc_text != "pending",
        "screen": screen,
        "opt": opt,
        "optimised": opt["optimised"],
        "opt_failed": opt["failed"],
        "phonopy": phonopy,
        "born": born,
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


def _print_summary(counts, todo, total, n_superseded=0):
    """Per-stage counts over the batch, then the options to run now."""
    left_out = f" ({n_superseded} superseded left out)" if n_superseded else ""
    print(f"Summary over {total} structure(s){left_out}:")
    head = "".join(f"{STAGE_TAGS[t]:>9}" for t in TAG_ORDER)
    print(f"    {'stage':<18}{head}")
    for name, tally in counts.items():
        cells = "".join(f"{(tally[t] or '.'):>9}" for t in TAG_ORDER)
        print(f"    {name:<18}{cells}")
    if not todo:
        print("\nNothing to run now: every stage is done, running or waiting.")
        return
    print("\nTo do now (each option acts on every structure that is ready):")
    order = list(ACTIONS)
    for action in sorted(todo, key=order.index):
        path, what = ACTIONS[action]
        names = todo[action]
        shown = ", ".join(names[:6]) + (f" + {len(names) - 6} more" if len(names) > 6 else "")
        print(f"    {path:<15} {what:<42} {shown}")


JOB_TABLE_NAME = "batch_job_ids.csv"
JOB_TABLE_COLUMNS = (
    "structure", "folder", "script", "job_id", "status", "date", "earlier_job_ids",
)


def write_job_table(parent_dir, structures, gas_opts=()):
    """Write every recorded job submission to ``batch_job_ids.csv``.

    One row per job script (and optimisation folder) of each structure and
    gas-phase optimisation: the scheduler's job ID of its latest submission,
    whether that was queued, a dry run or refused, when, and the IDs of earlier
    submissions of the same script - to look a problem structure's jobs up
    (``sacct -j <id>``) after their output is gone. Returns the path, or None
    when nothing was recorded.
    """
    import csv

    rows = []
    for folder in [*structures, *gas_opts]:
        for record in submission.job_records(folder):
            rows.append({
                "structure": Path(folder).name,
                **record,
                "job_id": record["job_id"] or "",
                "earlier_job_ids": " ".join(record["earlier_job_ids"]),
            })
    if not rows:
        return None
    path = Path(parent_dir) / JOB_TABLE_NAME
    try:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=JOB_TABLE_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError:
        return None
    return path


def report_progress(parent_dir):
    """Print a progress report for everything under ``parent_dir``.

    Each crystal structure gets a checklist of its stages - convergence,
    optimisation, phonons, BORN, the POP frequency, phono3py (Branch A), the
    electrical properties (Branch B), AMSET and zT - one line each saying
    whether it is done, running, ready for its next option (named as a path
    from the Workflow menu), waiting on an earlier stage, or failed, with the
    detail of a stage that is under way indented beneath it. A summary then
    counts each stage over the batch and lists the options to run now, with
    the structures each will act on. Gas-phase reference molecules are
    reported separately with only their optimisation status.
    """
    parent = Path(parent_dir)
    structures, gas_opts = scan_tree(parent)

    if not structures and not gas_opts:
        print(
            f"No calculations found under {parent} "
            f"(looked for '{CONV_DIR_NAME}' and '{GAS_DIR_NAME}' folders)."
        )
        return

    print(f"\n=== Calculation progress: {parent} ===\n")
    print(LEGEND)

    if structures:
        print(f"\nCrystal structures ({len(structures)}):\n")
        n_unstable = n_superseded = n_unreplaced = 0
        counts = {}  # stage name -> {tag: n}
        todo = {}  # action -> [structure names]
        n_reported = 0
        for i, struct in enumerate(structures, 1):
            try:
                status = structure_status(struct)
            except Exception as exc:
                print(f"[{i}] {Path(struct).name}: ERROR reading status: {exc}\n")
                continue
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
                    f"    Superseded by {replaced.get('superseded_by', '?')} "
                    f"({reason}; batch stages skip this structure)"
                )
            stages = structure_stages(status, struct, replaced)
            n_reported += not replaced
            for stage in stages:
                print(stage.line())
                if stage.tag != "done":
                    for detail in stage.details:
                        print(f"{'':<32}{detail}")
                if replaced:  # the batch options skip it: not counted
                    continue
                counts.setdefault(stage.name.strip(), dict.fromkeys(TAG_ORDER, 0))[
                    stage.tag
                ] += 1
                if stage.tag in ("next", "fail") and stage.action:
                    names = todo.setdefault(stage.action, [])
                    if status["name"] not in names:
                        names.append(status["name"])
            if status["failed"]:
                # the scheduler's IDs, to look the failed jobs up (sacct)
                ids = submission.latest_job_ids(struct)
                if ids:
                    print("    Job IDs: " + ", ".join(
                        f"{folder} {job}" for folder, job in ids.items()
                    ))
            print(f"    {_next_line(stages, replaced)}\n")

        if n_reported:
            _print_summary(counts, todo, n_reported, n_superseded)
        if n_unstable or n_superseded:
            print(
                f"\nStability: {n_unstable}/{len(structures)} unstable (last "
                f"recorded check), {n_superseded} superseded by a soft-mode "
                "distortion."
            )
            if n_unreplaced:
                print(
                    f"  {n_unreplaced} unstable structure(s) not yet replaced: "
                    "Workflow 3 > 4 (follow soft modes) writes their distorted "
                    "structures."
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

    table = write_job_table(parent, structures, gas_opts)
    if table:
        print(f"\nJob IDs of every submission: {table}")
