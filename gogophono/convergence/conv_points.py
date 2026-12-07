"""The (cutoff, k-mesh) points of a convergence test, and their results.

A convergence test is a set of independent VASP single points: a cutoff sweep
at the coarsest usable k-mesh, then a k-mesh sweep at the lowest cutoff. The
points are planned when the test is set up and listed in
``convergence_points.json``; the job runs them as a job array, one point per
task (``templates/python_jobs/run_conv.py``), so they run side by side, each
asking only for one point's walltime.

Each finished point leaves ``point_result.json`` in its folder. After every
point ``convergence_test.csv`` is rebuilt from those files in plan order, so it
reads as the serial sweep's always did and the processing step needs no change.
Points finishing at the same moment can race to rebuild it, so anything that
reads it for a decision (progress, processing) counts the result files or
rebuilds it first.

Kept to light imports: run_conv.py imports this in every array task.
"""

import csv
import json
import math
import os
import uuid
from pathlib import Path

import gogophono.tools.vasp_parse as vp

PLAN_NAME = "convergence_points.json"
RESULT_NAME = "point_result.json"
CSV_NAME = "convergence_test.csv"

# the sweep: cutoffs from the POTCAR's largest ENMAX (rounded up to a whole
# step) to CUTOFF_MAX, and the k-meshes between these k-spacings (1/A)
CUTOFF_STEP = 50.0
CUTOFF_MAX = 1000.0
KSPACING_MAX_MIN = (1.250, 0.100)

CSV_HEADER = [
    "Cutoff [eV]",
    "nk_1",
    "nk_2",
    "nk_3",
    "n_k,red",
    "n_k",
    r"\rho_k [A^-3]",
    "E_0 [eV]",
    "p_ext [kbar]",
    "# SCF",
    "t [s]",
]


def point_dir_name(cutoff, kmesh):
    """The folder a point runs in, e.g. ``0450.00eV_04x04x04`` (the names the
    serial sweep used, so its finished points are reused)."""
    n1, n2, n3 = kmesh
    return "{0:0>7.2f}eV_{1:0>2}x{2:0>2}x{3:0>2}".format(cutoff, n1, n2, n3)


def plan_points(conv_dir):
    """Work out the points to test from the folder's POSCAR, POTCAR and INCAR.

    Returns ``(points, skipped)``: ``points`` is a list of dicts with ``index``
    (1-based, the array task that runs it), ``dir``, ``cutoff``, ``kmesh`` and
    ``rho``; ``skipped`` lists the k-meshes left out because the tetrahedron
    method (ISMEAR = -5) cannot run on them. Raises ValueError when there is
    nothing to test.
    """
    conv_dir = Path(conv_dir)
    poscar, potcar, incar = (conv_dir / n for n in ("POSCAR", "POTCAR", "INCAR"))

    _, enmax = vp.get_default_cutoffs_from_potcar(str(potcar))
    cutoff_min = CUTOFF_STEP * math.ceil(enmax / CUTOFF_STEP)
    n_cutoffs = int(math.floor((CUTOFF_MAX + 1.0e-5 - cutoff_min) / CUTOFF_STEP)) + 1
    if n_cutoffs < 1:
        raise ValueError(
            f"the POTCAR's ENMAX ({enmax} eV) is above the highest cutoff tested "
            f"({CUTOFF_MAX} eV)"
        )
    cutoffs = [cutoff_min + i * CUTOFF_STEP for i in range(n_cutoffs)]

    b_v, b_norm = vp.get_reciprocal_lattice_vectors_from_poscar(str(poscar))
    k_max, k_min = max(KSPACING_MAX_MIN), min(KSPACING_MAX_MIN)
    meshes = vp.generate_kpoint_meshes(b_v, b_norm, k_max, k_min)
    meshes, skipped = vp.drop_tetrahedron_unsafe_meshes(meshes, poscar, incar)
    if not meshes:
        raise ValueError("no k-point mesh left to test")

    # cutoffs at the first mesh, then the other meshes at the first cutoff
    first = meshes[0]
    pairs = [(cutoff, first) for cutoff in cutoffs]
    pairs += [(cutoffs[0], mesh) for mesh in meshes[1:]]
    points = []
    for index, (cutoff, (n1, n2, n3, rho)) in enumerate(pairs, 1):
        kmesh = [int(n1), int(n2), int(n3)]
        points.append({
            "index": index,
            "dir": point_dir_name(cutoff, kmesh),
            "cutoff": float(cutoff),
            "kmesh": kmesh,
            "rho": float(rho),
        })
    return points, [[int(n) for n in mesh[:3]] for mesh in skipped]


def write_plan(conv_dir):
    """Plan the points (:func:`plan_points`) and write them to the plan file.

    Returns ``(points, skipped)``.
    """
    points, skipped = plan_points(conv_dir)
    text = json.dumps({"points": points, "skipped_meshes": skipped}, indent=2)
    (Path(conv_dir) / PLAN_NAME).write_text(text, encoding="utf-8")
    return points, skipped


def read_plan(conv_dir):
    """The planned points, or None for a test set up before points were planned
    (or whose plan cannot be read)."""
    try:
        data = json.loads((Path(conv_dir) / PLAN_NAME).read_text(encoding="utf-8"))
        return list(data["points"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def point_result(conv_dir, point):
    """A finished point's result row (dict), or None."""
    try:
        path = Path(conv_dir) / point["dir"] / RESULT_NAME
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def record_result(conv_dir, point):
    """Read a point's finished VASP run and write its ``point_result.json``.

    Returns the result dict, or None when the run has not finished cleanly
    (no complete OUTCAR).
    """
    run = Path(conv_dir) / point["dir"]
    outcar = run / "OUTCAR"
    if not outcar.is_file():
        return None
    outcome = vp.read_outcar(str(outcar))
    if outcome is None:
        return None
    p_ext, t_elapsed = outcome
    n_kpt_red, n_kpt, _ = vp.read_ibzkpt(str(run / "IBZKPT"))
    n1, n2, n3 = point["kmesh"]
    if n_kpt != n1 * n2 * n3:
        raise ValueError(
            f"{point['dir']}: IBZKPT has {n_kpt} k-points, not the "
            f"{n1 * n2 * n3} of a {n1}x{n2}x{n3} mesh"
        )
    energies, scf_counts = vp.read_oszicar(str(run / "OSZICAR"))
    result = {
        "Cutoff [eV]": point["cutoff"],
        "nk_1": n1,
        "nk_2": n2,
        "nk_3": n3,
        "n_k,red": n_kpt_red,
        "n_k": n_kpt,
        r"\rho_k [A^-3]": point["rho"],
        "E_0 [eV]": energies[-1],
        "p_ext [kbar]": p_ext,
        "# SCF": scf_counts[-1],
        "t [s]": t_elapsed,
    }
    (run / RESULT_NAME).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def adopt_finished_runs(conv_dir, points):
    """Record a result for every point whose run finished but has none yet.

    Covers a run killed between VASP finishing and its result being written,
    and points finished by a test set up before points were planned (its
    folders have the same names). A run that cannot be read is left to run
    again. Returns the number adopted.
    """
    adopted = 0
    for point in points:
        if point_result(conv_dir, point) is not None:
            continue
        try:
            if record_result(conv_dir, point) is not None:
                adopted += 1
        except (OSError, ValueError, AssertionError, StopIteration, IndexError):
            pass
    return adopted


def finished_indices(conv_dir, points):
    """The indices of the points that have a result."""
    return [p["index"] for p in points if point_result(conv_dir, p) is not None]


def missing_indices(conv_dir, points):
    """The indices of the points still to run."""
    return [p["index"] for p in points if point_result(conv_dir, p) is None]


def write_csv(conv_dir, points=None):
    """Rebuild ``convergence_test.csv`` from the finished points, in plan order.

    Written to a temporary file and moved into place, so a reader never sees
    half a file. Returns the number of rows written, or None when the folder
    has no plan (a test set up before points were planned keeps the CSV its
    own job wrote). Nothing is written until a point has finished: an empty
    CSV would be taken for a test to process.
    """
    conv_dir = Path(conv_dir)
    if points is None:
        points = read_plan(conv_dir)
    if points is None:
        return None
    rows = [r for r in (point_result(conv_dir, p) for p in points) if r is not None]
    if not rows:
        return 0
    tmp = conv_dir / f".{CSV_NAME}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter=",", quotechar='"', quoting=csv.QUOTE_ALL)
        writer.writerow(CSV_HEADER)
        for row in rows:
            writer.writerow([row[col] for col in CSV_HEADER])
    os.replace(tmp, conv_dir / CSV_NAME)
    return len(rows)
