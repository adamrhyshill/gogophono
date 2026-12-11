"""Electrical property calculations: the material tensors AMSET needs.

This is Branch B of the zT workflow. It runs in parallel with the phono3py
branch, once the structure is optimised and its phonon folder (and the BORN /
dielectric run) is set up. Each property follows the SrTiO3 reference run
(3B_vasp_amset_stage):

=============  ==================================  ===============================
property       calculation                         AMSET setting
=============  ==================================  ===============================
elastic        one IBRION = 6, ISIF = 3 run on     elastic_constant (TOTAL, relaxed
               the optimised cell (3_Elastic)      ion, GPa)
deformation    ``amset deform create``, then a     deformation_potential
               static ICORELEVEL = 1 run on the    (deformation.h5)
               bulk cell and each strained cell,
               then ``amset deform read``
               (2_Deformation)
dielectric     the BORN run (2_phonopy_calcs/      static_dielectric,
               born_calc) repeated on 2x and 3x    high_frequency_dielectric,
               its k-mesh (4_Dielectric/1-3), and  piezoelectric_constant
               the converged mesh's tensors used
=============  ==================================  ===============================

The dielectric k-mesh check matters: in the SrTiO3 run the static dielectric
was 287 on the optimisation's 6x6x6 mesh, but 351.95 on 12x12x12 and 352.10 on
18x18x18. The BORN run alone (on the optimisation's mesh) would have been 18%
low. The electronic part (epsilon_inf) changed by only 0.6%.

Not produced here: AMSET's ``pop_frequency``. The POP frequency is a phonon
property, built from the harmonic force constants (FORCE_SETS, workflow stage 3)
and the Born charges (BORN, stage 4); see
:func:`gogophono.phonopy_calcs.phonopy_process.phonopy_pop_frequency`. The
settings file written here picks it up from analysis/phonons/pop_frequency.yaml
when it exists, and flags it as missing when it does not.

Layout::

    <structure>/3_electrical_calcs/
        elastic/                 the IBRION = 6 run
        deformation/             POSCAR (bulk), POSCAR-NN (amset deform create),
                                 disp-00 (bulk), disp-01 ... (static runs),
                                 deformation.h5
        dielectric/k_<mesh>/     the BORN run's inputs on a denser mesh
    <structure>/analysis/electrical/
        elastic_tensor.csv       (+ _ieee, _input)
        dielectric_convergence.csv
        dielectric_tensors.csv   the chosen mesh's tensors, in every frame
        amset_material_settings.yaml
"""

import csv
import math
import shutil
import subprocess as sp
from pathlib import Path

import numpy as np
from importlib_resources import files

import gogophono.io_menu.hpc_scripts as hpc
import gogophono.tools.vasp_parse as vp
from gogophono.io_menu.file_validation import validate_opt_dir
from gogophono.io_menu.output import say
from gogophono.phonopy_calcs import phonopy_process as pp
from gogophono.tensors import vasp_tensors as vt
from gogophono.tools import submission, symmetry, tensor_frames

ELEC_DIR_NAME = pp.ELEC_DIR_NAME
ELASTIC_DIR = "elastic"
DEFORM_DIR = "deformation"
DIELECTRIC_DIR = "dielectric"
ANALYSIS_SUBDIR = pp.ANALYSIS_SUBDIRS[ELEC_DIR_NAME]

PROPERTIES = ("elastic", "deformation", "dielectric")

ELASTIC_SUB = "elastic_VASP.sub"
DEFORM_SUB_STEM = "deformation_VASP"
DIELECTRIC_SUB = "dielectric_VASP.sub"

SETTINGS_NAME = "amset_material_settings.yaml"
DEFORMATION_H5 = "deformation.h5"

# Elastic constants by finite differences: VASP strains the cell (+-1.5%, six
# strains) and displaces each ion, both as central differences (NFREE = 2). The
# stress-strain fit needs the stress converged with the basis, so ENCUT is
# raised to at least 1.3x the POTCARs' largest ENMAX (VASP wiki, ENCUT): the
# energy-converged ENCUT from the convergence test can be lower than that.
ELASTIC_TAGS = {"IBRION": 6, "ISIF": 3, "NSW": 1, "NFREE": 2, "POTIM": 0.015}
ELASTIC_ENCUT_FACTOR = 1.3

# Deformation potentials: a static run on each strained cell and on the bulk.
# The cells must not relax (the strain is the point), so IBRION = -1, NSW = 0
# rather than the reference's one-step IBRION = 2, ISIF = 3. ICORELEVEL = 1 makes
# VASP write the core levels AMSET aligns the bands with; all runs share one
# k-mesh, which AMSET checks.
DEFORM_TAGS = {"IBRION": -1, "NSW": 0, "ISIF": 2, "ICORELEVEL": 1}

# k-meshes for the dielectric check, as multiples of the BORN run's mesh (the
# reference used 1x, 2x and 3x: 6, 12 and 18 per axis). The BORN run is the 1x
# point.
DIELECTRIC_K_FACTORS = (2, 3)
# a mesh is converged when its tensor is within this (relative, Frobenius norm)
# of the next denser mesh's
DIELECTRIC_CONV_TOL = 0.02

# AMSET settings in the order the reference settings.yaml lists them
SETTINGS_ORDER = (
    "deformation_potential",
    "elastic_constant",
    "static_dielectric",
    "high_frequency_dielectric",
    "piezoelectric_constant",
    "pop_frequency",
)

POP_NOTE = (
    "needs the PHONON branch, not this one: harmonic phonons (FORCE_SETS, "
    "workflow stage 3) and the BORN file (stage 4), then Phonopy -> BORN -> "
    "'Compute POP frequency', or Workflow -> Batch analysis -> 'Batch POP "
    "frequencies'"
)


# ---------------------------------------------------------------------------
# paths and state


def elec_folder(opt_path):
    """The 3_electrical_calcs folder alongside the optimisation folder."""
    return Path(opt_path).parent / ELEC_DIR_NAME


def analysis_folder(opt_path):
    return pp._analysis_folder(opt_path, ANALYSIS_SUBDIR)


def born_calc_folder(opt_path):
    return pp._phon_folder(opt_path) / "born_calc"


def _complete(outcar):
    return Path(outcar).is_file() and vp.check_complete(outcar) != -1


def _deform_runs(folder):
    """The disp-NN run folders of a deformation folder, bulk (all zeros) first."""
    runs = [
        d for d in Path(folder).glob("disp-*")
        if d.is_dir() and d.name.split("-")[-1].isdigit()
    ]
    return sorted(runs, key=lambda d: (int(d.name.split("-")[-1]) != 0, d.name))


def _numbered_poscars(folder):
    return sorted(
        p for p in Path(folder).glob("POSCAR-*") if p.name.split("-")[-1].isdigit()
    )


def _dielectric_mesh_dirs(folder):
    return sorted(
        (d for d in Path(folder).glob("k_*") if d.is_dir()),
        key=lambda d: _mesh_size(_mesh_from_name(d.name)),
    )


def _mesh_from_name(name):
    try:
        return [int(n) for n in name[2:].split("x")]
    except ValueError:
        return [0, 0, 0]


def _mesh_size(mesh):
    return math.prod(mesh)


def property_states(struct_dir):
    """``{property: state}`` for one structure's electrical calculations.

    States as :func:`gogophono.tools.submission.job_state` gives them
    ("complete", "submitted", "prepared", "unknown", "none").
    """
    base = Path(struct_dir) / ELEC_DIR_NAME
    elastic = base / ELASTIC_DIR
    deform = base / DEFORM_DIR
    diel = base / DIELECTRIC_DIR

    runs = _deform_runs(deform) if deform.is_dir() else []
    n_cells = len(_numbered_poscars(deform)) if deform.is_dir() else 0
    deform_done = (deform / DEFORMATION_H5).is_file() or (
        bool(runs) and len(runs) >= n_cells
        and all(_complete(r / "OUTCAR") for r in runs)
    )

    meshes = _dielectric_mesh_dirs(diel) if diel.is_dir() else []
    return {
        "elastic": submission.job_state(
            elastic, ELASTIC_SUB,
            done=_complete(elastic / "OUTCAR"),
            has_output=(elastic / "OUTCAR").is_file(),
        ),
        "deformation": submission.job_state(
            deform, f"{DEFORM_SUB_STEM}*.sub",
            done=deform_done, has_output=bool(runs),
        ),
        "dielectric": submission.job_state(
            diel, f"k_*/{DIELECTRIC_SUB}",
            done=bool(meshes) and all(_complete(d / "OUTCAR") for d in meshes),
            has_output=any((d / "OUTCAR").is_file() for d in meshes),
        ),
    }


def report_status(opt_path):
    """Print where each electrical calculation (and the POP frequency) stands."""
    struct_dir = Path(opt_path).parent
    states = property_states(struct_dir)
    print(f"Electrical property calculations in {elec_folder(opt_path)}:")
    for prop in PROPERTIES:
        print(f"  {prop:<12} {states[prop]}")
    born = "present" if (pp._phon_folder(opt_path) / "BORN").is_file() else "missing"
    pop = _read_pop_frequency(opt_path)
    print(f"  {'BORN':<12} {born}   (stage 4; the dielectric check starts from it)")
    print(
        f"  {'POP freq.':<12} "
        + (f"{pop:.4f} THz" if pop is not None else f"missing - {POP_NOTE}")
    )
    settings = analysis_folder(opt_path) / SETTINGS_NAME
    if settings.is_file():
        print(f"  AMSET settings: {settings}")
    return states


# ---------------------------------------------------------------------------
# shared setup


def _job_template(name):
    return Path(files("gogophono") / "templates" / "python_jobs" / name)


def _require_opt(opt_path):
    if validate_opt_dir(Path(opt_path)):
        return True
    print(
        f"ERROR: no completed optimisation at {opt_path}. The electrical "
        "properties are computed on the optimised cell - optimise first."
    )
    return False


def _prepare_unit_cell(folder, opt_path, resources):
    """Copy the optimised cell and its inputs into ``folder``; write the INCAR.

    The INCAR comes from the (user-editable) phonon single-point template with
    the optimisation's ENCUT - the same route the phonon and BORN runs take, so
    the functional, +U and magnetic order match theirs. KPOINTS is the
    optimisation's unit-cell mesh. Returns False if an input is missing.
    """
    opt_path = Path(opt_path)
    missing = [n for n in ("POSCAR.Opt", "POTCAR", "INCAR", "KPOINTS")
               if not (opt_path / n).is_file()]
    if missing:
        print(f"ERROR: missing {missing} in {opt_path}.")
        return False
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(opt_path / "POSCAR.Opt", folder / "POSCAR")
    shutil.copy(opt_path / "POTCAR", folder / "POTCAR")
    shutil.copy(opt_path / "KPOINTS", folder / "KPOINTS")
    encut = vp.parse_incar(opt_path / "INCAR").get("ENCUT")
    if encut is None:
        _, encut = vp.get_default_cutoffs_from_potcar(folder / "POTCAR")
    vp.write_incar(
        folder / "INCAR", encut, "INCAR", "phon", resources.cores, resources.nodes
    )
    return True


def _write_and_submit(folder, driver, job_name, sub_name, resources, dry_run):
    shutil.copy(_job_template(driver), folder)
    contents = hpc.write_job_script(
        driver, job_name, resources.cores, resources.time, resources.nodes
    )
    if contents is None:
        return False
    path = folder / sub_name
    path.write_text(contents)
    return pp._submit_or_dry(path, dry_run)


# ---------------------------------------------------------------------------
# elastic constants


def elastic_submit(opt_path, resources=hpc.JobResources(12, "1-0", 1), dry_run=False):
    """Set up and submit the elastic-constant run (IBRION = 6, ISIF = 3).

    Returns True when it was submitted (or prepared, in a dry run).
    """
    if not _require_opt(opt_path):
        return False
    folder = elec_folder(opt_path) / ELASTIC_DIR
    resources = hpc.resolve_resources_for_poscar(resources, Path(opt_path) / "POSCAR.Opt")
    if not _prepare_unit_cell(folder, opt_path, resources):
        return False
    incar = folder / "INCAR"

    # stress needs a higher cutoff than the energy does
    try:
        _, enmax = vp.get_default_cutoffs_from_potcar(folder / "POTCAR")
    except Exception:
        enmax = None
    if enmax:
        encut = float(vp.parse_incar(incar).get("ENCUT", 0) or 0)
        floor = math.ceil(ELASTIC_ENCUT_FACTOR * enmax)
        if encut < floor:
            vp.incar_change(incar, ["ENCUT"], [floor], add_missing=True)
            print(
                f"ENCUT raised {encut:g} -> {floor} eV for the elastic run "
                f"({ELASTIC_ENCUT_FACTOR}x the largest ENMAX, {enmax:g} eV): the "
                "elastic constants come from the stress, which converges more "
                "slowly with the basis than the energy."
            )

    vp.incar_change(
        incar, list(ELASTIC_TAGS), list(ELASTIC_TAGS.values()), add_missing=True
    )
    print(f"Submitting the elastic-constant run (IBRION = 6, ISIF = 3) in {folder}.")
    return _write_and_submit(
        folder, "run_single.py", "VASP_elastic", ELASTIC_SUB, resources, dry_run
    )


def elastic_collect(opt_path):
    """Read the relaxed-ion elastic tensor and write it in every frame.

    Returns the 6x6 tensor (GPa, standard Voigt), or None.
    """
    folder = elec_folder(opt_path) / ELASTIC_DIR
    outcar = folder / "OUTCAR"
    if not outcar.is_file():
        print(f"ERROR: no OUTCAR in {folder}. Submit the elastic run first.")
        return None
    if not _complete(outcar):
        print(f"ERROR: the elastic run in {folder} has not finished cleanly.")
        return None
    elastic = vt.read_elastic(outcar)
    total = (elastic or {}).get("total")
    if total is None:
        print(
            f"ERROR: no 'TOTAL ELASTIC MODULI' table in {outcar} - the run needs "
            "IBRION = 6 and ISIF >= 3."
        )
        return None

    out_dir = analysis_folder(opt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        written = tensor_frames.write_elastic_frames(
            out_dir / "elastic_tensor.csv", total, folder / "POSCAR"
        )
    except Exception as exc:
        print(f"WARNING: elastic tensor not rotated into other frames ({exc}).")
        written = []
        _write_matrix_csv(out_dir / "elastic_tensor.csv", total)
        written.append(out_dir / "elastic_tensor.csv")

    print("Elastic tensor (relaxed ion, GPa; xx yy zz yz xz xy):")
    for row in total:
        print("  " + " ".join(f"{v:9.2f}" for v in row))
    print("Written to " + ", ".join(str(p) for p in written))
    return total


def _write_matrix_csv(path, matrix):
    with open(path, "w", newline="") as handle:
        csv.writer(handle).writerows(np.round(np.asarray(matrix), 4).tolist())


# ---------------------------------------------------------------------------
# deformation potentials


def _amset(folder, args, action):
    """Run an ``amset`` command in ``folder``; the CompletedProcess or None."""
    try:
        return sp.run(
            ["amset", *args], cwd=folder, check=True, capture_output=True, text=True
        )
    except FileNotFoundError:
        print(
            f"ERROR: could not {action}: the 'amset' command was not found. "
            "Install AMSET (pip install amset) in the environment gogophono runs "
            "in, or load the module that provides it."
        )
    except sp.CalledProcessError as exc:
        print(f"ERROR: could not {action}: amset failed.")
        print((exc.stdout or "") + (exc.stderr or ""))
    return None


def deformation_submit(
    opt_path, resources=hpc.JobResources(12, "1-0", 1), dry_run=False
):
    """Strain the optimised cell with ``amset deform create`` and submit the runs.

    AMSET writes only the strained cells (POSCAR-01, ...); the bulk cell is
    added as POSCAR-00 (zeros to the same width), since ``amset deform read``
    needs the undeformed run first. Each cell is a static run in its own
    disp-NN folder, submitted as a job array. Returns True on submission.
    """
    if not _require_opt(opt_path):
        return False
    folder = elec_folder(opt_path) / DEFORM_DIR
    resources = hpc.resolve_resources_for_poscar(resources, Path(opt_path) / "POSCAR.Opt")
    if not _prepare_unit_cell(folder, opt_path, resources):
        return False
    vp.incar_change(
        folder / "INCAR", list(DEFORM_TAGS), list(DEFORM_TAGS.values()),
        add_missing=True,
    )

    # a fresh set every time: stale cells from an earlier create would be run
    for old in _numbered_poscars(folder):
        old.unlink()
    symprec = f"{symmetry.get_symprec():g}"
    if _amset(
        folder, ["deform", "create", "-f", "POSCAR", "-s", symprec],
        "create the deformed cells",
    ) is None:
        return False
    strained = _numbered_poscars(folder)
    if not strained:
        print(f"ERROR: amset deform create wrote no POSCAR-NN files in {folder}.")
        return False
    width = len(strained[0].name.split("-")[-1])
    shutil.copy(folder / "POSCAR", folder / f"POSCAR-{'0' * width}")
    n_cells = len(strained) + 1
    print(
        f"{len(strained)} symmetry-distinct strained cell(s) from amset deform "
        f"create (symprec {symprec}), plus the bulk cell as disp-{'0' * width}."
    )

    print(f"Submitting {n_cells} static ICORELEVEL = 1 run(s) as a job array in {folder}.")
    shutil.copy(_job_template("run_phon_sp.py"), folder)
    paths = pp._submit_array_jobs(
        folder, "run_phon_sp.py", "VASP_deform", DEFORM_SUB_STEM, resources,
        n_cells, pp.PHON_ARRAY_MAX_CONCURRENT, dry_run,
    )
    return paths is not None


def deformation_collect(opt_path):
    """Build deformation.h5 with ``amset deform read`` (bulk first).

    Returns the deformation.h5 path, or None.
    """
    folder = elec_folder(opt_path) / DEFORM_DIR
    runs = _deform_runs(folder) if folder.is_dir() else []
    if not runs:
        print(f"ERROR: no disp-NN runs in {folder}. Submit the deformation runs first.")
        return None
    if int(runs[0].name.split("-")[-1]) != 0:
        print(f"ERROR: no bulk (disp-00) run in {folder}; amset needs it first.")
        return None
    expected = len(_numbered_poscars(folder))
    unfinished = [r.name for r in runs if not _complete(r / "OUTCAR")]
    if unfinished or len(runs) < expected:
        print(
            f"ERROR: {len(runs) - len(unfinished)} of {max(expected, len(runs))} "
            f"deformation run(s) finished in {folder}"
            + (f"; not finished: {', '.join(unfinished)}" if unfinished else "")
            + ". Wait for the jobs (or resubmit) and try again."
        )
        return None

    symprec = f"{symmetry.get_symprec():g}"
    result = _amset(
        folder,
        ["deform", "read", "-s", symprec, *[r.name for r in runs]],
        "read the deformation potentials",
    )
    if result is None:
        return None
    say(result.stdout)
    h5 = folder / DEFORMATION_H5
    if not h5.is_file():
        print(f"ERROR: amset deform read did not write {h5}.")
        return None
    print(f"Deformation potentials written to {h5} ({len(runs) - 1} strained cells).")
    return h5


# ---------------------------------------------------------------------------
# dielectric tensors (k-mesh convergence of the BORN run)


def dielectric_submit(
    opt_path,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
    factors=DIELECTRIC_K_FACTORS,
):
    """Repeat the BORN/dielectric run on denser k-meshes.

    Starts from 2_phonopy_calcs/born_calc - the inputs the BORN run was set up
    with (method, IBRION, Gamma-centred mesh, MAGMOM) - and writes one
    k_<mesh> folder per factor in ``factors``. A mesh already finished or queued
    is left alone, so the check can be extended later. Returns True when every
    mesh needed was submitted (or prepared).
    """
    born = born_calc_folder(opt_path)
    missing = [n for n in ("INCAR", "POSCAR", "POTCAR", "KPOINTS")
               if not (born / n).is_file()]
    if missing:
        print(
            f"ERROR: the BORN/dielectric run is not set up ({born} lacks "
            f"{missing}). Submit it first (Phonopy -> BORN, or Workflow -> 4): "
            "it is the 1x point of the dielectric k-mesh check."
        )
        return False

    status, gap = pp.born_status(opt_path)
    if status == "metal":
        print(
            f"No band gap ({gap:.3f} eV): the dielectric tensors are not defined "
            "for a metal. Skipping the dielectric check."
        )
        return False
    if gap is None:
        gap_result = vp.get_band_gap_from_dir(opt_path)
        gap = gap_result[0] if gap_result else None

    parsed = pp._automatic_mesh(born / "KPOINTS")
    if parsed is None:
        print(
            f"ERROR: {born / 'KPOINTS'} is not an automatic mesh, so it cannot be "
            "scaled for the convergence check."
        )
        return False
    lines, base = parsed

    pead = vp._is_true(vp.parse_incar(born / "INCAR").get("LCALCEPS", ".FALSE."))
    resources = hpc.resolve_resources_for_poscar(resources, born / "POSCAR")
    base_folder = elec_folder(opt_path) / DIELECTRIC_DIR
    ok = True
    for factor in factors:
        mesh = [n if n <= 1 else n * factor for n in base]
        name = "k_" + "x".join(str(n) for n in mesh)
        kdir = base_folder / name
        state = submission.job_state(
            kdir, DIELECTRIC_SUB,
            done=_complete(kdir / "OUTCAR"),
            has_output=(kdir / "OUTCAR").is_file(),
        )
        if state in ("complete", "submitted", "unknown"):
            print(f"  {name}: already {'finished' if state == 'complete' else 'queued'} - left alone.")
            continue
        kdir.mkdir(parents=True, exist_ok=True)
        for n in ("INCAR", "POSCAR", "POTCAR"):
            shutil.copy(born / n, kdir / n)
        new_lines = list(lines)
        new_lines[3] = "  ".join(str(n) for n in mesh) + "\n"
        (kdir / "KPOINTS").write_text("".join(new_lines))
        if pead:
            # the safe finite field shrinks as the mesh grows (E < gap / 10 a N)
            field = pp._prepare_pead(kdir, gap)
            if field is not None:
                vp.incar_change(
                    kdir / "INCAR", ["EFIELD_PEAD"],
                    [f"{field:.2g} {field:.2g} {field:.2g}"], add_missing=True,
                )
        print(
            f"Submitting the dielectric run on {'x'.join(map(str, mesh))} "
            f"({factor}x the BORN run's {'x'.join(map(str, base))}) in {kdir}."
        )
        ok = _write_and_submit(
            kdir, "run_phon_born.py", "VASP_dielectric", DIELECTRIC_SUB,
            resources, dry_run,
        ) and ok
    return ok


def _tensor_change(a, b):
    """Relative change ||a - b|| / ||b|| (Frobenius)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / norm) if norm else math.inf


def dielectric_points(opt_path):
    """The finished dielectric runs, coarsest mesh first.

    Each is ``{"label", "folder", "mesh", "tensors"}`` with ``tensors`` from
    :func:`vasp_tensors.read_dielectric`. The BORN run is the first point.
    """
    candidates = [born_calc_folder(opt_path)]
    base = elec_folder(opt_path) / DIELECTRIC_DIR
    if base.is_dir():
        candidates += _dielectric_mesh_dirs(base)
    points = []
    for folder in candidates:
        if not _complete(folder / "OUTCAR"):
            continue
        parsed = pp._automatic_mesh(folder / "KPOINTS") if (folder / "KPOINTS").is_file() else None
        mesh = parsed[1] if parsed else None
        tensors = vt.read_dielectric(folder / "OUTCAR")
        if not tensors or not tensors.get("epsilon_inf"):
            continue
        label = "BORN run" if folder.name == "born_calc" else folder.name
        points.append({"label": label, "folder": folder, "mesh": mesh, "tensors": tensors})
    points.sort(key=lambda p: _mesh_size(p["mesh"]) if p["mesh"] else 0)
    return points


def _compared(point):
    """The tensor the convergence is judged on: the static one when present."""
    t = point["tensors"]
    return t.get("epsilon_static") or t["epsilon_inf"]


def choose_dielectric(points, tol=DIELECTRIC_CONV_TOL):
    """``(point, converged, changes)`` for a coarsest-first list of points.

    The chosen point is the coarsest one within ``tol`` of the next denser
    mesh (the reference picked 12x12x12, which agreed with 18x18x18 to 0.04%).
    When no pair agrees, the densest point is returned with converged False.
    ``changes[i]`` is the change from point i to point i+1.
    """
    changes = [
        _tensor_change(_compared(a), _compared(b)) for a, b in zip(points, points[1:])
    ]
    for point, change in zip(points, changes):
        if change <= tol:
            return point, True, changes
    return (points[-1] if points else None), False, changes


def _avg_diag(matrix):
    return None if matrix is None else float(np.trace(np.asarray(matrix)) / 3.0)


def dielectric_collect(opt_path, tol=DIELECTRIC_CONV_TOL):
    """Compare the finished dielectric runs and pick the converged mesh.

    Writes dielectric_convergence.csv and the chosen mesh's tensors in every
    frame (dielectric_tensors.csv). Returns ``(point, converged)``, or None.
    """
    points = dielectric_points(opt_path)
    if not points:
        print(
            "ERROR: no finished dielectric run - neither the BORN run "
            f"({born_calc_folder(opt_path)}) nor any k-mesh in "
            f"{elec_folder(opt_path) / DIELECTRIC_DIR}."
        )
        return None
    chosen, converged, changes = choose_dielectric(points, tol)

    out_dir = analysis_folder(opt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    conv_csv = out_dir / "dielectric_convergence.csv"
    print("Dielectric k-mesh check (averages of the diagonal):")
    print(f"  {'run':<16}{'mesh':<12}{'eps_inf':>10}{'eps_static':>12}{'change':>10}")
    with open(conv_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run", "mesh", "epsilon_inf_avg", "epsilon_static_avg",
             "relative_change_to_next", "chosen"]
        )
        for i, p in enumerate(points):
            mesh = "x".join(map(str, p["mesh"])) if p["mesh"] else "?"
            e_inf = _avg_diag(p["tensors"]["epsilon_inf"])
            e_st = _avg_diag(p["tensors"].get("epsilon_static"))
            change = changes[i] if i < len(changes) else None
            writer.writerow([
                p["label"], mesh, f"{e_inf:.4f}",
                "" if e_st is None else f"{e_st:.4f}",
                "" if change is None else f"{change:.5f}",
                p is chosen,
            ])
            print(
                f"  {p['label']:<16}{mesh:<12}{e_inf:>10.3f}"
                f"{'' if e_st is None else f'{e_st:.3f}':>12}"
                f"{'' if change is None else f'{100 * change:.2f}%':>10}"
                + ("   <- chosen" if p is chosen else "")
            )

    if len(points) == 1:
        print(
            "WARNING: only one finished dielectric run, so convergence is "
            "unchecked. Submit the denser meshes (dielectric check) and collect "
            "again."
        )
    elif not converged:
        print(
            f"WARNING: no two meshes agree within {100 * tol:g}% - the densest "
            "is used, but it is NOT shown to be converged. Add a denser mesh "
            "(e.g. 4x) and collect again."
        )
    else:
        print(
            f"Converged at {chosen['label']} (within {100 * tol:g}% of the next "
            "denser mesh)."
        )

    # the BORN file (phonopy / phono3py NAC, POP frequency) is built from the
    # BORN run's mesh; say so when that mesh is not the converged one
    born_point = points[0] if points[0]["label"] == "BORN run" else None
    if born_point is not None and chosen is not born_point:
        change = _tensor_change(
            born_point["tensors"]["epsilon_inf"], chosen["tensors"]["epsilon_inf"]
        )
        if change > tol:
            print(
                f"WARNING: epsilon_inf on the BORN run's mesh differs by "
                f"{100 * change:.1f}% from the converged mesh. The BORN file (NAC "
                "and POP frequency) was built from the coarser mesh - consider "
                f"rebuilding it from {chosen['folder']}."
            )
        else:
            say(
                f"epsilon_inf on the BORN run's mesh is within {100 * change:.2f}% "
                "of the converged one, so the BORN file needs no rebuild."
            )

    tables = _write_dielectric_frames(out_dir / "dielectric_tensors.csv", chosen)
    print(f"Written to {conv_csv}" + (f" and {tables}" if tables else ""))
    return chosen, converged


def _write_dielectric_frames(path, point):
    """The chosen run's dielectric tensors, one row per frame and quantity."""
    tensors = point["tensors"]
    found = {"calc": np.eye(3)}
    try:
        found.update(tensor_frames.rotations(point["folder"] / "POSCAR"))
    except Exception:
        pass
    components = [f"{a}{b}" for a in "xyz" for b in "xyz"]
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "quantity", *components])
        for frame, rotation in found.items():
            for key in ("epsilon_inf", "epsilon_ionic", "epsilon_static"):
                if tensors.get(key):
                    value = tensor_frames.rotate(tensors[key], rotation)
                    writer.writerow([frame, key, *np.round(value, 6).ravel()])
    if len(found) > 1:
        tensor_frames.write_frames_record(
            Path(path).parent, point["folder"] / "POSCAR",
            {k: v for k, v in found.items() if k != "calc"},
        )
    return path


# ---------------------------------------------------------------------------
# AMSET material settings


def _read_pop_frequency(opt_path):
    """AMSET's pop_frequency (THz) from analysis/phonons, or None."""
    path = pp._analysis_folder(opt_path, "phonons") / "pop_frequency.yaml"
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        if line.startswith("pop_frequency:"):
            try:
                return float(line.split(":", 1)[1])
            except ValueError:
                return None
    return None


def _yaml_matrix(key, matrix):
    rows = "\n".join(
        " - [" + ", ".join(f"{v:14.8f}" for v in row) + "]" for row in matrix
    )
    return f"{key}:\n{rows}\n"


def amset_settings(opt_path, tol=DIELECTRIC_CONV_TOL):
    """``(settings, missing, notes)`` from whatever has finished so far.

    ``missing`` maps each AMSET setting that could not be filled to the reason
    (and which calculation provides it); ``notes`` are caveats on the ones
    that were.
    """
    notes = []
    folder = elec_folder(opt_path)

    elastic = None
    if _complete(folder / ELASTIC_DIR / "OUTCAR"):
        elastic = vt.read_elastic(folder / ELASTIC_DIR / "OUTCAR")

    dielectric = None
    points = dielectric_points(opt_path)
    if points:
        chosen, converged, _ = choose_dielectric(points, tol)
        dielectric = chosen["tensors"]
        if len(points) == 1:
            notes.append(
                f"dielectric tensors from {chosen['label']} alone - k-mesh "
                "convergence unchecked"
            )
        elif not converged:
            notes.append(
                f"dielectric tensors from the densest mesh ({chosen['label']}), "
                f"not converged within {100 * tol:g}%"
            )
        else:
            notes.append(f"dielectric tensors from {chosen['label']} (converged)")

    settings, missing = vt.amset_material_settings(dielectric, elastic)
    if elastic is None:
        missing["elastic_constant"] = "the elastic run has not finished"
    if dielectric is None:
        missing["static_dielectric"] = missing["high_frequency_dielectric"] = (
            "no finished dielectric run (BORN run, stage 4, or the k-mesh check)"
        )

    h5 = folder / DEFORM_DIR / DEFORMATION_H5
    if h5.is_file():
        settings["deformation_potential"] = str(h5.resolve())
    else:
        missing["deformation_potential"] = (
            "deformation.h5 not built yet (deformation runs, then 'read')"
        )

    pop = _read_pop_frequency(opt_path)
    if pop is not None:
        settings["pop_frequency"] = pop
    else:
        missing["pop_frequency"] = POP_NOTE
    return settings, missing, notes


def write_amset_settings(opt_path, tol=DIELECTRIC_CONV_TOL):
    """Write amset_material_settings.yaml from the finished calculations.

    The AMSET material-parameter block, in the reference settings.yaml's
    format; anything not available yet is a comment giving the reason, so the
    file can be rewritten as more calculations finish. Returns the path.
    """
    settings, missing, notes = amset_settings(opt_path, tol)
    out_dir = analysis_folder(opt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SETTINGS_NAME

    parts = [
        "# AMSET material parameters from gogophono's electrical property\n"
        "# calculations (3_electrical_calcs) and, for pop_frequency, the phonon\n"
        "# branch. Tensors are in the calculation frame (standard Voigt order).\n"
    ]
    parts += [f"# note: {n}\n" for n in notes]
    for key in SETTINGS_ORDER:
        if key in settings:
            value = settings[key]
            if isinstance(value, (list, tuple)):
                parts.append(_yaml_matrix(key, value))
            elif isinstance(value, float):
                parts.append(f"{key}: {value:.4f}\n")
            else:
                parts.append(f"{key}: {value}\n")
        elif key in missing:
            parts.append(f"# {key}: NOT SET - {missing[key]}\n")
    path.write_text("".join(parts))

    print(f"AMSET material settings written to {path}")
    for key in SETTINGS_ORDER:
        if key in settings:
            print(f"  {key:<26} set")
        elif key in missing:
            flag = "  <-- POP FREQUENCY NEEDED" if key == "pop_frequency" else ""
            print(f"  {key:<26} missing: {missing[key]}{flag}")
    return path
