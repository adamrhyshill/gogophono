"""Electrical property calculations: the material tensors AMSET needs.

This is Branch B of the zT workflow. It runs in parallel with the phono3py
branch, once the structure is optimised and its phonon folder (and the BORN /
dielectric run) is set up. Each property follows the SrTiO3 reference run
(3B_vasp_amset_stage):

=============  ==================================  ===============================
property       calculation                         AMSET setting
=============  ==================================  ===============================
band           one static run on 3x the            wavefunction_coefficients
structure      optimisation's k-mesh, LWAVE on,    (wavefunction.h5), and the
               then ``amset wave`` (1_WFN/         vasprun.xml AMSET interpolates
               PBESol_high_K)
band gap       one static HSE06 run on the         bandgap (scissor)
               optimisation's mesh
               (1_WFN/Hybrid_band_gap); gaps from
               ``amset plot band --stats``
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
        wavefunction/            dense run: vasprun.xml, WAVECAR, wavefunction.h5
        hybrid_gap/              the HSE06 run
        elastic/                 the IBRION = 6 run
        deformation/             POSCAR (bulk), POSCAR-NN (amset deform create),
                                 disp-00 (bulk), disp-01 ... (static runs),
                                 deformation.h5
        dielectric/k_<mesh>/     the BORN run's inputs on a denser mesh
    <structure>/analysis/electrical/
        band_gap.yaml            both gaps; bandgap_for_amset (+ band_*.pdf)
        elastic_tensor.csv       (+ _ieee, _input)
        dielectric_convergence.csv
        dielectric_tensors.csv   the chosen mesh's tensors, in every frame
        amset_material_settings.yaml
"""

import csv
import math
import re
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
from gogophono.tools import amset_cli, submission, symmetry, tensor_frames

ELEC_DIR_NAME = pp.ELEC_DIR_NAME
WAVEFUNCTION_DIR = "wavefunction"
HYBRID_DIR = "hybrid_gap"
ELASTIC_DIR = "elastic"
DEFORM_DIR = "deformation"
DIELECTRIC_DIR = "dielectric"
ANALYSIS_SUBDIR = pp.ANALYSIS_SUBDIRS[ELEC_DIR_NAME]

PROPERTIES = ("wavefunction", "hybrid_gap", "elastic", "deformation", "dielectric")
PROPERTY_NAMES = {
    "wavefunction": "dense band structure + wavefunction",
    "hybrid_gap": "hybrid (HSE06) band gap",
    "elastic": "elastic constants",
    "deformation": "deformation potentials",
    "dielectric": "dielectric k-mesh check",
}
# what a batch submits unless asked for more: the HSE06 gap is left out, as it
# can cost more than the rest of Branch B together on a large cell, and AMSET
# runs without it (the bands are then used unscissored, which is reported)
DEFAULT_PROPERTIES = tuple(p for p in PROPERTIES if p != "hybrid_gap")

WAVEFUNCTION_SUB = "wavefunction_VASP.sub"
HYBRID_SUB = "hybrid_gap_VASP.sub"
ELASTIC_SUB = "elastic_VASP.sub"
DEFORM_SUB_STEM = "deformation_VASP"
DIELECTRIC_SUB = "dielectric_VASP.sub"

SETTINGS_NAME = "amset_material_settings.yaml"
DEFORMATION_H5 = "deformation.h5"
WAVEFUNCTION_H5 = "wavefunction.h5"
BAND_GAP_NAME = "band_gap.yaml"

# The dense band structure AMSET interpolates (its vasprun.xml) and the
# wavefunction coefficients it takes overlaps from (WAVECAR -> amset wave ->
# wavefunction.h5), in one static run. AMSET: "a k-point mesh density at least
# twice that needed to converge the total energy"; the reference used 3x
# (18x18x18 from the optimisation's 6x6x6). Gamma-centred, so the mesh holds
# Gamma and, for even meshes, the zone-boundary points where band edges sit.
WAVEFUNCTION_K_FACTOR = 3
WAVEFUNCTION_TAGS = {"IBRION": -1, "NSW": 0, "LWAVE": ".TRUE.", "LCHARG": ".FALSE."}

# The band gap AMSET's `bandgap` setting scissors the bands to. Semi-local
# functionals underestimate it (SrTiO3: PBEsol 1.645 eV, HSE06 2.902 eV), so it
# comes from a static HSE06 run on the optimisation's mesh: PBE-based
# (GGA = PE), 25% exact exchange (VASP's default AEXX), screened at 0.2 /A.
# +U is switched off - the hybrid treats the localised states itself.
HYBRID_TAGS = {
    "IBRION": -1, "NSW": 0, "LHFCALC": ".TRUE.", "HFSCREEN": 0.2, "GGA": "PE",
    "LDAU": ".FALSE.", "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
}

# a gap read from the k-mesh alone (no AMSET to interpolate) is only as good as
# the mesh: SrTiO3's hybrid run on a 6x6x6 Monkhorst-Pack mesh, which misses
# both band edges, gives 3.47 eV against AMSET's interpolated 2.902 eV
MESH_GAP_NOTE = (
    "read from the k-mesh (AMSET not available to interpolate): an overestimate "
    "when the band edges fall between k-points"
)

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
    "bandgap",
    "wavefunction_coefficients",
    "deformation_potential",
    "elastic_constant",
    "static_dielectric",
    "high_frequency_dielectric",
    "piezoelectric_constant",
    "pop_frequency",
)

POP_NOTE = (
    "comes from the phonons, not this branch: made automatically once the "
    "harmonic phonons (FORCE_SETS, Workflow 3) and the BORN file (Workflow 4) "
    "are both done (or Workflow 7 > 6; single structure: Phonopy > BORN > 4)"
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


def _single_run_state(folder, sub_name):
    return submission.job_state(
        folder, sub_name,
        done=_complete(folder / "OUTCAR"),
        has_output=(folder / "OUTCAR").is_file(),
    )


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
        "wavefunction": _single_run_state(base / WAVEFUNCTION_DIR, WAVEFUNCTION_SUB),
        "hybrid_gap": _single_run_state(base / HYBRID_DIR, HYBRID_SUB),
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
        print(f"  {PROPERTY_NAMES[prop]:<38} {states[prop]}")
    record = _read_band_gap_record(opt_path) or {}
    for run, label in (("wavefunction", "semi-local"), ("hybrid_gap", "HSE06")):
        if record.get(run):
            print(f"    {label} gap: {record[run]['gap']:.3f} eV")
    born_file = pp._phon_folder(opt_path) / "BORN"
    born = (
        "present" if pp.born_ok(born_file)
        else "UNREADABLE - build it again" if pp.born_unreadable(born_file)
        else "missing"
    )
    pop = _read_pop_frequency(opt_path)
    print(f"  {'BORN':<38} {born}   (stage 4; the dielectric check starts from it)")
    print(
        f"  {'POP frequency':<38} "
        + (f"{pop:.4f} THz" if pop is not None else f"missing - {POP_NOTE}")
    )
    settings = analysis_folder(opt_path) / SETTINGS_NAME
    if settings.is_file():
        print(f"  AMSET settings: {settings}")
    print(f"  AMSET command: {amset_cli.describe()}")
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
# band structure, wavefunction and band gap


def _gamma_mesh(kpoints_path, factor=1):
    """Make an automatic KPOINTS Gamma-centred and scale it; the new mesh or None."""
    parsed = pp._automatic_mesh(kpoints_path)
    if parsed is None:
        return None
    lines, mesh = parsed
    mesh = [n if n <= 1 else n * factor for n in mesh]
    lines[2] = "Gamma\n"
    lines[3] = "  ".join(str(n) for n in mesh) + "\n"
    Path(kpoints_path).write_text("".join(lines))
    return mesh


def wavefunction_submit(
    opt_path,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
    factor=WAVEFUNCTION_K_FACTOR,
):
    """Set up and submit the dense band-structure run (WAVECAR + vasprun.xml).

    Same functional as every other run (the phonon template), static, on
    ``factor`` x the optimisation's k-mesh, Gamma-centred, with LWAVE on for
    ``amset wave``. Its vasprun.xml is the band structure the AMSET run
    interpolates. Returns True when submitted (or prepared).
    """
    if not _require_opt(opt_path):
        return False
    folder = elec_folder(opt_path) / WAVEFUNCTION_DIR
    resources = hpc.resolve_resources_for_poscar(resources, Path(opt_path) / "POSCAR.Opt")
    if not _prepare_unit_cell(folder, opt_path, resources):
        return False
    mesh = _gamma_mesh(folder / "KPOINTS", factor)
    if mesh is None:
        print(
            f"ERROR: {folder / 'KPOINTS'} is not an automatic mesh, so it cannot "
            "be scaled for the dense band structure."
        )
        return False
    vp.incar_change(
        folder / "INCAR", list(WAVEFUNCTION_TAGS), list(WAVEFUNCTION_TAGS.values()),
        add_missing=True,
    )
    print(
        f"Submitting the dense band-structure run on {'x'.join(map(str, mesh))} "
        f"(Gamma-centred, {factor}x the optimisation's mesh, LWAVE on) in {folder}."
    )
    return _write_and_submit(
        folder, "run_single.py", "VASP_wavefunction", WAVEFUNCTION_SUB,
        resources, dry_run,
    )


def hybrid_gap_submit(
    opt_path, resources=hpc.JobResources(12, "1-0", 1), dry_run=False
):
    """Set up and submit the static HSE06 run for the band gap.

    On the optimisation's mesh, made Gamma-centred. Returns True when
    submitted (or prepared).
    """
    if not _require_opt(opt_path):
        return False
    folder = elec_folder(opt_path) / HYBRID_DIR
    resources = hpc.resolve_resources_for_poscar(resources, Path(opt_path) / "POSCAR.Opt")
    if not _prepare_unit_cell(folder, opt_path, resources):
        return False
    incar = folder / "INCAR"
    had_u = vp._is_true(vp.parse_incar(incar).get("LDAU", ".FALSE."))
    if _gamma_mesh(folder / "KPOINTS") is None:
        print(
            f"WARNING: {folder / 'KPOINTS'} is not an automatic mesh - kept as "
            "it is. Check it holds the band edges, or rely on AMSET's interpolation."
        )
    vp.incar_change(incar, ["METAGGA"], [None])
    vp.incar_change(incar, list(HYBRID_TAGS), list(HYBRID_TAGS.values()), add_missing=True)
    if had_u:
        print("+U switched off for the hybrid run (LDAU = .FALSE.).")
    print(f"Submitting the HSE06 band-gap run (static) in {folder}.")
    return _write_and_submit(
        folder, "run_single.py", "VASP_hybrid_gap", HYBRID_SUB, resources, dry_run
    )


_INDIRECT = re.compile(r"Indirect band gap:\s*(-?[\d.]+)\s*eV")
_DIRECT = re.compile(r"Direct band gap:\s*(-?[\d.]+)\s*eV")


def parse_band_stats(text):
    """The gap from ``amset plot band --stats`` output, or None.

    Returns ``{"gap", "direct_gap", "indirect", "metal"}``. AMSET prints the
    indirect line only for an indirect gap, so the fundamental gap is the
    indirect one when it is there and the direct one otherwise.
    """
    if "System is metallic" in text:
        return {"gap": 0.0, "direct_gap": None, "indirect": False, "metal": True}
    direct = _DIRECT.search(text)
    indirect = _INDIRECT.search(text)
    if not direct and not indirect:
        return None
    direct_gap = float(direct.group(1)) if direct else None
    gap = float(indirect.group(1)) if indirect else direct_gap
    return {
        "gap": gap, "direct_gap": direct_gap, "indirect": bool(indirect),
        "metal": False,
    }


def read_band_gap(opt_path, run):
    """The band gap of a finished ``run`` ("wavefunction" or "hybrid_gap").

    AMSET's interpolated value (``amset plot band --stats``, which also writes
    band_<run>.pdf beside the results) when AMSET is available, otherwise the
    gap on the k-mesh from EIGENVAL, marked as such. Returns a dict with "gap",
    "direct_gap", "indirect", "metal", "source", "mesh", or None.
    """
    folder = elec_folder(opt_path) / (
        WAVEFUNCTION_DIR if run == "wavefunction" else HYBRID_DIR
    )
    if not _complete(folder / "OUTCAR") or not (folder / "vasprun.xml").is_file():
        return None
    parsed = pp._automatic_mesh(folder / "KPOINTS") if (folder / "KPOINTS").is_file() else None
    mesh = "x".join(map(str, parsed[1])) if parsed else "?"

    out_dir = analysis_folder(opt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = _amset(
        folder,
        ["plot", "band", "vasprun.xml", "--stats", "--directory", str(out_dir),
         "--prefix", run],
        f"interpolate the {run} band structure",
        extra_env={"MPLBACKEND": "Agg"},
        quiet_missing=True,
    )
    stats = parse_band_stats(result.stdout) if result is not None else None
    if stats is not None:
        (out_dir / f"band_stats_{run}.txt").write_text(result.stdout)
        stats["source"] = "AMSET interpolation (amset plot band --stats)"
    else:
        mesh_gap = vp.get_band_gap(folder / "EIGENVAL")
        if mesh_gap is None:
            print(f"ERROR: could not read a band gap from {folder}.")
            return None
        gap = mesh_gap[0]
        stats = {
            "gap": gap, "direct_gap": None, "indirect": None,
            "metal": gap <= pp.METALLIC_GAP, "source": MESH_GAP_NOTE,
        }
    stats["mesh"] = mesh
    return stats


def collect_band_gaps(opt_path):
    """Read both band gaps and write band_gap.yaml; return ``{run: gap dict}``.

    The value for AMSET's ``bandgap`` is the hybrid gap; with no hybrid run,
    AMSET is left with the semi-local bands unscissored (and the record says so).
    """
    import yaml

    gaps = {}
    for run in ("wavefunction", "hybrid_gap"):
        gap = read_band_gap(opt_path, run)
        if gap is not None:
            gaps[run] = gap
    if not gaps:
        print(
            "ERROR: neither the dense band-structure run nor the hybrid run has "
            f"finished in {elec_folder(opt_path)}."
        )
        return None

    labels = {"wavefunction": "semi-local (dense mesh)", "hybrid_gap": "HSE06"}
    print("Band gaps:")
    for run, g in gaps.items():
        kind = "metal" if g["metal"] else (
            "indirect" if g["indirect"] else "direct" if g["indirect"] is False else ""
        )
        print(f"  {labels[run]:<24} {g['gap']:.3f} eV  {kind:<9} ({g['mesh']}; {g['source']})")

    hybrid = gaps.get("hybrid_gap")
    record = {run: dict(g) for run, g in gaps.items()}
    if hybrid is None:
        record["bandgap_for_amset"] = None
        print(
            "No hybrid gap yet: AMSET would use the semi-local bands without a "
            "scissor, which underestimates the gap."
        )
    elif hybrid["metal"]:
        record["bandgap_for_amset"] = None
        print("The hybrid run is metallic, so there is no gap to scissor to.")
    else:
        record["bandgap_for_amset"] = hybrid["gap"]
        semi = gaps.get("wavefunction")
        if semi is not None and not semi["metal"]:
            print(
                f"AMSET bandgap = {hybrid['gap']:.3f} eV (scissor "
                f"{hybrid['gap'] - semi['gap']:+.3f} eV on the dense bands)."
            )
        if hybrid["source"] == MESH_GAP_NOTE:
            print(
                "WARNING: the hybrid gap was read from its k-mesh, not "
                "interpolated - run this again where AMSET is installed."
            )

    out = analysis_folder(opt_path) / BAND_GAP_NAME
    out.write_text(
        "# Band gaps (eV) from the electrical property calculations.\n"
        "# bandgap_for_amset is the HSE06 gap, AMSET's 'bandgap' setting.\n"
        + yaml.safe_dump(record, sort_keys=False)
    )
    print(f"Written to {out}")
    return gaps


def wavefunction_collect(opt_path):
    """Build wavefunction.h5 from the dense run with ``amset wave``.

    AMSET's default energy cutoff (1.5 eV) decides which bands are kept, as it
    does for ``amset deform read``, so the two files hold the same bands as
    long as neither is given its own cutoff. Returns the path, or None.
    """
    folder = elec_folder(opt_path) / WAVEFUNCTION_DIR
    if not _complete(folder / "OUTCAR"):
        print(f"ERROR: the dense band-structure run in {folder} has not finished.")
        return None
    missing = [n for n in ("WAVECAR", "vasprun.xml") if not (folder / n).is_file()]
    if missing:
        print(
            f"ERROR: {missing} missing in {folder}. WAVECAR needs LWAVE = .TRUE.; "
            "if it was cleaned up, rerun the dense band-structure calculation."
        )
        return None
    result = _amset(folder, ["wave"], "extract the wavefunction coefficients")
    if result is None:
        return None
    (folder / "amset_wave.txt").write_text(result.stdout)
    h5 = folder / WAVEFUNCTION_H5
    if not h5.is_file():
        print(f"ERROR: amset wave did not write {h5}.")
        return None
    print(
        f"Wavefunction coefficients written to {h5}. The WAVECAR beside it can "
        "now be cleaned up (Workflow -> c)."
    )
    return h5


def _read_band_gap_record(opt_path):
    import yaml

    path = analysis_folder(opt_path) / BAND_GAP_NAME
    if not path.is_file():
        return None
    try:
        return yaml.safe_load(path.read_text()) or {}
    except Exception:
        return None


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


def _amset(folder, args, action, extra_env=None, quiet_missing=False):
    """Run an AMSET command in ``folder``; the CompletedProcess or None.

    The command comes from workflow_config.yaml (``software: amset``), so AMSET
    can sit in an environment of its own - see :mod:`gogophono.tools.amset_cli`.
    ``quiet_missing`` is for callers with a fallback: a missing amset is then
    a one-line note rather than an error.
    """
    shown = " ".join(amset_cli.command())
    try:
        return amset_cli.run(args, cwd=folder, extra_env=extra_env)
    except (FileNotFoundError, PermissionError) as exc:
        problem = "is not executable" if isinstance(exc, PermissionError) else "was not found"
        if quiet_missing:
            print(f"NOTE: the AMSET command '{shown}' {problem}, so could not {action}.")
            return None
        print(
            f"ERROR: could not {action}: the AMSET command '{shown}' {problem}. "
            + amset_cli.HOW_TO_CONFIGURE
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
    (folder / "amset_deform_read.txt").write_text(result.stdout)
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
    # BORN run's mesh; say so when that mesh is not the converged one, and
    # record the check for the progress report and the rebuild option
    born_point = points[0] if points[0]["label"] == "BORN run" else None
    if born_point is not None:
        change = 0.0
        if chosen is not born_point:
            change = _tensor_change(
                born_point["tensors"]["epsilon_inf"], chosen["tensors"]["epsilon_inf"]
            )
        _write_born_check(opt_path, chosen, change, tol)
        if change > tol and pp.read_born_source(opt_path) == Path(chosen["folder"]).resolve():
            say(
                f"The BORN file is already built from the converged mesh "
                f"({chosen['label']})."
            )
        elif change > tol:
            print(
                f"WARNING: epsilon_inf on the BORN run's mesh differs by "
                f"{100 * change:.1f}% from the converged mesh. The BORN file (NAC "
                "and POP frequency) is built from the coarser mesh - rebuild it "
                f"from {chosen['label']}: Workflow 4 > 3."
            )
        elif chosen is not born_point:
            say(
                f"epsilon_inf on the BORN run's mesh is within {100 * change:.2f}% "
                "of the converged one, so the BORN file needs no rebuild."
            )

    tables = _write_dielectric_frames(out_dir / "dielectric_tensors.csv", chosen)
    print(f"Written to {conv_csv}" + (f" and {tables}" if tables else ""))
    return chosen, converged


BORN_CHECK_NAME = "born_check.json"


def _write_born_check(opt_path, chosen, change, tol):
    """Record how far the BORN run's epsilon_inf is from the converged mesh's."""
    import json

    struct = Path(opt_path).parent
    try:
        folder = Path(chosen["folder"]).resolve().relative_to(struct.resolve())
    except ValueError:
        folder = Path(chosen["folder"])
    record = {
        "epsilon_inf_change": change, "tolerance": tol,
        "converged_run": chosen["label"], "converged_folder": folder.as_posix(),
    }
    try:
        (analysis_folder(opt_path) / BORN_CHECK_NAME).write_text(
            json.dumps(record, indent=2)
        )
    except OSError:
        pass


def born_rebuild_state(opt_path):
    """The converged dielectric run the BORN file should be rebuilt from, or None.

    From the record the dielectric collect leaves (:func:`dielectric_collect`):
    ``{"change", "label", "folder"}`` when the BORN run's epsilon_inf is off
    the converged mesh's by more than the tolerance, that run has finished, and
    the BORN file was not already built from it.
    """
    import json

    struct = Path(opt_path).parent
    try:
        record = json.loads((analysis_folder(opt_path) / BORN_CHECK_NAME).read_text())
        change, tol = float(record["epsilon_inf_change"]), float(record["tolerance"])
        folder = (struct / record["converged_folder"]).resolve()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if change <= tol or not _complete(folder / "OUTCAR"):
        return None
    if not pp.born_ok(pp._phon_folder(opt_path) / "BORN"):
        return None
    if pp.read_born_source(opt_path) == folder:
        return None
    return {"change": change, "label": record.get("converged_run", folder.name),
            "folder": folder}


def rebuild_born(opt_path):
    """Build the BORN file again from the converged dielectric run.

    Returns the converged run's label when BORN was rebuilt, None when no
    rebuild was due (see :func:`born_rebuild_state`) or it failed.
    """
    state = born_rebuild_state(opt_path)
    if state is None:
        return None
    print(
        f"Rebuilding BORN from {state['label']} (epsilon_inf "
        f"{100 * state['change']:.1f}% off on the BORN run's mesh)."
    )
    if pp.phonopy_born_generate(opt_path, source=state["folder"]) is None:
        return None
    return state["label"]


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


def setting_text(key, value):
    """One AMSET setting as YAML text, in the reference settings.yaml's format."""
    if isinstance(value, (list, tuple)):
        return _yaml_matrix(key, value)
    if isinstance(value, float):
        digits = 3 if key == "bandgap" else 4
        return f"{key}: {value:.{digits}f}\n"
    return f"{key}: {value}\n"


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

    record = _read_band_gap_record(opt_path)
    if record and record.get("bandgap_for_amset") is not None:
        settings["bandgap"] = float(record["bandgap_for_amset"])
        hybrid = record.get("hybrid_gap") or {}
        if hybrid.get("source") == MESH_GAP_NOTE:
            notes.append(f"bandgap {MESH_GAP_NOTE}")
    elif record and record.get("hybrid_gap"):
        missing["bandgap"] = "the hybrid run is metallic - no gap to scissor to"
    else:
        missing["bandgap"] = (
            "no hybrid (HSE06) gap yet - without it AMSET uses the semi-local "
            "bands unscissored (run the hybrid gap, then 'read band gaps')"
        )

    wave = folder / WAVEFUNCTION_DIR
    if (wave / WAVEFUNCTION_H5).is_file():
        settings["wavefunction_coefficients"] = str((wave / WAVEFUNCTION_H5).resolve())
        notes.append(
            f"band structure for AMSET: {(wave / 'vasprun.xml').resolve()}"
        )
    else:
        missing["wavefunction_coefficients"] = (
            "wavefunction.h5 not built yet (dense band-structure run, then "
            "'build wavefunction.h5')"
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
            parts.append(setting_text(key, settings[key]))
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
