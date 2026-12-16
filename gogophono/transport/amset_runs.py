"""AMSET transport runs: interpolation convergence, then production.

The last stage of the zT workflow. It needs both earlier branches: the band
structure, wavefunction.h5, band gap and material tensors from the electrical
property stage (3_electrical_calcs), and the POP frequency from the phonon
branch. It follows the SrTiO3 reference run (4_Amset_calc_stage):

1. **Interpolation convergence.** The same settings at interpolation factors
   10, 20 and 30, over 200-1000 K (100 K steps) and 1e16-1e22 cm^-3 (one per
   decade), n- and p-type. The factor used is the smallest whose results agree
   with the next larger factor's: conductivity and electronic thermal
   conductivity within 5% at every point, Seebeck within 5% or 10 uV/K
   (whichever is larger: near zero, S is small and its relative change is not
   meaningful). In the reference run, 10 and 20 differ by up to 15% in the
   conductivity, while 20 and 30 differ by at most 4.2% (conductivity), 3.3%
   (kappa_e) and 4.7 uV/K (Seebeck). So 20 is chosen, as it was by hand.
2. **Production.** The chosen factor over 200-1000 K in 20 K steps and
   1e16-1e22 cm^-3 in quarter decades (the reference grid), n- and p-type.

Each AMSET run covers one carrier type and one carrier concentration, at every
temperature. The reference ran every (temperature, concentration) point on its
own (1025 runs for production), each repeating the ~25 s band interpolation
and DOS set-up. One run per concentration shares that set-up across the
temperatures, while memory stays bounded: AMSET holds its scattering rates per
temperature and concentration. The runs are independent, so they go out as a
job array, one run per task, each on one node.

Units in the CSVs: conductivity S/m, Seebeck uV/K, kappa_e W/(m K), mobility
cm^2/(V s), power factor W/(m K^2) (sigma * S^2), concentration cm^-3,
temperature K, Fermi level eV. AMSET's sign convention for doping is kept in
the run settings (negative = electrons, n-type); the CSVs give the carrier
type and the concentration as a positive number.

Layout::

    <structure>/4_amset_calcs/
        convergence/
            amset_jobs_<k>.json        the runs of submission k (read by the job)
            run_amset.py               the job driver
            amset_convergence_<k>.sub
            i10/n_16.00/               settings.yaml, amset.log,
                                       transport_<mesh>.json, mesh_<mesh>.h5
            i10/p_16.00/ ... i30/p_22.00/
        production/
            amset_jobs_<k>.json, run_amset.py, amset_production_<k>.sub
            n_16.00/ n_16.25/ ... p_22.00/
    <structure>/analysis/transport/
        amset_convergence.csv          every factor's results
        amset_interpolation.yaml       the chosen factor and the comparison
        amset_convergence.png          power factor against concentration
        amset_transport.csv            production results

The zT itself also needs the lattice thermal conductivity from the phono3py
branch (analysis/lattice_thermal); :mod:`gogophono.transport.zt` combines the
two, and :mod:`gogophono.transport.zt_plot` draws them.
"""

import csv
import json
import math
import re
import shutil
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml
from importlib_resources import files

import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.file_validation import validate_opt_dir
from gogophono.io_menu.output import say
from gogophono.phonopy_calcs import phonopy_process as pp
from gogophono.tensors import electrical
from gogophono.tools import amset_cli, submission

AMSET_DIR_NAME = pp.AMSET_DIR_NAME
ANALYSIS_SUBDIR = pp.ANALYSIS_SUBDIRS[AMSET_DIR_NAME]

STAGES = ("convergence", "production")
STAGE_NAMES = {
    "convergence": "interpolation convergence",
    "production": "production",
}
DRIVER = "run_amset.py"
JOB_STEM = "amset_jobs"
SUB_GLOB = "amset_*.sub"
SETTINGS_FILE = "settings.yaml"

CARRIERS = ("n", "p")
CARRIER_NAMES = {"n": "n-type (electrons)", "p": "p-type (holes)"}


class Grid(NamedTuple):
    """The temperatures and carrier concentrations of a set of runs.

    ``temperatures`` and ``log_doping`` are (start, stop, step), both ends
    included; concentrations are given as log10 of cm^-3.
    """

    temperatures: tuple
    log_doping: tuple
    carriers: tuple = CARRIERS


CONV_FACTORS = (10, 20, 30)
CONV_GRID = Grid((200, 1000, 100), (16, 22, 1))
PROD_GRID = Grid((200, 1000, 20), (16, 22, 0.25))

# convergence test between interpolation factors (see the module docstring)
CONV_TOL = 0.05
SEEBECK_FLOOR = 10.0  # uV/K

# each task takes a whole node; this many run at once per structure
ARRAY_MAX_CONCURRENT = 10

# AMSET's scattering_type "auto" leaves out any mechanism whose inputs are
# missing - silently, and the mobility comes out wrong - so every input is
# required. Only the band gap is optional: without it the bands are used
# unscissored, which is reported.
REQUIRED = (
    "wavefunction_coefficients",
    "deformation_potential",
    "elastic_constant",
    "static_dielectric",
    "high_frequency_dielectric",
    "pop_frequency",
)

CONVERGENCE_CSV = "amset_convergence.csv"
INTERPOLATION_RECORD = "amset_interpolation.yaml"
CONVERGENCE_PLOT = "amset_convergence.png"
TRANSPORT_CSV = "amset_transport.csv"

# (AMSET's key, column stem, unit) of the tensors in transport_<mesh>.json
_TENSORS = (
    ("conductivity", "conductivity", "S_m"),
    ("seebeck", "seebeck", "uV_K"),
    ("electronic_thermal_conductivity", "kappa_e", "W_mK"),
)
SIGMA = "conductivity_iso_S_m"
SEEBECK = "seebeck_iso_uV_K"
KAPPA_E = "kappa_e_iso_W_mK"
PF = "power_factor_iso_W_mK2"


# ---------------------------------------------------------------------------
# grids, names and paths


def grid_values(start, stop, step):
    """``start`` to ``stop`` in steps of ``step``, both ends included."""
    start, stop, step = float(start), float(stop), float(step)
    if step <= 0 or stop < start:
        raise ValueError(f"invalid range {start:g} to {stop:g} in steps of {step:g}")
    count = int(round((stop - start) / step)) + 1
    values = [round(start + i * step, 6) for i in range(count)]
    return [int(v) if float(v).is_integer() else v for v in values]


def run_name(carrier, log_n):
    """A run folder's name, e.g. ``n_16.25`` (log10 of the concentration)."""
    return f"{carrier}_{float(log_n):.2f}"


def doping_value(carrier, log_n):
    """AMSET's doping for a run: negative for electrons (n-type)."""
    value = 10.0 ** float(log_n)
    return -value if carrier == "n" else value


def grid_runs(grid):
    """``[(carrier, log_n), ...]`` for every run of ``grid``."""
    concentrations = grid_values(*grid.log_doping)
    return [(c, n) for c in grid.carriers for n in concentrations]


def describe_grid(grid):
    t0, t1, dt = grid.temperatures
    n0, n1, dn = grid.log_doping
    return (
        f"{t0:g}-{t1:g} K in {dt:g} K steps, 1e{n0:g}-1e{n1:g} cm^-3 "
        f"({len(grid_values(*grid.log_doping))} concentrations), "
        + " and ".join(CARRIER_NAMES[c] for c in grid.carriers)
    )


def amset_folder(opt_path):
    return Path(opt_path).parent / AMSET_DIR_NAME


def stage_folder(opt_path, stage):
    return amset_folder(opt_path) / stage


def analysis_folder(opt_path):
    return pp._analysis_folder(opt_path, ANALYSIS_SUBDIR)


def vasprun_path(opt_path):
    """The band structure AMSET interpolates: the dense band-structure run's."""
    return (
        electrical.elec_folder(opt_path) / electrical.WAVEFUNCTION_DIR / "vasprun.xml"
    )


def _run_dirs(folder):
    """Every run folder (one with a settings.yaml) below ``folder``."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p.parent for p in folder.glob(f"**/{SETTINGS_FILE}"))


def transport_file(run_dir):
    """The run's transport_<mesh>.json, or None if it has not finished."""
    found = sorted(Path(run_dir).glob("transport_*.json"))
    return found[-1] if found else None


def run_counts(folder):
    """``(finished, total)`` runs below ``folder``."""
    runs = _run_dirs(folder)
    return sum(transport_file(r) is not None for r in runs), len(runs)


def stage_state(struct_dir, stage):
    """How far a structure's AMSET ``stage`` got (see
    :func:`gogophono.tools.submission.job_state`)."""
    folder = Path(struct_dir) / AMSET_DIR_NAME / stage
    runs = _run_dirs(folder)
    finished = [transport_file(r) is not None for r in runs]
    return submission.job_state(
        folder, SUB_GLOB,
        done=bool(runs) and all(finished),
        has_output=any(finished)
        or any((r / "amset.log").is_file() for r in runs),
    )


def stage_states(struct_dir):
    return {stage: stage_state(struct_dir, stage) for stage in STAGES}


def _runs_finished_after(folder, when):
    """How many runs below ``folder`` finished (wrote their transport file)
    after the time ``when``."""
    return sum(
        path is not None and path.stat().st_mtime > when
        for path in (transport_file(r) for r in _run_dirs(folder))
    )


def results_state(opt_path):
    """How amset_transport.csv stands against the production runs:

        None       not collected
        "current"  every run finished before it was written
        "stale"    a run finished after it was written - collect again
        "partial"  written from the runs then finished, on purpose; the rest
                   have not finished since
    """
    results = analysis_folder(opt_path) / TRANSPORT_CSV
    if not results.is_file():
        return None
    folder = stage_folder(opt_path, "production")
    if _runs_finished_after(folder, results.stat().st_mtime):
        return "stale"
    if stage_state(Path(opt_path).parent, "production") == "complete":
        return "current"
    return "partial"


# ---------------------------------------------------------------------------
# inputs


def material_inputs(opt_path):
    """``(settings, problems, notes)`` for the AMSET runs.

    ``settings`` are the material settings available now (see
    :func:`gogophono.tensors.electrical.amset_settings`); ``problems`` maps each
    missing input that blocks the runs to the reason and where it comes from.
    """
    settings, missing, notes = electrical.amset_settings(opt_path)
    problems = {
        key: missing.get(key, "not available")
        for key in REQUIRED
        if key not in settings
    }
    vasprun = vasprun_path(opt_path)
    if not vasprun.is_file():
        problems["band structure"] = (
            f"{vasprun} not found (the dense band-structure run, electrical "
            "properties)"
        )
    if "bandgap" not in settings:
        notes.append(
            "no band gap to scissor to - AMSET will use the semi-local bands "
            "as they are, which usually underestimates the gap ("
            + missing.get("bandgap", "run the hybrid gap") + ")"
        )
    return settings, problems, notes


def report_problems(name, problems):
    print(f"ERROR: {name} is not ready for AMSET - missing:")
    for key, reason in problems.items():
        print(f"  {key}: {reason}")


# ---------------------------------------------------------------------------
# readiness: what is still missing, and which menu option makes it
#
# The two routes reach the same calculations through different menus: the
# single-structure menus (Electrical properties, Phonopy) and the batch
# workflow menu. Each AMSET input names the calculation it comes from, the
# option that runs it and - where a run's output still has to be read into a
# file - the option that collects it.

ROUTES = ("single", "workflow")


class _Source(NamedTuple):
    label: str
    calc: object  # the electrical.PROPERTIES entry it comes from, or None
    run: tuple  # (single, workflow)
    collect: object = None  # (single, workflow), or None: read directly


_SOURCES = {
    "wavefunction_coefficients": _Source(
        "wavefunction.h5", "wavefunction",
        ("Electrical 3", "Workflow 6 > 1"), ("Electrical 6", "Workflow 6 > 2"),
    ),
    "band structure": _Source(
        "band structure (vasprun.xml)", "wavefunction",
        ("Electrical 3", "Workflow 6 > 1"),
    ),
    "deformation_potential": _Source(
        "deformation.h5", "deformation",
        ("Electrical 9", "Workflow 6 > 1"), ("Electrical 10", "Workflow 6 > 2"),
    ),
    "elastic_constant": _Source(
        "elastic tensor", "elastic", ("Electrical 7", "Workflow 6 > 1"),
    ),
    "dielectric": _Source(
        "dielectric tensors", None,
        ("Phonopy 5 > 2 (the BORN run)", "Workflow 4 > 1 (the BORN run)"),
    ),
    "pop_frequency": _Source(
        "POP frequency", None,
        ("Electrical p, needs FORCE_SETS + BORN",
         "Workflow 7 > 6, made automatically once phonons (3) + BORN (4) "
         "are done"),
    ),
    "bandgap": _Source(
        "HSE06 band gap", "hybrid_gap",
        ("Electrical 4", "Workflow 6 > 1"), ("Electrical 5", "Workflow 6 > 2"),
    ),
}

# the AMSET options themselves, on each route
_AMSET_STEPS = {
    "convergence": ("Electrical 14", "Workflow 7 > 1"),
    "compare": ("Electrical 15", "Workflow 7 > 2"),
    "production": ("Electrical 16", "Workflow 7 > 3"),
    "collect": ("Electrical 17", "Workflow 7 > 4"),
    "status": ("Electrical 18", "Workflow 7 > 5"),
}
# a one-line summary names each missing input with its option up to this many;
# past it, only the names, and the status option that lists the rest
_LINE_DETAIL_MAX = 3


class Missing(NamedTuple):
    """One AMSET input that is not available yet."""
    label: str  # e.g. "POP frequency"
    step: str  # what to do next, on the route it was asked for
    reason: str  # the full reason, from the settings check


class Readiness(NamedTuple):
    ready: bool  # every required input is present
    missing: list  # [Missing] blocking the runs
    optional: list  # [Missing] that do not block them (the band gap)
    settings: dict
    notes: list
    states: dict  # electrical.property_states


def _route_index(route):
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}, not {route!r}")
    return ROUTES.index(route)


def _next_step(name, states, route, reason):
    """What to do about a missing input: run it, wait for it, or collect it."""
    i = _route_index(route)
    source = _SOURCES[name]
    run = source.run[i]
    if name == "bandgap" and "metallic" in reason:
        return "the hybrid run found no gap - the bands are used as they are"
    state = states.get(source.calc) if source.calc else None
    if state == "complete":
        if source.collect:
            return f"run finished - collect it: {source.collect[i]}"
        return "run finished but its output could not be read - check it (status)"
    if state in ("submitted", "unknown"):
        return f"queued or running ({run})"
    if state == "prepared":
        return f"prepared but never submitted - submit it: {run}"
    return run


_SIGNATURE_NAMES = {"OUTCAR", "vasprun.xml"}
_SIGNATURE_SUFFIXES = {".h5", ".sub", submission.RECORD_SUFFIX}
_READINESS_CACHE = {}


def _input_signature(opt_path):
    """Size and time of every file the readiness check reads.

    Reading the inputs means parsing whole OUTCARs (the elastic and dielectric
    tensors, and the end-of-run check of each one), too slow to repeat each
    time a menu is drawn; this tells when the answer can have changed.
    """
    opt_path = Path(opt_path)
    elec = electrical.elec_folder(opt_path)
    paths = [
        electrical.born_calc_folder(opt_path) / "OUTCAR",
        electrical.analysis_folder(opt_path) / electrical.BAND_GAP_NAME,
        pp._analysis_folder(opt_path, "phonons") / "pop_frequency.yaml",
    ]
    if elec.is_dir():
        paths += [
            p for p in elec.rglob("*")
            if p.name in _SIGNATURE_NAMES or p.suffix in _SIGNATURE_SUFFIXES
        ]
    signature = []
    for path in sorted(paths):
        try:
            stat = path.stat()
            signature.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            signature.append((str(path), None, None))
    return tuple(signature)


def readiness(opt_path, route="workflow"):
    """Whether one structure has every AMSET input, and what to do if not.

    The same check the submission makes (:func:`material_inputs`), with each
    missing input given as the option that makes it on ``route`` ("single"
    for the single-structure menus, "workflow" for the batch menu). Cached
    until one of the files it reads changes.
    """
    _route_index(route)
    key = (str(Path(opt_path).resolve()), route)
    signature = _input_signature(opt_path)
    cached = _READINESS_CACHE.get(key)
    if cached and cached[0] == signature:
        return cached[1]

    settings, problems, notes = material_inputs(opt_path)
    states = electrical.property_states(Path(opt_path).parent)
    missing = []
    for key_name, reason in problems.items():
        name = (
            "dielectric"
            if key_name in ("static_dielectric", "high_frequency_dielectric")
            else key_name
        )
        if any(m.label == _SOURCES[name].label for m in missing):
            continue
        if (
            name == "band structure"
            and "wavefunction_coefficients" in problems
            and states.get("wavefunction") != "complete"
        ):
            continue  # the same run makes both: wavefunction.h5 says it

        missing.append(Missing(
            _SOURCES[name].label, _next_step(name, states, route, reason), reason
        ))
    optional = []
    if "bandgap" not in settings:
        reason = next(
            (n for n in notes if n.startswith("no band gap")), "no band gap yet"
        )
        optional.append(Missing(
            _SOURCES["bandgap"].label,
            _next_step("bandgap", states, route, reason), reason,
        ))
    result = Readiness(not missing, missing, optional, settings, notes, states)
    _READINESS_CACHE[key] = (signature, result)
    return result


def describe_missing(items):
    """``label (step)`` for each item, comma separated."""
    return ", ".join(f"{m.label} ({m.step})" for m in items)


def stage_progress(opt_path, route="workflow"):
    """``(text, next_step)`` for where the AMSET runs themselves stand.

    ``next_step`` is the option to choose next on ``route``, or None when
    there is nothing to do but wait (or nothing left to do).
    """
    i = _route_index(route)
    struct_dir = Path(opt_path).parent
    record = read_interpolation_record(opt_path)
    results = analysis_folder(opt_path) / TRANSPORT_CSV

    def counted(stage):
        finished, total = run_counts(stage_folder(opt_path, stage))
        return f"{finished} of {total} runs finished" if total else "no runs"

    conv = stage_state(struct_dir, "convergence")
    prod = stage_state(struct_dir, "production")
    collected = results_state(opt_path)
    if collected == "current":
        return f"transport results written ({results.name})", None
    if collected == "stale":
        n_after = _runs_finished_after(
            stage_folder(opt_path, "production"), results.stat().st_mtime
        )
        return (
            f"{n_after} production run(s) finished after the results were "
            f"collected ({counted('production')})",
            f"collect them again: {_AMSET_STEPS['collect'][i]}",
        )
    if collected == "partial":
        # collected from part of the grid on purpose: done, labelled, until
        # more runs finish
        return (
            f"transport results written from part of the grid "
            f"({counted('production')}; the rest unfinished)",
            None,
        )
    if prod == "complete":
        return (
            f"production finished ({counted('production')})",
            f"collect the results: {_AMSET_STEPS['collect'][i]}",
        )
    if prod in ("submitted", "unknown"):
        return f"production queued or running ({counted('production')})", None
    if prod == "prepared":
        return (
            "production prepared but never submitted",
            f"submit it: {_AMSET_STEPS['production'][i]}",
        )
    if record is not None:
        state = "converged" if record.get("converged") else "NOT shown converged"
        factor = record["interpolation_factor"]
        finished, total = run_counts(stage_folder(opt_path, "convergence"))
        used = record.get("finished_runs")
        if used is not None and finished > used:
            return (
                f"{finished - used} convergence run(s) finished after factor "
                f"{factor} was chosen from {used} of {total}",
                f"compare the factors again: {_AMSET_STEPS['compare'][i]}",
            )
        if used is not None and used < total:
            # chosen from a partial set on purpose: production may go ahead,
            # but the comparison is asked for again as more runs finish
            return (
                f"interpolation factor {factor} chosen from {used} of {total} "
                f"convergence runs ({state}; the rest unfinished)",
                f"production runs: {_AMSET_STEPS['production'][i]}",
            )
        return (
            f"interpolation factor {factor} chosen ({state})",
            f"production runs: {_AMSET_STEPS['production'][i]}",
        )
    if conv == "complete":
        return (
            f"convergence finished ({counted('convergence')})",
            f"compare the factors: {_AMSET_STEPS['compare'][i]}",
        )
    if conv in ("submitted", "unknown"):
        return f"convergence queued or running ({counted('convergence')})", None
    if conv == "prepared":
        return (
            "convergence prepared but never submitted",
            f"submit it: {_AMSET_STEPS['convergence'][i]}",
        )
    return (
        "not started",
        f"interpolation convergence runs: {_AMSET_STEPS['convergence'][i]}",
    )


def readiness_line(opt_path, route="workflow"):
    """One line for a menu or report: what AMSET still needs, or what's next."""
    try:
        ready = readiness(opt_path, route)
    except Exception as exc:  # a status line must never stop a menu
        return f"could not check the inputs ({exc})"
    if not ready.ready:
        if len(ready.missing) <= _LINE_DETAIL_MAX:
            return "NOT READY - still needs: " + describe_missing(ready.missing)
        status = _AMSET_STEPS["status"][_route_index(route)]
        return (
            f"NOT READY - still needs {len(ready.missing)} inputs: "
            + ", ".join(m.label for m in ready.missing)
            + f" ({status} says which option makes each)"
        )
    text, step = stage_progress(opt_path, route)
    line = f"inputs ready; {text}" + (f" - next: {step}" if step else "")
    if ready.optional:
        line += " [no HSE06 gap: bands unscissored]"
    return line


def best_power_factors(opt_path):
    """``{carrier: row}`` with the highest power factor in amset_transport.csv,
    or {} when there are no collected results."""
    path = analysis_folder(opt_path) / TRANSPORT_CSV
    if not path.is_file():
        return {}
    with open(path, newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            try:
                row[PF] = float(row[PF])
                row["concentration_cm3"] = float(row["concentration_cm3"])
                row["temperature_K"] = float(row["temperature_K"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(row)
    return _best_by_carrier(rows)


def _best_by_carrier(rows):
    best = {}
    for row in rows:
        if row["carrier"] not in best or row[PF] > best[row["carrier"]][PF]:
            best[row["carrier"]] = row
    return best


def settings_text(material, factor, temperatures, doping):
    """A run's settings.yaml: the material settings, then the run's own."""
    parts = [
        "# AMSET settings written by gogophono: the material parameters from\n"
        "# the electrical property stage and the POP frequency from the phonon\n"
        "# branch, then this run's interpolation factor, temperatures and doping\n"
        "# (negative = electrons, n-type).\n"
    ]
    parts += [
        electrical.setting_text(key, material[key])
        for key in electrical.SETTINGS_ORDER
        if key in material
    ]
    temps = ", ".join(f"{t:g}" for t in temperatures)
    parts.append(
        "\n# run\n"
        "scattering_type: auto\n"
        f"interpolation_factor: {factor:g}\n"
        f"temperatures: [{temps}]\n"
        f"doping: [{doping:.6e}]\n"
        "write_mesh: true\n"
    )
    return "".join(parts)


def _read_factor(run_dir):
    """The interpolation factor in a run's settings.yaml, or None."""
    try:
        text = (Path(run_dir) / SETTINGS_FILE).read_text()
    except OSError:
        return None
    match = re.search(r"^interpolation_factor:\s*([\d.]+)", text, re.MULTILINE)
    return float(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# submission


def _next_job_number(folder):
    numbers = []
    for path in Path(folder).glob(f"{JOB_STEM}_*.json"):
        match = re.fullmatch(rf"{JOB_STEM}_(\d+)\.json", path.name)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def _single_node(resources):
    """AMSET's workers are processes on one machine: one whole node per run."""
    resources = hpc.resolve_single_node_resources(resources)
    if resources.nodes > 1:
        print(
            "NOTE: an AMSET run cannot span nodes (its workers are processes on "
            "one machine), so each run asks for 1 node."
        )
        resources = resources._replace(nodes=1)
    return resources


def _submit_runs(opt_path, stage, runs, temperatures, resources, dry_run):
    """Write the settings of every unfinished run and submit them as an array.

    ``runs`` are ``(relative folder, factor, carrier, log_n)``. A finished run
    (transport json present) is left alone, so re-submitting only redoes the
    runs that failed or never ran. Returns True when submitted (or nothing
    was left to do), False otherwise.
    """
    if not validate_opt_dir(Path(opt_path)):
        print(f"ERROR: no completed optimisation at {opt_path}.")
        return False
    material, problems, notes = material_inputs(opt_path)
    if problems:
        report_problems(Path(opt_path).parent.name, problems)
        return False
    for note in notes:
        if note.startswith("no band gap"):
            print(f"WARNING: {note}")
        else:
            say(f"note: {note}")

    folder = stage_folder(opt_path, stage)
    pending = []
    for rel, factor, carrier, log_n in runs:
        run_dir = folder / rel
        if transport_file(run_dir) is not None:
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / SETTINGS_FILE).write_text(
            settings_text(material, factor, temperatures, doping_value(carrier, log_n))
        )
        pending.append(Path(rel).as_posix())
    if not pending:
        print(f"All {len(runs)} AMSET run(s) in {folder} have already finished.")
        return True

    command = amset_cli.command()
    number = _next_job_number(folder)
    job_file = f"{JOB_STEM}_{number}.json"
    job = {
        "command": command,
        # AMSET from an environment of its own must not see gogophono's
        # Python settings (see gogophono.tools.amset_cli)
        "isolated": amset_cli.isolated() or command[0] != amset_cli.DEFAULT_COMMAND,
        "vasprun": str(vasprun_path(opt_path).resolve()),
        "runs": pending,
    }
    (folder / job_file).write_text(json.dumps(job, indent=2))
    shutil.copy(Path(files("gogophono") / "templates" / "python_jobs" / DRIVER), folder)

    resources = _single_node(resources)
    print(
        f"Submitting {len(pending)} AMSET {STAGE_NAMES[stage]} run(s) as a job "
        f"array (max {ARRAY_MAX_CONCURRENT} at once) in {folder}."
    )
    paths = pp._submit_array_jobs(
        folder, f"{DRIVER} {job_file}", f"amset_{stage[:4]}",
        f"amset_{stage}_{number}", resources, len(pending),
        ARRAY_MAX_CONCURRENT, dry_run,
    )
    return paths is not None


def convergence_submit(
    opt_path, resources=hpc.JobResources(0, "1-0", 0, True), dry_run=False,
    factors=CONV_FACTORS, grid=CONV_GRID,
):
    """Submit the interpolation-factor convergence runs (i<factor>/<run>)."""
    factors = sorted({int(f) for f in factors})
    if len(factors) < 2:
        print("ERROR: the convergence check needs at least two interpolation factors.")
        return False
    runs = [
        (f"i{factor}/{run_name(carrier, log_n)}", factor, carrier, log_n)
        for factor in factors
        for carrier, log_n in grid_runs(grid)
    ]
    say(f"Interpolation factors {factors}; {describe_grid(grid)}")
    return _submit_runs(
        opt_path, "convergence", runs, grid_values(*grid.temperatures),
        resources, dry_run,
    )


def production_submit(
    opt_path, resources=hpc.JobResources(0, "1-0", 0, True), dry_run=False,
    factor=None, grid=PROD_GRID,
):
    """Submit the production runs at the chosen interpolation factor.

    ``factor`` defaults to the one the convergence check chose; without it (and
    without a factor given) nothing is submitted.
    """
    record = read_interpolation_record(opt_path)
    if factor is None:
        if record is None:
            print(
                "ERROR: no interpolation factor chosen yet. Run the convergence "
                "check and compare its factors first, or give a factor."
            )
            return False
        factor = record["interpolation_factor"]
        if not record.get("converged"):
            print(
                f"WARNING: interpolation factor {factor} was not shown to be "
                "converged (see the convergence comparison)."
            )
    runs = [
        (run_name(carrier, log_n), factor, carrier, log_n)
        for carrier, log_n in grid_runs(grid)
    ]
    say(f"Interpolation factor {factor}; {describe_grid(grid)}")
    return _submit_runs(
        opt_path, "production", runs, grid_values(*grid.temperatures),
        resources, dry_run,
    )


# ---------------------------------------------------------------------------
# results


def read_transport(path, factor=None):
    """One row per (concentration, temperature) of an AMSET transport json."""
    data = json.loads(Path(path).read_text())
    rows = []
    for i, doping in enumerate(data["doping"]):
        for j, temperature in enumerate(data["temperatures"]):
            row = {}
            if factor is not None:
                row["interpolation_factor"] = factor
            row.update({
                "carrier": "n" if doping < 0 else "p",
                "concentration_cm3": abs(float(doping)),
                "temperature_K": float(temperature),
                "fermi_level_eV": float(data["fermi_levels"][i][j]),
            })
            for key, stem, unit in _TENSORS:
                diagonal = np.diag(np.asarray(data[key][i][j], dtype=float))
                for axis, value in zip("xyz", diagonal):
                    row[f"{stem}_{axis}{axis}_{unit}"] = float(value)
                row[f"{stem}_iso_{unit}"] = float(diagonal.mean())
            for axis in ("xx", "yy", "zz", "iso"):
                row[f"power_factor_{axis}_W_mK2"] = (
                    row[f"conductivity_{axis}_S_m"]
                    * row[f"seebeck_{axis}_uV_K"] ** 2 * 1e-12
                )
            for mechanism, values in (data.get("mobility") or {}).items():
                tensor = np.asarray(values[i][j], dtype=float)
                row[f"mobility_{mechanism}_iso_cm2_Vs"] = float(np.trace(tensor) / 3)
            rows.append(row)
    return rows


def _key(row):
    return (row["carrier"], round(math.log10(row["concentration_cm3"]), 3),
            row["temperature_K"])


def _sorted_rows(rows):
    return sorted(rows, key=lambda r: (
        r.get("interpolation_factor", 0), r["carrier"],
        r["concentration_cm3"], r["temperature_K"],
    ))


def _write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def convergence_results(opt_path):
    """``{factor: {(carrier, log10 n, T): row}}`` from the finished runs."""
    results = {}
    for factor_dir in sorted(stage_folder(opt_path, "convergence").glob("i*")):
        if not (factor_dir.is_dir() and factor_dir.name[1:].isdigit()):
            continue
        factor = int(factor_dir.name[1:])
        for run in _run_dirs(factor_dir):
            path = transport_file(run)
            if path is None:
                continue
            for row in read_transport(path, factor):
                results.setdefault(factor, {})[_key(row)] = row
    return results


def compare_factors(coarse, fine, tol=CONV_TOL, seebeck_floor=SEEBECK_FLOOR):
    """How far ``coarse`` results are from ``fine`` ones, at their common points.

    Returns a dict: ``points``; the largest relative change of the conductivity
    and kappa_e; the largest Seebeck change (uV/K); and ``converged`` - the
    conductivity and kappa_e within ``tol`` and the Seebeck within ``tol`` or
    ``seebeck_floor`` uV/K (the larger) at every point.
    """
    common = sorted(set(coarse) & set(fine))
    out = {"points": len(common), "sigma": 0.0, "kappa_e": 0.0, "seebeck": 0.0,
           "seebeck_ok": True}
    for key in common:
        a, b = coarse[key], fine[key]
        for name, column in (("sigma", SIGMA), ("kappa_e", KAPPA_E)):
            reference = max(abs(b[column]), 1e-30)
            out[name] = max(out[name], abs(a[column] - b[column]) / reference)
        change = abs(a[SEEBECK] - b[SEEBECK])
        out["seebeck"] = max(out["seebeck"], change)
        if change > max(tol * abs(b[SEEBECK]), seebeck_floor):
            out["seebeck_ok"] = False
    out["converged"] = bool(common) and (
        out["sigma"] <= tol and out["kappa_e"] <= tol and out["seebeck_ok"]
    )
    return out


def choose_factor(results, tol=CONV_TOL, seebeck_floor=SEEBECK_FLOOR):
    """``(factor, converged, comparisons)``: the smallest factor whose results
    agree with the next larger factor's (see :func:`compare_factors`).

    With no pair in agreement the largest factor is returned, unconverged.
    ``comparisons`` is ``[(coarse, fine, comparison), ...]``.
    """
    factors = sorted(results)
    comparisons = [
        (a, b, compare_factors(results[a], results[b], tol, seebeck_floor))
        for a, b in zip(factors, factors[1:])
    ]
    for a, _, comparison in comparisons:
        if comparison["converged"]:
            return a, True, comparisons
    return (factors[-1] if factors else None), False, comparisons


def convergence_collect(opt_path, tol=CONV_TOL, seebeck_floor=SEEBECK_FLOOR):
    """Compare the interpolation factors and record the one to use.

    Writes amset_convergence.csv, amset_interpolation.yaml and a power-factor
    plot to analysis/transport. Returns ``(factor, converged)`` or None.
    """
    folder = stage_folder(opt_path, "convergence")
    finished, total = run_counts(folder)
    results = convergence_results(opt_path)
    if not results:
        print(
            f"ERROR: no finished AMSET convergence runs in {folder}"
            + (f" (0 of {total})" if total else "")
            + ". Submit them first, or wait for them to finish."
        )
        return None
    if finished < total:
        print(
            f"WARNING: only {finished} of {total} convergence runs have finished; "
            "comparing the points they share. Compare again once the rest "
            "finish - the chosen factor may change."
        )

    factor, converged, comparisons = choose_factor(results, tol, seebeck_floor)
    print(
        f"Interpolation factor comparison (sigma and kappa_e within {100 * tol:g}%, "
        f"Seebeck within {100 * tol:g}% or {seebeck_floor:g} uV/K):"
    )
    for a, b, c in comparisons:
        verdict = "agree" if c["converged"] else "differ"
        print(
            f"  {a:>3} vs {b:<3} {c['points']:>4} points   sigma {100 * c['sigma']:5.1f}%"
            f"   kappa_e {100 * c['kappa_e']:5.1f}%   Seebeck {c['seebeck']:6.2f} uV/K"
            f"   -> {verdict}"
        )
    if converged:
        print(f"Chosen interpolation factor: {factor} (converged).")
    elif len(results) == 1:
        print(f"Only factor {factor} has finished runs - convergence unchecked.")
    else:
        print(
            f"WARNING: no pair of factors agrees; the largest, {factor}, will be "
            "used. Consider adding a larger factor to the convergence check."
        )

    out_dir = analysis_folder(opt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _sorted_rows([row for f in results.values() for row in f.values()])
    csv_path = _write_csv(out_dir / CONVERGENCE_CSV, rows)
    record = {
        "interpolation_factor": factor,
        "converged": converged,
        "tolerance": tol,
        "seebeck_floor_uV_K": seebeck_floor,
        "factors": sorted(results),
        "runs_finished": f"{finished} of {total}",
        # as numbers, for the progress report: runs that finish after this
        # comparison mean it should be made again
        "finished_runs": finished,
        "total_runs": total,
        "comparisons": [
            {
                "factors": [a, b],
                "points": c["points"],
                "max_conductivity_change": round(c["sigma"], 5),
                "max_kappa_e_change": round(c["kappa_e"], 5),
                "max_seebeck_change_uV_K": round(c["seebeck"], 3),
                "agree": c["converged"],
            }
            for a, b, c in comparisons
        ],
    }
    record_path = out_dir / INTERPOLATION_RECORD
    record_path.write_text(
        "# The AMSET interpolation factor used for the production runs\n"
        + yaml.safe_dump(record, sort_keys=False)
    )
    plot = _plot_convergence(results, out_dir / CONVERGENCE_PLOT)
    print(f"Written to {csv_path}, {record_path}" + (f" and {plot}" if plot else ""))
    return factor, converged


def _plot_convergence(results, path):
    """Power factor against concentration for each factor, at the lowest and
    highest temperature; one panel per carrier type. The path, or None."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    rows = [row for f in results.values() for row in f.values()]
    carriers = [c for c in CARRIERS if any(r["carrier"] == c for r in rows)]
    temperatures = sorted({r["temperature_K"] for r in rows})
    if not carriers or not temperatures:
        return None
    shown = sorted({temperatures[0], temperatures[-1]})
    fig, axes = plt.subplots(1, len(carriers), figsize=(5.5 * len(carriers), 4.2),
                             squeeze=False)
    for ax, carrier in zip(axes[0], carriers):
        # one colour per factor; dashed at the lowest temperature, solid at the highest
        for index, factor in enumerate(sorted(results)):
            for temperature, style in zip(shown, ("--", "-")):
                points = sorted(
                    (r["concentration_cm3"], r[PF]) for r in results[factor].values()
                    if r["carrier"] == carrier and r["temperature_K"] == temperature
                )
                if points:
                    x, y = zip(*points)
                    ax.plot(x, y, style, marker="o", markersize=3, color=f"C{index}",
                            label=f"factor {factor}, {temperature:g} K")
        ax.set_xscale("log")
        ax.set_xlabel("carrier concentration (cm$^{-3}$)")
        ax.set_ylabel("power factor (W m$^{-1}$ K$^{-2}$)")
        ax.set_title(CARRIER_NAMES[carrier])
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def read_interpolation_record(opt_path):
    """The convergence record (a dict with ``interpolation_factor``), or None."""
    path = analysis_folder(opt_path) / INTERPOLATION_RECORD
    try:
        record = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(record, dict) or record.get("interpolation_factor") is None:
        return None
    return record


def production_collect(opt_path):
    """Write amset_transport.csv from the finished production runs.

    Returns ``{carrier: best row by power factor}`` or None.
    """
    folder = stage_folder(opt_path, "production")
    finished, total = run_counts(folder)
    rows = []
    for run in _run_dirs(folder):
        path = transport_file(run)
        if path is not None:
            rows += read_transport(path, _read_factor(run))
    if not rows:
        print(
            f"ERROR: no finished AMSET production runs in {folder}"
            + (f" (0 of {total})" if total else "")
            + ". Submit them first, or wait for them to finish."
        )
        return None
    if finished < total:
        print(
            f"WARNING: only {finished} of {total} production runs have finished; "
            "the results cover those only. Collect again once the rest finish."
        )
    rows = _sorted_rows(rows)
    out_dir = analysis_folder(opt_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = _write_csv(out_dir / TRANSPORT_CSV, rows)

    best = _best_by_carrier(rows)
    print(f"Transport results ({len(rows)} points from {finished} runs) written to {path}")
    for carrier, row in best.items():
        print(
            f"  highest {CARRIER_NAMES[carrier]} power factor: {row[PF]:.3e} W/(m K^2) "
            f"at {row['concentration_cm3']:.2e} cm^-3, {row['temperature_K']:g} K "
            f"(sigma {row[SIGMA]:.3e} S/m, S {row[SEEBECK]:.1f} uV/K)"
        )
    return best


def report_status(opt_path, route="single"):
    """Print where the AMSET runs stand for one structure, and what they still
    need (as the options on ``route`` that make it)."""
    struct_dir = Path(opt_path).parent
    print(f"AMSET runs in {amset_folder(opt_path)}:")
    for stage in STAGES:
        finished, total = run_counts(stage_folder(opt_path, stage))
        counts = f"  ({finished} of {total} runs finished)" if total else ""
        print(f"  {STAGE_NAMES[stage]:<28} {stage_state(struct_dir, stage)}{counts}")
    record = read_interpolation_record(opt_path)
    if record:
        state = "converged" if record.get("converged") else "NOT shown converged"
        print(f"  interpolation factor: {record['interpolation_factor']} ({state})")
    results = analysis_folder(opt_path) / TRANSPORT_CSV
    if results.is_file():
        print(f"  transport results: {results}")
    ready = readiness(opt_path, route)
    if ready.missing:
        print("  NOT READY - still needs:")
        for m in ready.missing:
            print(f"    {m.label:<30} {m.step}")
    else:
        print("  inputs: all present")
    for m in ready.optional:
        print(f"  optional: {m.label:<20} {m.step} (without it the bands are "
              "used unscissored)")
    text, step = stage_progress(opt_path, route)
    if ready.ready:
        print(f"  next: {step}" if step else f"  now: {text}")
