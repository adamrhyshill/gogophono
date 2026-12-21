"""Find a structure's magnetic ground state automatically.

A plain CIF carries no spins, so the composition default starts every
structure with magnetic elements ferromagnetic. For an antiferromagnet that is
the wrong state in too small a cell. This stage, run after the convergence test
and before the optimisation, settles it by calculation:

1. Structures that need no screen are passed through: no magnetic elements, an
   order already given (structure.yaml or a magnetic CIF), molecular crystals,
   or magnetism switched off. If their convergence test was spin-polarised and
   the moments vanished, they are recorded as non-magnetic, so every later
   stage runs without spin polarisation.
2. An extended material whose moments survived the (ferromagnetic)
   convergence test gets candidate orders: ferromagnetic, ferrimagnetic (one
   set of symmetry-equivalent magnetic sites flipped) and antiferromagnetic
   (propagation vectors with components 0, 1/2 or 1 of the conventional
   cell). Symmetry-equivalent candidates are merged, cells are capped in size,
   and each is built in its smallest (magnetic primitive) cell.
3. Each candidate runs as a static calculation at the converged ENCUT and
   k-point spacing, with the structure's +U.
4. The lowest energy per atom wins, provided its moments kept the pattern they
   started from (a candidate that relaxed into another state is passed over).
   If the moments of the winner vanished, the structure is non-magnetic. The
   winning order is recorded in ``symmetry.yaml`` and the structure is
   standardised again in its magnetic cell, which the optimisation then uses.

An order given in structure.yaml always takes precedence over the screen.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import csv
import json
import shutil

import numpy as np
from importlib_resources import files

import gogophono.io_menu.hpc_scripts as hpc
import gogophono.tools.vasp_parse as vp
from gogophono.convergence import inherit
from gogophono.io_menu import magnetism, mode
from gogophono.io_menu.output import say
from gogophono.tools import submission, symmetry

MAG_DIR_NAME = "0_magnetic_screen"
CONV_DIR_NAME = "0_convergence_test"
MANIFEST_NAME = "screen.json"
RESULTS_NAME = "screen_results.csv"
# below this (Bohr magnetons) a moment counts as gone
MOMENT_TOL = 0.1

_enabled = True
_max_candidates = 8
_max_cell_factor = 4


def set_enabled(value):
    global _enabled
    _enabled = bool(value)


def get_enabled():
    return _enabled


def set_limits(max_candidates, max_cell_factor):
    """At most ``max_candidates`` orders, each in a cell of at most
    ``max_cell_factor`` times the crystallographic primitive cell."""
    global _max_candidates, _max_cell_factor
    _max_candidates = max(1, int(max_candidates))
    _max_cell_factor = max(1, int(max_cell_factor))


# --- what a structure needs --------------------------------------------------


def _order_given(struct_dir, record):
    """True when the magnetic order comes from the user or the input file."""
    settings, _ = symmetry.structure_settings(struct_dir)
    return settings["magmom"] is not None or record.get("magnetic") is not None


def _is_molecular(struct_dir):
    setting = mode.get_mode_setting()
    if setting in ("mol", "mat"):
        return setting == "mol"
    from gogophono.tools.mode_detect import recommend_mode

    found, _ = recommend_mode(Path(struct_dir) / "POSCAR")
    return found == "mol"


def convergence_magnetic(struct_dir):
    """Whether the spin-polarised convergence runs kept a moment.

    True if any finished run did, False if all of them lost it, None when there
    is no finished spin-polarised run to judge by.
    """
    conv_dir = Path(struct_dir) / CONV_DIR_NAME
    if not conv_dir.is_dir():
        return None
    verdicts = []
    for run in sorted(p for p in conv_dir.iterdir() if p.is_dir()):
        if not (run / "OUTCAR").is_file() or not (run / "INCAR").is_file():
            continue
        try:
            spin = int(vp.parse_incar(run / "INCAR").get("ISPIN", 1))
        except (TypeError, ValueError):
            continue
        if spin != 2:
            continue
        info = vp.check_magnetic_output(run, tol=MOMENT_TOL, silent=True)
        if info["magnetic"] is not None:
            verdicts.append(info["magnetic"])
    if not verdicts:
        return None
    return any(verdicts)


def _record_result(struct_dir, screened):
    """Store a screen result and standardise the structure again under it."""
    record = symmetry.read_record(struct_dir)
    record["screened"] = screened
    symmetry.write_record(struct_dir, record)
    symmetry.prepare_structure(Path(struct_dir) / "POSCAR")


def _nonmagnetic(struct_dir, why):
    _record_result(struct_dir, {
        "magmom": "off", "k": None, "result": "non-magnetic", "source": why,
    })


def classify(struct_dir):
    """What the structure needs, without changing anything: ``(state, detail)``.

    ``state`` is one of "done", "not needed", "non-magnetic" (the convergence
    test's moments vanished; not yet recorded), or "screen" (candidates to
    run or collect).
    """
    struct_dir = Path(struct_dir)
    record = symmetry.read_record(struct_dir)
    if not record:
        return "not needed", "set up before structures were standardised"
    if record.get("screened"):
        return "done", record["screened"].get("result", "done")
    if _order_given(struct_dir, record):
        return "not needed", "magnetic order given"
    if magnetism.get_magnetism() == "off":
        return "not needed", "magnetism switched off"
    if convergence_magnetic(struct_dir) is False:
        return "non-magnetic", "moments vanished in the convergence test"
    if not record.get("magnetic_elements"):
        return "not needed", "no magnetic elements"
    if not get_enabled():
        return "not needed", "screen switched off (ferromagnetic start)"
    if _is_molecular(struct_dir):
        return "not needed", "molecular crystal (ferromagnetic start)"
    return "screen", ""


def assess(struct_dir):
    """:func:`classify`, recording a vanished moment as non-magnetic."""
    state, detail = classify(struct_dir)
    if state == "non-magnetic":
        _nonmagnetic(struct_dir, "convergence test")
    return state, detail


def blocks_optimisation(struct_dir):
    """True when the structure must finish its magnetic screen first."""
    state, _ = assess(struct_dir)
    return state == "screen"


# --- candidate orders --------------------------------------------------------


@dataclass
class Candidate:
    name: str
    spec: dict  # {"magmom": ..., "k": ...} relative to INPUT_CELL
    structure: object  # pymatgen Structure (magnetic primitive cell)
    moments: list
    magnetic_group: tuple


def _k_name(k):
    return "AFM_k" + "_".join(f"{v:g}" for v in k)


def _signature(structure, moments, flip=False):
    """(element, spin sign) per site, for comparing candidates."""
    sign = -1 if flip else 1
    return [
        (site.specie.symbol, int(np.sign(round(sign * m, 3))))
        for site, m in zip(structure, moments)
    ]


def _same_order(a, b):
    """True when two candidates are the same order (or its global spin flip)."""
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher

    if len(a.structure) != len(b.structure):
        return False
    matcher = StructureMatcher(primitive_cell=False, scale=False, attempt_supercell=False)
    first = _signature(a.structure, a.moments)
    for flip in (False, True):
        second = _signature(b.structure, b.moments, flip)
        keys = sorted(set(first) | set(second))
        number = {key: i + 1 for i, key in enumerate(keys)}

        def decorated(structure, signature):
            return Structure(
                structure.lattice, [number[s] for s in signature], structure.frac_coords
            )

        if matcher.fit(decorated(a.structure, first), decorated(b.structure, second)):
            return True
    return False


def _ferrimagnetic_specs(structure, seeds, symprec):
    """Specs flipping one set of symmetry-equivalent magnetic sites."""
    data = symmetry._dataset(
        (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers),
        symprec,
    )
    if data is None:
        return []
    orbits = {}
    for i, site in enumerate(structure):
        if site.specie.symbol in seeds:
            orbits.setdefault(int(data.equivalent_atoms[i]), []).append(i)
    if len(orbits) < 2:
        return []
    specs = []
    for n, members in enumerate(orbits.values(), start=1):
        moments = [seeds.get(site.specie.symbol, 0.0) for site in structure]
        for i in members:
            moments[i] = -moments[i]
        specs.append((f"FiM_{n}", {"magmom": moments, "k": None}))
    return specs


def candidates(struct_dir, max_candidates=None, max_cell_factor=None):
    """The distinct magnetic orders to compute for the structure in ``struct_dir``."""
    max_candidates = max_candidates or _max_candidates
    max_cell_factor = max_cell_factor or _max_cell_factor
    struct_dir = Path(struct_dir)
    record = symmetry.read_record(struct_dir)
    settings, _ = symmetry.structure_settings(struct_dir)
    structure = symmetry._read_structure(struct_dir / symmetry.INPUT_CELL_NAME)
    seeds = {e: vp.magnetic_elements[e] for e in record["magnetic_elements"]}

    # candidates run in the smallest standard cells, whatever the setting the
    # structure is finally written in
    base = dict(settings, cell="primitive", setting="standard", magmom=None, k=None)
    primitive_atoms = len(symmetry.standardise(structure, base).structure)
    limit = max_cell_factor * primitive_atoms

    specs = [("FM", {"magmom": seeds, "k": None})]
    specs += _ferrimagnetic_specs(structure, seeds, settings["symprec"])
    for k in product((0.0, 0.5, 1.0), repeat=3):
        if any(k):
            specs.append((_k_name(k), {"magmom": seeds, "k": list(k)}))

    found = []
    for name, spec in specs:
        try:
            result = symmetry.standardise(structure, dict(base, **spec))
        except symmetry.SymmetryError:
            continue  # e.g. a k that leaves centred sites without a moment
        if result.moments is None or len(result.structure) > limit:
            continue
        signs = {np.sign(m) for m in result.moments if abs(m) > 1e-6}
        if name != "FM" and len(signs) < 2:
            continue  # all parallel: the ferromagnet again
        candidate = Candidate(
            name, spec, result.structure, result.moments,
            result.magnetic_group or result.output_group,
        )
        if any(_same_order(candidate, other) for other in found):
            continue
        found.append(candidate)
    # the ferromagnet first, then the smallest cells
    found = found[:1] + sorted(found[1:], key=lambda c: len(c.structure))
    return found[:max_candidates]


# --- running the screen ------------------------------------------------------


def _reciprocal_lengths(structure):
    return structure.lattice.reciprocal_lattice.abc


def setup(struct_dir, resources, dry_run=False):
    """Write and submit one static run per candidate order.

    Returns the candidate names, or None when nothing could be set up.
    """
    from pymatgen.io.vasp import Poscar
    from gogophono.convergence import conv_process

    struct_dir = Path(struct_dir)
    conv_dir = struct_dir / CONV_DIR_NAME
    conv = conv_process.get_conv_val(conv_dir)
    k_conv, encut = [int(n) for n in conv[:3]], conv[3]
    b_conv = _reciprocal_lengths(Poscar.from_file(str(conv_dir / "POSCAR")).structure)
    conv_symbols = vp._poscar_symbols(conv_dir / "POSCAR")

    found = candidates(struct_dir)
    if not found:
        print(f"{struct_dir.name}: no candidate orders could be built.")
        return None
    screen_dir = struct_dir / MAG_DIR_NAME
    screen_dir.mkdir(exist_ok=True)
    driver = files("gogophono") / "templates" / "python_jobs" / "run_single.py"
    manifest = {"encut": encut, "kmesh_conv": k_conv, "candidates": []}
    for candidate in found:
        run = screen_dir / candidate.name
        run.mkdir(exist_ok=True)
        poscar = run / "POSCAR"
        Poscar(candidate.structure, comment=f"{struct_dir.name} {candidate.name}").write_file(
            str(poscar)
        )
        if vp._poscar_symbols(poscar) == conv_symbols:
            shutil.copy(conv_dir / "POTCAR", run / "POTCAR")
        elif not vp.create_potcar(poscar):
            print(f"{struct_dir.name} {candidate.name}: no POTCAR could be made; skipped.")
            continue
        kmesh = inherit.scale_kmesh(
            k_conv, b_conv, _reciprocal_lengths(candidate.structure)
        )
        vp.write_k_points(run / "INCAR", kmesh, "KPOINTS")
        res = hpc.resolve_resources_for_poscar(resources, poscar)
        vp.write_incar(run / "INCAR", encut, "INCAR", "opt", res.cores, res.nodes)
        # a static run seeded with this candidate's order. Gaussian smearing
        # for every candidate: the tetrahedron method aborts on the coarse
        # meshes of the larger cells, and the energies must be comparable
        vp.incar_change(
            run / "INCAR",
            ["ISPIN", "MAGMOM", "NSW", "IBRION", "LORBIT", "ISMEAR", "SIGMA"],
            [2, vp.format_magmom(candidate.moments), 0, -1, 10, 0, 0.05],
            add_missing=True,
        )
        shutil.copy(driver, run / "run_single.py")
        job = run / "magnetic_screen_VASP.sub"
        job.write_text(
            hpc.write_job_script("run_single.py", "VASP_mag", res.cores, res.time, res.nodes)
        )
        if dry_run:
            submission.record_submission(job, False, dry_run=True)
        else:
            result = hpc.submit_job(job)
            submission.record_submission(
                job, result is not False, job_id=hpc.job_id_of(result)
            )
        manifest["candidates"].append({
            "name": candidate.name,
            "spec": candidate.spec,
            "atoms": len(candidate.structure),
            "magnetic_group": list(candidate.magnetic_group),
            "moments": candidate.moments,
            "kpoints": kmesh,
        })
    (screen_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    return [c["name"] for c in manifest["candidates"]]


def _final_state(seed, per_ion, total):
    """"collapsed", "kept" or "changed": what the run did to its starting order."""
    if per_ion:
        if all(abs(m) < MOMENT_TOL for m in per_ion):
            return "collapsed"
        for start, end in zip(seed, per_ion):
            if abs(start) < 1e-6:
                continue
            if abs(end) < MOMENT_TOL or np.sign(end) != np.sign(start):
                return "changed"
        return "kept"
    # no per-ion moments: only a ferromagnetic start can be judged, by its total
    parallel = len({np.sign(m) for m in seed if abs(m) > 1e-6}) < 2
    if parallel and total is not None and np.linalg.norm(total) < MOMENT_TOL:
        return "collapsed"
    return "kept"


def collect(struct_dir, allow_incomplete=False):
    """Pick the ground state once the candidate runs have finished.

    Returns ``(finished, total, result)``; ``result`` is the chosen order's
    name (recorded, and the structure standardised in its cell), or None while
    runs are still going (or none finished).
    """
    struct_dir = Path(struct_dir)
    screen_dir = struct_dir / MAG_DIR_NAME
    manifest = json.loads((screen_dir / MANIFEST_NAME).read_text())
    rows = []
    for entry in manifest["candidates"]:
        run = screen_dir / entry["name"]
        energy = None
        if (run / "OUTCAR").is_file():
            energy = vp.read_outcar_energy(run / "OUTCAR")
        if energy is None:
            rows.append(dict(entry, done=False))
            continue
        info = vp.check_magnetic_output(run, tol=MOMENT_TOL, silent=True)
        state = _final_state(entry["moments"], info["per_ion"], info["total_moment"])
        rows.append(dict(
            entry, done=True, energy=energy / entry["atoms"], state=state,
            max_moment=max((abs(m) for m in info["per_ion"]), default=None),
        ))
    finished = [r for r in rows if r["done"]]
    if not finished or (len(finished) < len(rows) and not allow_incomplete):
        return len(finished), len(rows), None

    finished.sort(key=lambda r: r["energy"])
    lowest = finished[0]["energy"]
    winner = None
    for row in finished:
        if row["state"] in ("collapsed", "kept"):
            winner = row
            break
    if winner is None:
        # every run left its starting order: fall back to the lowest energy
        winner = finished[0]
        print(
            f"WARNING: {struct_dir.name}: every candidate's moments changed during "
            f"its run; {winner['name']} (lowest energy) is used. Check "
            f"{screen_dir / RESULTS_NAME}."
        )

    with open(screen_dir / RESULTS_NAME, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["candidate", "atoms", "E [eV/atom]", "dE [meV/atom]", "final state",
             "max |moment| [muB]", "chosen"]
        )
        for row in sorted(rows, key=lambda r: (not r["done"], r.get("energy", 0))):
            if not row["done"]:
                writer.writerow([row["name"], row["atoms"], "", "", "not finished", "", ""])
                continue
            writer.writerow([
                row["name"], row["atoms"], f"{row['energy']:.6f}",
                f"{1000 * (row['energy'] - lowest):.2f}", row["state"],
                "" if row["max_moment"] is None else f"{row['max_moment']:.2f}",
                "yes" if row is winner else "",
            ])

    energies = {r["name"]: round(1000 * (r["energy"] - lowest), 3) for r in finished}
    if winner["state"] == "collapsed":
        result = "non-magnetic"
        screened = {"magmom": "off", "k": None}
    else:
        result = winner["name"]
        screened = dict(winner["spec"])
    screened.update({
        "result": result,
        "source": "magnetic screen",
        "dE_meV_per_atom": energies,
    })
    _record_result(struct_dir, screened)
    return len(finished), len(rows), result


def advance(struct_dir, resources, dry_run=False, allow_incomplete=False):
    """Take one structure as far through the screen as it can go now.

    Returns a short status for the batch summary.
    """
    struct_dir = Path(struct_dir)
    state, detail = assess(struct_dir)
    if state != "screen":
        return f"{state}: {detail}" if detail else state
    screen_dir = struct_dir / MAG_DIR_NAME
    if not (screen_dir / MANIFEST_NAME).is_file():
        names = setup(struct_dir, resources, dry_run)
        if not names:
            return "failed: no candidates set up"
        verb = "prepared" if dry_run else "submitted"
        return f"{verb} {len(names)} candidate(s): {', '.join(names)}"
    finished, total, result = collect(struct_dir, allow_incomplete)
    if result is None:
        return f"waiting: {finished} of {total} candidate run(s) finished"
    record = symmetry.read_record(struct_dir)
    atoms = record["output"]["atoms"]
    return f"done: {result} ({atoms} atoms in the {record['output']['cell']} cell)"


# --- the optimisation's starting point ---------------------------------------


def _same_cell(a, b):
    from pymatgen.io.vasp import Poscar

    try:
        first = Poscar.from_file(str(a), check_for_potcar=False).structure
        second = Poscar.from_file(str(b), check_for_potcar=False).structure
    except Exception:
        return False
    return (
        len(first) == len(second)
        and [s.specie.symbol for s in first] == [s.specie.symbol for s in second]
        and np.allclose(first.lattice.matrix, second.lattice.matrix, atol=1e-4)
        and np.allclose(first.frac_coords, second.frac_coords, atol=1e-4)
    )


def optimisation_inputs(conv_dir, kmesh):
    """The POSCAR and k-mesh an optimisation should start from.

    Normally the convergence test's POSCAR and converged mesh. When the
    magnetic screen moved the structure into a different (magnetic) cell, the
    structure folder's standardised POSCAR is used instead, with the converged
    k-point spacing carried over to it. A structure whose convergence moments
    vanished is recorded as non-magnetic here too, if the screen step was not
    run for it.
    """
    from pymatgen.io.vasp import Poscar

    conv_dir = Path(conv_dir)
    struct_dir = conv_dir.parent
    conv_poscar = conv_dir / "POSCAR"
    record = symmetry.read_record(struct_dir)
    if record and not record.get("screened"):
        assess(struct_dir)  # records a vanished moment as non-magnetic
        record = symmetry.read_record(struct_dir)
    struct_poscar = struct_dir / "POSCAR"
    if not record or not record.get("screened") or not struct_poscar.is_file():
        return conv_poscar, list(kmesh)
    if _same_cell(conv_poscar, struct_poscar):
        return conv_poscar, list(kmesh)
    b_conv = _reciprocal_lengths(Poscar.from_file(str(conv_poscar)).structure)
    b_new = _reciprocal_lengths(Poscar.from_file(str(struct_poscar)).structure)
    say(f"{struct_dir.name}: optimising in the magnetic cell from the screen.")
    return struct_poscar, inherit.scale_kmesh([int(n) for n in kmesh], b_conv, b_new)
