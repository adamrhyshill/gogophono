"""Compute molecular-crystal lattice energies from completed optimisations.

For a crystal built from one or more chemically distinct molecular species, the
lattice energy per formula unit is::

    E_lattice = (E_crystal  -  sum_i N_i * E_gas,i) / Z

where ``E_crystal`` is the final total energy of the optimised crystal, ``N_i``
is the number of molecules of species ``i`` in the crystal cell, ``E_gas,i`` is
the final total energy of the *lowest-energy* optimised gas-phase conformer of
species ``i``, and ``Z`` is the number of formula units in the cell.

Species are identified by composition (element counts) read from each gas
``POSCAR.Opt``; conformers of the same species are grouped and the lowest-energy
one is used as the reference. The stoichiometry ``N_i`` is found by solving for
integer molecule counts that exactly reproduce the optimised crystal's
composition; if that is ambiguous the crystal CIF is used (via ``chmpy``) to
resolve it.

Energies are read from the OUTCAR of the final optimisation restart cycle
(``Opt-NNN``) - the run that produced ``POSCAR.Opt``. The two total energies are
only comparable if computed consistently, so the energy-critical INCAR
parameters (ENCUT, XC functional, dispersion, smearing, precision) are compared
between the crystal and each gas reference, and any mismatch is flagged.

Read-only: this module submits and writes nothing.
"""

import itertools
from math import gcd
from pathlib import Path

import gogophono.tools.vasp_parse as vp
from gogophono.io_menu.file_validation import (
    validate_opt_dir,
    extract_label,
    parse_label,
)
from gogophono.workflow import status_report as sr

# 1 eV in kJ/mol (CODATA).
EV_TO_KJ_MOL = 96.48533212

# Cap on the stoichiometry brute-force search space.
_STOICH_SEARCH_CAP = 200000

# INCAR tags that must match for two total energies to be comparable.
ENERGY_CRITICAL_TAGS = (
    "ENCUT",
    "PREC",
    "GGA",
    "METAGGA",
    "LASPH",
    "ALGO",
    "ISMEAR",
    "SIGMA",
    "IVDW",
    "LUSE_VDW",
    "LHFCALC",
    "HFSCREEN",
    "AEXX",
    "LREAL",
    "ADDGRID",
)

# Tags expected to differ by design (cell relaxation vs fixed gas molecule, or
# per-structure quantities), so a difference here is not treated as a problem.
EXPECTED_DIFF_TAGS = ("ISIF", "NSW", "MAGMOM", "NBANDS", "SYSTEM")


# --------------------------------------------------------------------------- #
# small file helpers
# --------------------------------------------------------------------------- #
def _final_opt_outcar(opt_dir):
    """Return the OUTCAR of the last optimisation restart cycle in ``opt_dir``."""
    cycles = sorted(Path(opt_dir).glob("Opt-*"))
    for cycle in reversed(cycles):
        outcar = cycle / "OUTCAR"
        if outcar.is_file():
            return outcar
    return None


def _composition(poscar_path):
    """Return ``{element: count}`` for a VASP5 POSCAR/CONTCAR."""
    with open(poscar_path, "r") as handle:
        lines = handle.readlines()
    species = lines[5].split()
    # VASP5 has an element-symbol line here; digits mean a species-less VASP4 file
    if not species or any(token.lstrip("+-").isdigit() for token in species):
        raise ValueError(f"{poscar_path}: expected a VASP5 species line (line 6)")
    counts = [int(token) for token in lines[6].split()]
    comp = {}
    for element, count in zip(species, counts):
        comp[element] = comp.get(element, 0) + count
    return comp


def _comp_key(comp):
    """Hashable, order-independent key for a composition dict."""
    return tuple(sorted(comp.items()))


def _formula(comp):
    """Hill-ordered formula string for a composition dict (C, H, then A-Z)."""
    def order(element):
        return (0 if element == "C" else 1 if element == "H" else 2, element)

    return "".join(
        f"{el}{comp[el] if comp[el] > 1 else ''}" for el in sorted(comp, key=order)
    )


def _mol_name(opt_dir_name):
    """Extract ``<mol>`` from a ``1_<mol>_optimisation`` gas folder name."""
    name = opt_dir_name
    if name.startswith("1_") and name.endswith("_optimisation"):
        name = name[len("1_") : -len("_optimisation")]
    return name


# --------------------------------------------------------------------------- #
# gas references and stoichiometry
# --------------------------------------------------------------------------- #
def gas_references(struct_dir):
    """Return the lowest-energy completed gas reference per chemically distinct
    species under ``struct_dir/Gas_mols``.

    Result maps ``comp_key -> {comp, energy, name, opt_dir, n_conformers}``.
    """
    gas_root = Path(struct_dir) / sr.GAS_DIR_NAME
    refs = {}
    if not gas_root.is_dir():
        return refs
    # match every optimisation folder in Gas_mols (initial and any reopt stage),
    # grouping by composition below so a molecule optimised twice collapses to
    # one species and its lowest energy is used
    for opt_dir in gas_root.glob("*_optimisation"):
        if not validate_opt_dir(opt_dir):
            continue
        outcar = _final_opt_outcar(opt_dir)
        energy = vp.read_outcar_energy(outcar) if outcar else None
        if energy is None:
            continue
        comp = _composition(opt_dir / "POSCAR.Opt")
        key = _comp_key(comp)
        current = refs.get(key)
        if current is None:
            refs[key] = {
                "comp": comp,
                "energy": energy,
                "name": _mol_name(opt_dir.name),
                "opt_dir": opt_dir,
                "n_conformers": 1,
            }
        else:
            current["n_conformers"] += 1
            if energy < current["energy"]:
                current["energy"] = energy
                current["name"] = _mol_name(opt_dir.name)
                current["opt_dir"] = opt_dir
    return refs


def _stage_rank(opt_dir):
    """Sortable (number, letter) rank from an optimisation folder's label, so a
    later reopt stage (e.g. ``1A``) ranks above the initial one (``1``)."""
    label = extract_label(opt_dir)
    if not label:
        return (0, "")
    try:
        return parse_label(label)
    except ValueError:
        return (0, "")


def crystal_opt_stages(struct_dir):
    """Completed crystal optimisation stages (``<label>_structure_optimisation``)
    under ``struct_dir``, ordered oldest-first. A structure optimised twice
    (ISIF=3 then ISIF=1) yields two stages."""
    stages = [
        d
        for d in Path(struct_dir).glob("*_structure_optimisation")
        if d.is_dir() and validate_opt_dir(d)
    ]
    return sorted(stages, key=_stage_rank)


def select_crystal_stage(stages, gas_incars):
    """Pick the crystal optimisation stage whose energy is most comparable to the
    gas references, returning ``(stage_dir, incar)``.

    Preference order: fewest energy-critical INCAR mismatches vs the gas
    references, then a matching ISIF (so an ISIF=1 crystal stage pairs with the
    ISIF=1 gas), then the latest / most-refined stage.
    """
    scored = []
    for stage in stages:
        incar = vp.parse_incar(stage / "INCAR")
        critical = sum(len(compare_incars(incar, gi)[0]) for gi in gas_incars)
        isif_mismatch = sum(
            1 for gi in gas_incars if incar.get("ISIF") != gi.get("ISIF")
        )
        scored.append((critical, isif_mismatch, _stage_rank(stage), stage, incar))

    best_key = min((s[0], s[1]) for s in scored)
    tied = [s for s in scored if (s[0], s[1]) == best_key]
    tied.sort(key=lambda s: s[2])  # oldest -> latest
    _, _, _, stage, incar = tied[-1]  # latest among the best-matching
    return stage, incar


def solve_stoichiometry(species_comps, crystal_comp, cap=_STOICH_SEARCH_CAP):
    """Find all integer molecule counts (>= 1 per species) whose combined
    composition exactly equals ``crystal_comp``.

    Returns a list of count tuples (parallel to ``species_comps``), or ``None``
    if the search space exceeds ``cap`` (unresolvable by brute force).
    """
    species_elements = set().union(*(set(c) for c in species_comps))
    if not set(crystal_comp) <= species_elements:
        return []  # crystal contains an element no gas reference provides

    bounds = []
    for comp in species_comps:
        bounds.append(min(crystal_comp.get(el, 0) // n for el, n in comp.items()))
    if any(bound < 1 for bound in bounds):
        return []

    space = 1
    for bound in bounds:
        space *= bound
        if space > cap:
            return None

    solutions = []
    for counts in itertools.product(*(range(1, bound + 1) for bound in bounds)):
        total = {}
        for count, comp in zip(counts, species_comps):
            for element, per in comp.items():
                total[element] = total.get(element, 0) + count * per
        if total == crystal_comp:
            solutions.append(counts)
    return solutions


def _find_cif(struct_dir):
    """Locate the structure's source CIF for the two supported layouts.

    * single calculation: the CIF sits inside the structure folder itself,
      alongside the ``0_convergence_test`` folder (any file name).
    * workflow batch: the CIF sits beside the stem-named structure folder and is
      named after it (``<struct>.parent / <struct>.name + '.cif'``).

    The local CIF is checked first (``glob`` here is non-recursive, so gas CIFs
    nested under ``Gas_mols`` are not picked up), then the workflow sibling.
    """
    struct = Path(struct_dir)
    local_cifs = sorted(struct.glob("*.cif"))
    if local_cifs:
        return local_cifs[0]
    workflow_cif = struct.parent / f"{struct.name}.cif"
    if workflow_cif.is_file():
        return workflow_cif
    return None


def _molecule_composition(molecule):
    """Composition dict for a chmpy Molecule, or None if it can't be read."""
    try:
        symbols = [getattr(el, "symbol", str(el)) for el in molecule.elements]
    except Exception:
        return None
    comp = {}
    for symbol in symbols:
        comp[symbol] = comp.get(symbol, 0) + 1
    return comp


def stoichiometry_from_cif(cif_path, species_comps, crystal_comp):
    """Molecule counts per species from the CIF (via chmpy), scaled to and
    verified against ``crystal_comp``. Returns a counts list or None.
    """
    try:
        import chmpy

        crystal = chmpy.Crystal.from_cif_file(str(cif_path))
        molecules = crystal.molecule_dict()
    except Exception:
        return None

    cif_counts = {}
    for molecule_list in molecules.values():
        for molecule in molecule_list:
            comp = _molecule_composition(molecule)
            if comp is None:
                return None
            key = _comp_key(comp)
            cif_counts[key] = cif_counts.get(key, 0) + 1

    keys = [_comp_key(comp) for comp in species_comps]
    if set(keys) != set(cif_counts):
        return None  # CIF species do not match the available gas references
    per_cell = [cif_counts[key] for key in keys]

    # composition of the CIF's molecule set, then the integer scale to the cell
    base = {}
    for count, comp in zip(per_cell, species_comps):
        for element, per in comp.items():
            base[element] = base.get(element, 0) + count * per
    scale = None
    for element, target in crystal_comp.items():
        have = base.get(element, 0)
        if have == 0 or target % have != 0:
            return None
        this_scale = target // have
        if scale is None:
            scale = this_scale
        elif scale != this_scale:
            return None
    if not scale or scale < 1:
        return None

    counts = [count * scale for count in per_cell]
    total = {}
    for count, comp in zip(counts, species_comps):
        for element, per in comp.items():
            total[element] = total.get(element, 0) + count * per
    return counts if total == crystal_comp else None


def _resolve_stoichiometry(struct_dir, species_comps, crystal_comp):
    """Determine molecule counts per species. Returns ``(counts, source)`` on
    success or ``(None, reason)`` on failure."""
    # prefer the CIF (matches how the gas molecules were extracted)
    cif = _find_cif(struct_dir)
    if cif is not None:
        cif_counts = stoichiometry_from_cif(cif, species_comps, crystal_comp)
        if cif_counts is not None:
            return cif_counts, f"CIF ({cif.name})"

    solutions = solve_stoichiometry(species_comps, crystal_comp)
    if solutions is None:
        return None, "stoichiometry search space too large to resolve"
    if not solutions:
        return None, "gas references do not combine to the crystal composition"
    if len(solutions) == 1:
        return list(solutions[0]), "composition matching"
    return None, (
        f"stoichiometry ambiguous ({len(solutions)} integer solutions); "
        "a readable crystal CIF is needed to resolve it"
    )


# --------------------------------------------------------------------------- #
# INCAR consistency
# --------------------------------------------------------------------------- #
def compare_incars(crystal_incar, gas_incar):
    """Return ``(critical, other)`` lists of ``(tag, crystal_value, gas_value)``
    for differing tags, split by whether the tag is energy-critical. Tags in
    :data:`EXPECTED_DIFF_TAGS` are ignored."""
    critical, other = [], []
    for tag in sorted(set(crystal_incar) | set(gas_incar)):
        if tag in EXPECTED_DIFF_TAGS:
            continue
        crystal_value = crystal_incar.get(tag)
        gas_value = gas_incar.get(tag)
        if crystal_value == gas_value:
            continue
        (critical if tag in ENERGY_CRITICAL_TAGS else other).append(
            (tag, crystal_value, gas_value)
        )
    return critical, other


# --------------------------------------------------------------------------- #
# top-level computation and reporting
# --------------------------------------------------------------------------- #
def lattice_energy_for_structure(struct_dir):
    """Compute the lattice energy for one crystal structure folder.

    Returns a result dict; if it cannot be computed, ``error`` holds a reason.
    """
    struct = Path(struct_dir)
    result = {"name": struct.name, "error": None}

    stages = crystal_opt_stages(struct)
    if not stages:
        result["error"] = "crystal optimisation not complete (no POSCAR.Opt)"
        return result

    refs = gas_references(struct)
    if not refs:
        result["error"] = "no completed gas-phase reference optimisation"
        return result

    species_keys = list(refs)
    species_comps = [refs[key]["comp"] for key in species_keys]
    gas_incars = [vp.parse_incar(refs[key]["opt_dir"] / "INCAR") for key in species_keys]

    # of the (possibly several) crystal optimisation stages, use the one whose
    # settings best match the gas references so the solid and gas energies are
    # comparable
    crystal_opt, crystal_incar = select_crystal_stage(stages, gas_incars)

    crystal_outcar = _final_opt_outcar(crystal_opt)
    e_crystal = vp.read_outcar_energy(crystal_outcar) if crystal_outcar else None
    if e_crystal is None:
        result["error"] = "crystal OUTCAR has no converged final energy"
        return result
    crystal_comp = _composition(crystal_opt / "POSCAR.Opt")

    counts, source = _resolve_stoichiometry(struct, species_comps, crystal_comp)
    if counts is None:
        result["error"] = source
        return result

    # lattice energy
    e_cell = e_crystal - sum(
        n * refs[key]["energy"] for n, key in zip(counts, species_keys)
    )
    z_fu = 0
    for n in counts:
        z_fu = gcd(z_fu, n)
    z_fu = z_fu or 1
    e_per_fu = e_cell / z_fu

    # INCAR consistency: chosen crystal stage vs each gas reference actually used
    critical, other = [], []
    for key, gas_incar in zip(species_keys, gas_incars):
        c, o = compare_incars(crystal_incar, gas_incar)
        critical += [(refs[key]["name"], *m) for m in c]
        other += [(refs[key]["name"], *m) for m in o]

    species_rows = []
    for n, key in zip(counts, species_keys):
        ref = refs[key]
        species_rows.append(
            {
                "formula": _formula(ref["comp"]),
                "name": ref["name"],
                "count": n,
                "reduced": n // z_fu,
                "energy": ref["energy"],
                "n_conformers": ref["n_conformers"],
            }
        )

    result.update(
        {
            "stoich_source": source,
            "crystal_stage": crystal_opt.name,
            "crystal_isif": crystal_incar.get("ISIF"),
            "e_crystal": e_crystal,
            "e_cell": e_cell,
            "z_fu": z_fu,
            "crystal_comp": crystal_comp,
            "n_atoms_cell": sum(crystal_comp.values()),
            "e_latt_ev": e_per_fu,
            "e_latt_kjmol": e_per_fu * EV_TO_KJ_MOL,
            "species": species_rows,
            "critical_mismatches": critical,
            "other_mismatches": other,
        }
    )
    return result


def report_lattice_energies(parent_dir):
    """Print per-structure lattice energies for every crystal under ``parent_dir``."""
    structures = sr.find_structures(parent_dir)
    if not structures:
        print(
            f"No crystal structures found under {parent_dir} "
            f"(looked for '{sr.CONV_DIR_NAME}' folders)."
        )
        return

    print(f"\n=== Lattice energies: {parent_dir} ===\n")
    computed = 0
    for i, struct in enumerate(structures, 1):
        result = lattice_energy_for_structure(struct)
        print(f"[{i}] {result['name']}")
        if result["error"]:
            print(f"    skipped: {result['error']}\n")
            continue
        computed += 1

        formula_unit = " + ".join(
            f"{row['reduced']}x {row['formula']}" for row in result["species"]
        )
        print(f"    stoichiometry : {formula_unit}  (from {result['stoich_source']})")
        print(f"    Z             : {result['z_fu']} formula unit(s) per cell")
        for row in result["species"]:
            conf = (
                f", lowest of {row['n_conformers']}"
                if row["n_conformers"] > 1
                else ""
            )
            print(
                f"      {row['count']}x {row['formula']:<12} "
                f"E_gas = {row['energy']:.6f} eV  ({row['name']}{conf})"
            )
        isif = result["crystal_isif"]
        isif_str = f", ISIF={isif}" if isif is not None else ""
        print(
            f"    E_crystal     : {result['e_crystal']:.6f} eV "
            f"(stage {result['crystal_stage']}{isif_str})"
        )
        print(
            f"    E_lattice     : {result['e_latt_ev']:.6f} eV/formula unit "
            f"({result['e_latt_kjmol']:.2f} kJ/mol)"
        )
        if result["critical_mismatches"]:
            print(
                "    WARNING - energy-critical INCAR parameters differ; "
                "lattice energy is UNRELIABLE:"
            )
            for species, tag, crystal_value, gas_value in result["critical_mismatches"]:
                print(
                    f"        [{species}] {tag}: "
                    f"crystal={crystal_value!r}  gas={gas_value!r}"
                )
        if result["other_mismatches"]:
            print("    note - other INCAR differences:")
            for species, tag, crystal_value, gas_value in result["other_mismatches"]:
                print(
                    f"        [{species}] {tag}: "
                    f"crystal={crystal_value!r}  gas={gas_value!r}"
                )
        print()

    print(f"Computed lattice energy for {computed}/{len(structures)} structure(s).")
