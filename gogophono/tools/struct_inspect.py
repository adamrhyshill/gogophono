"""Quick structural inspection and comparison helpers for the tools menu.

``inspect_structure`` summarises a single structure (formula, cell, symmetry,
density, and a suggested phonon supercell), and ``compare_structures`` reports
how two structures differ (cell parameters, volume and an RMS atomic
displacement). Both read anything pymatgen can parse (POSCAR/CONTCAR/CIF).
Read-only: nothing is written or submitted.
"""

import math
from pathlib import Path


def _load_structure(struct_path):
    """Load a structure with pymatgen, returning it or None (with a message)."""
    try:
        from pymatgen.core import Structure
    except ImportError as exc:
        print(f"ERROR: pymatgen is required for structure inspection ({exc}).")
        return None
    try:
        return Structure.from_file(str(struct_path))
    except Exception as exc:
        print(f"ERROR: could not read structure {struct_path} ({exc}).")
        return None


def inspect_structure(struct_path, target_length=15.0):
    """Print a summary of the structure at ``struct_path``.

    Reports the reduced formula, atom count, lattice parameters, cell volume,
    density and space group, plus the supercell multipliers needed for each axis
    to reach ``target_length`` Angstrom (a sensible starting point for a phonon
    calculation). Returns a dict of the key values, or None on failure.
    """
    structure = _load_structure(struct_path)
    if structure is None:
        return None

    lattice = structure.lattice
    a, b, c = lattice.abc
    alpha, beta, gamma = lattice.angles

    print(f"\n--- Structure: {Path(struct_path).name} ---")
    print(f"Formula      : {structure.composition.reduced_formula}")
    print(f"Atoms        : {len(structure)}")
    print(f"Lattice (Ang): a={a:.4f}  b={b:.4f}  c={c:.4f}")
    print(f"Angles (deg) : alpha={alpha:.2f}  beta={beta:.2f}  gamma={gamma:.2f}")
    print(f"Volume       : {lattice.volume:.2f} Ang^3")
    try:
        print(f"Density      : {structure.density:.3f} g/cm^3")
    except Exception:
        pass

    spacegroup = None
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        analyzer = SpacegroupAnalyzer(structure)
        spacegroup = analyzer.get_space_group_symbol()
        number = analyzer.get_space_group_number()
        print(f"Space group  : {spacegroup} (No. {number})")
    except Exception as exc:
        print(f"Space group  : could not determine ({exc})")

    # supercell multipliers to reach the target length on each axis
    supercell = [max(1, math.ceil(target_length / length)) for length in (a, b, c)]
    print(
        f"Suggested supercell for >= {target_length:g} Ang/axis: "
        f"{supercell[0]} x {supercell[1]} x {supercell[2]}"
    )
    print("")

    return {
        "formula": structure.composition.reduced_formula,
        "n_atoms": len(structure),
        "abc": (a, b, c),
        "angles": (alpha, beta, gamma),
        "volume": lattice.volume,
        "spacegroup": spacegroup,
        "supercell": supercell,
    }


def compare_structures(path_a, path_b):
    """Report how the two structures differ.

    Compares the lattice parameters and cell volume, and - when the two cells
    hold comparable atoms - the RMS atomic displacement between them (via
    pymatgen's StructureMatcher, which handles equivalent settings). Useful for
    checking how far a structure moved during relaxation. Returns a dict of the
    differences, or None on failure.
    """
    struct_a = _load_structure(path_a)
    struct_b = _load_structure(path_b)
    if struct_a is None or struct_b is None:
        return None

    la, lb = struct_a.lattice, struct_b.lattice
    print(f"\n--- Comparing structures ---")
    print(f"A: {Path(path_a).name}   B: {Path(path_b).name}")
    print(f"Formula : A={struct_a.composition.reduced_formula}  "
          f"B={struct_b.composition.reduced_formula}")

    print("\n            A          B          diff")
    for label, va, vb in (
        ("a (Ang)", la.abc[0], lb.abc[0]),
        ("b (Ang)", la.abc[1], lb.abc[1]),
        ("c (Ang)", la.abc[2], lb.abc[2]),
        ("alpha", la.angles[0], lb.angles[0]),
        ("beta", la.angles[1], lb.angles[1]),
        ("gamma", la.angles[2], lb.angles[2]),
        ("volume", la.volume, lb.volume),
    ):
        print(f"  {label:<8} {va:>9.4f}  {vb:>9.4f}  {vb - va:>+9.4f}")

    dvol = 100.0 * (lb.volume - la.volume) / la.volume
    print(f"  volume change: {dvol:+.2f}%")

    rms = None
    try:
        from pymatgen.analysis.structure_matcher import StructureMatcher

        matcher = StructureMatcher(primitive_cell=False, attempt_supercell=False)
        result = matcher.get_rms_dist(struct_a, struct_b)
        if result is not None:
            rms = result[0]
            print(f"  RMS atomic displacement: {rms:.4f} (fractional, normalised)")
        else:
            print(
                "  RMS displacement: structures are not a match under "
                "StructureMatcher (different framework or ordering)."
            )
    except Exception as exc:
        print(f"  RMS displacement: could not compute ({exc})")
    print("")

    return {
        "volume_change_pct": dvol,
        "rms": rms,
    }
