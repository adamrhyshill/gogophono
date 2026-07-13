"""Recommend the operation mode ('mol' vs 'mat') from a structure's bonding.

The two operation modes select different INCAR defaults: ``"mol"`` for molecular
crystals (discrete molecules held together by van der Waals / hydrogen bonds) and
``"mat"`` for extended inorganic solids (an infinite ionic/covalent/metallic
network).

Composition alone cannot tell these apart -- carbon is a molecular anthracene
crystal *or* diamond; CO2 is molecular while SiO2 is extended. The reliable
signal is the *bonding dimensionality*: build the periodic bonding graph and ask
whether it decomposes into finite 0-D units (molecular crystal -> ``"mol"``) or
forms an infinite 1/2/3-D network (extended solid -> ``"mat"``).

This is done with a covalent-radius neighbour list (ASE) and a union-find over
the atoms that tracks each bond's periodic-image offset: if following bonds ever
returns to an atom in a *different* periodic image, the component is infinite and
the structure is extended. The rank of those periodic translation vectors gives
the dimensionality (1, 2 or 3) for the reported reason.
"""

from pathlib import Path

# Covalent-radius multiplier for the bonding cutoff. 1.2 comfortably captures
# ionic (e.g. Na-Cl) and metallic nearest-neighbour bonds while staying well
# inside the >=~1 Angstrom van der Waals gap between molecules, so it does not
# spuriously fuse discrete molecules into an "extended" network.
_BOND_MULT = 1.2


def recommend_mode(structure_path):
    """Recommend an operation mode for the structure at ``structure_path``.

    Accepts anything ASE can read (POSCAR, CONTCAR, CIF, ...). Returns a
    ``(mode, reason)`` tuple where ``mode`` is ``"mol"``, ``"mat"`` or ``None``
    when it could not be determined, and ``reason`` is a short human-readable
    explanation suitable for printing to the user.
    """
    try:
        import numpy as np
        from ase.io import read as ase_read
        from ase.neighborlist import natural_cutoffs, build_neighbor_list
    except Exception as exc:  # pragma: no cover - depends on the runtime env
        return None, f"structure analysis unavailable ({exc})"

    if not Path(structure_path).is_file():
        return None, f"structure file not found: {structure_path}"

    try:
        atoms = ase_read(str(structure_path))
    except Exception as exc:
        return None, f"could not read structure ({exc})"

    if len(atoms) == 0:
        return None, "structure contains no atoms"
    if not any(atoms.get_pbc()):
        return None, "structure is not periodic; cannot classify as mol/mat"

    # covalent-radius bonding cutoffs; skin=0 so only genuine bonds are counted
    cutoffs = natural_cutoffs(atoms, mult=_BOND_MULT)
    neighbour_list = build_neighbor_list(
        atoms, cutoffs, self_interaction=False, bothways=True, skin=0.0
    )

    n_atoms = len(atoms)
    # accumulated periodic-image offset of each atom relative to its component root
    offsets = [None] * n_atoms
    visited = [False] * n_atoms
    # lattice translations that map a bonded component onto itself (=> infinite)
    periodic_vectors = []

    for start in range(n_atoms):
        if visited[start]:
            continue
        offsets[start] = np.zeros(3, dtype=int)
        visited[start] = True
        stack = [start]
        while stack:
            i = stack.pop()
            neighbours, neighbour_offsets = neighbour_list.get_neighbors(i)
            for j, image_offset in zip(neighbours, neighbour_offsets):
                reached_offset = offsets[i] + image_offset
                if not visited[j]:
                    visited[j] = True
                    offsets[j] = reached_offset
                    stack.append(j)
                else:
                    # revisiting j: a mismatch means we looped back to the same
                    # atom in a different cell => a periodic (infinite) bond path
                    diff = reached_offset - offsets[j]
                    if diff.any():
                        periodic_vectors.append(diff)

    if not periodic_vectors:
        return "mol", (
            "atoms bond only into discrete, finite (0-D) units - a molecular "
            "crystal"
        )

    # dimensionality = number of independent periodic translation directions
    dimensionality = int(np.linalg.matrix_rank(np.array(periodic_vectors)))
    dimensionality = max(1, min(dimensionality, 3))
    return "mat", (
        f"atoms bond into an infinite {dimensionality}-D periodic network - an "
        "extended solid"
    )


def resolve_auto_mode(structure_path):
    """Refresh the effective operation mode from ``structure_path`` when the
    mode setting is ``"auto"``; otherwise leave the pinned mode untouched.

    This is the hook that makes auto-detection fire *whenever a calculation is
    submitted*: call it just before an INCAR is written, passing the structure
    that will actually be computed. When the setting is ``"auto"`` it detects the
    mode with :func:`recommend_mode` and records it via
    :func:`gogophono.io_menu.mode.set_struct_mode`, so the correct ``mol``/``mat``
    template is picked no matter which menu path led here (convergence,
    optimisation, displacements, force calcs, QHA, ...).

    Returns a ``(mode, note, changed)`` tuple: ``mode`` is the effective mode now
    in force ('mol'/'mat'); ``note`` is a short one-line message describing what
    was done (``None`` when the mode was pinned manually and nothing happened);
    ``changed`` is True when auto-detection moved the effective mode away from its
    previous value (the noteworthy case worth surfacing prominently). The caller
    decides whether/how to display ``note``.
    """
    # imported here to avoid a circular import (mode has no dependency on this
    # module, and this module is only needed once auto-detection is requested)
    from gogophono.io_menu import mode

    if not mode.is_auto():
        return mode.get_struct_mode(), None, False

    previous = mode.get_struct_mode()
    recommended, reason = recommend_mode(structure_path)
    if recommended is None:
        # could not classify - keep whatever effective mode we had, but say why
        note = (
            f"Mode auto-detect: {reason}. Using '{previous}' "
            f"({mode.MODE_NAMES[previous]}) INCAR defaults."
        )
        return previous, note, False

    mode.set_struct_mode(recommended)
    changed = recommended != previous
    switched = f" (switched from '{previous}')" if changed else ""
    note = (
        f"Mode auto-detect: {reason}. Using '{recommended}' "
        f"({mode.MODE_NAMES[recommended]}) INCAR defaults{switched}."
    )
    return recommended, note, changed
