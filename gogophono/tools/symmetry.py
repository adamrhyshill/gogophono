"""Standardise input structures and keep track of their magnetic order.

Every structure is run through spglib (the symmetry library phonopy uses)
before its first calculation, so all later stages start from a symmetrised
cell in a standard setting. Which cell is used, and the magnetic order, come
from ``structure.yaml`` files (see :func:`structure_settings`) on top of the
program-wide defaults set here.

Collinear magnetic order is handled by giving every (element, moment) pair its
own atom type, so Fe up and Fe down count as different species. The
symmetrised cell can therefore never be smaller than the magnetic cell: for a
ferromagnet or a non-magnetic structure it is the ordinary crystallographic
cell, and for an antiferromagnet it is the cell that holds the magnetic order.

What was done is recorded in ``symmetry.yaml`` in the structure folder. Later
stages read the moments from it (:func:`stored_order`) to write MAGMOM, and to
pass the magnetic order to phonopy and phono3py
(:func:`phonopy_cell_args`). The cell as it was before standardisation is kept
as ``INPUT_CELL`` (VASP POSCAR format; the name avoids "POSCAR" so the
structure search does not treat it as a second structure).
"""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from fractions import Fraction
from itertools import product
from pathlib import Path
import math
import re
import warnings

import numpy as np
import yaml

from gogophono.io_menu.output import say

SETTINGS_NAME = "structure.yaml"
RECORD_NAME = "symmetry.yaml"
INPUT_CELL_NAME = "INPUT_CELL"

# Which cell a structure is standardised to.
VALID_CELLS = ("conventional", "primitive", "input")
CELL_NAMES = {
    "conventional": "standard conventional cell",
    "primitive": "standard primitive cell",
    "input": "input cell and setting, symmetrised in place",
}
SETTING_KEYS = ("cell", "symprec", "magmom", "k", "u", "setting")
# "standard": the International Tables standard setting, oriented as spglib
# idealises it (a along x, b in the xy plane). "input": the input's own
# setting, axis labels, origin and Cartesian frame, symmetrised in place.
VALID_SETTINGS = ("standard", "input")
# the largest multiple along each input axis tried when a magnetic cell is
# re-expressed as a supercell of the input cell (setting: input)
_INPUT_SUPERCELL_MAX = 4

# Hubbard U (eV, on the d states) applied automatically to oxides and fluorides
# of these elements: the Materials Project values (pymatgen MPRelaxSet), so
# results stay comparable with Materials Project data. Spelled out here rather
# than read from pymatgen so an upgrade cannot change a batch half-way.
MP_HUBBARD_U = {
    "Co": 3.32, "Cr": 3.7, "Fe": 5.3, "Mn": 3.9,
    "Mo": 4.38, "Ni": 6.2, "V": 3.25, "W": 6.2,
}
# anions whose compounds get MP_HUBBARD_U
HUBBARD_ANIONS = ("O", "F")
VALID_HUBBARD = ("auto", "off")

# Looser tolerances tried, in order, when the space group a CIF declares is not
# found at the chosen tolerance (rounded experimental coordinates). Only the
# declared group is accepted, so this cannot over-symmetrise past what the CIF
# itself states.
_RECOVERY_TOLERANCES = (0.01, 0.05, 0.1)
# spglib's tolerance for the already-symmetrised cells later stages read
# (matches phonopy's default)
_STAGE_SYMPREC = 1e-5
# how many folders above a POSCAR to look for its structure's symmetry.yaml
# (deepest: <structure>/qha_calcs/vol_NN/phonon/POSCAR)
_RECORD_SEARCH_DEPTH = 5

_RECORD_HEADER = (
    "# Written by gogophono when this structure was standardised. Do not edit:\n"
    "# change structure.yaml instead. Structures without a convergence test are\n"
    "# standardised again from INPUT_CELL when their settings change.\n"
)

_cell = "conventional"
_symprec = 1e-3
_hubbard = "auto"


class SymmetryError(ValueError):
    """A structure could not be standardised, or its settings are invalid."""


def set_cell(value):
    """Set the program-wide default cell (one of :data:`VALID_CELLS`)."""
    if value not in VALID_CELLS:
        raise ValueError(f"Unknown cell {value!r}. Expected one of {VALID_CELLS}.")
    global _cell
    _cell = value


def get_cell():
    return _cell


def set_symprec(value):
    """Set the program-wide default symmetry tolerance (Angstrom)."""
    value = float(value)
    if not value > 0:
        raise ValueError("The symmetry tolerance must be positive.")
    global _symprec
    _symprec = value


def get_symprec():
    return _symprec


def set_hubbard(value):
    """Set the program-wide +U default: "auto" (MP values for oxides and
    fluorides) or "off"."""
    if value not in VALID_HUBBARD:
        raise ValueError(f"Unknown +U setting {value!r}. Expected one of {VALID_HUBBARD}.")
    global _hubbard
    _hubbard = value


def get_hubbard():
    return _hubbard


# --- structure.yaml ---------------------------------------------------------


def _read_settings_file(path):
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SymmetryError(f"{path}: could not be read as YAML ({exc})") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SymmetryError(f"{path}: expected 'setting: value' lines")
    return data


def structure_settings(struct_dir):
    """The settings for the structure in ``struct_dir``.

    Starts from the program-wide defaults, then applies every ``structure.yaml``
    from the top of the filesystem down to ``struct_dir`` itself, so a nearer
    file overrides a farther one. In each file the top-level settings apply to
    every structure at or below that folder, and entries under ``structures:``
    apply to the structures whose folder name matches (shell-style patterns
    such as ``Fe*`` allowed; an exact name is applied after the patterns)::

        cell: conventional        # conventional | primitive | input
        symprec: 1.0e-3           # symmetry tolerance, Angstrom
        structures:
          NiO:
            magmom: {Ni: 2.0}     # moments per element (mu_B)
            k: [0.5, 0.5, 0.5]    # AFM propagation vector
          SrTiO3:
            magmom: off           # non-magnetic, whatever the composition

    Returns ``(settings, sources)``: the validated settings and, for each
    setting a file changed, where it came from. Raises :class:`SymmetryError`
    for a file or value that cannot be used.
    """
    struct_dir = Path(struct_dir).resolve()
    name = struct_dir.name
    folders = [struct_dir, *struct_dir.parents]
    files = [d / SETTINGS_NAME for d in reversed(folders) if (d / SETTINGS_NAME).is_file()]

    settings = {
        "cell": get_cell(), "symprec": get_symprec(), "magmom": None, "k": None,
        "u": get_hubbard(),
        "setting": "standard",
    }
    sources = {}
    for path in files:
        data = _read_settings_file(path)
        structures = data.pop("structures", None) or {}
        if not isinstance(structures, dict):
            raise SymmetryError(f"{path}: 'structures' must map names to settings")
        layers = [(data, str(path))]
        exact = None
        for pattern, entry in structures.items():
            where = f"{path} [{pattern}]"
            if str(pattern) == name:
                exact = (entry, where)
            elif fnmatchcase(name, str(pattern)):
                layers.append((entry, where))
        if exact:
            layers.append(exact)
        for entry, where in layers:
            if entry is None:
                continue
            if not isinstance(entry, dict):
                raise SymmetryError(f"{where}: expected 'setting: value' lines")
            unknown = sorted(set(entry) - set(SETTING_KEYS))
            if unknown:
                raise SymmetryError(
                    f"{where}: unknown setting(s) {', '.join(map(str, unknown))} "
                    f"(expected {', '.join(SETTING_KEYS)})"
                )
            settings.update(entry)
            sources.update({key: where for key in entry})
    return _validate(settings, sources), sources


def _validate(settings, sources):
    def where(key):
        return sources.get(key, "the program default")

    cell = str(settings["cell"]).strip().lower()
    if cell not in VALID_CELLS:
        raise SymmetryError(
            f"cell: {settings['cell']!r} in {where('cell')} - expected one of "
            f"{', '.join(VALID_CELLS)}"
        )
    setting = str(settings.get("setting", "standard")).strip().lower()
    if setting not in VALID_SETTINGS:
        raise SymmetryError(
            f"setting: {settings.get('setting')!r} in {where('setting')} - expected "
            f"one of {', '.join(VALID_SETTINGS)}"
        )
    # the input cell and the input setting are the same thing
    if cell == "input" or setting == "input":
        cell, setting = "input", "input"

    try:
        symprec = float(settings["symprec"])
    except (TypeError, ValueError):
        symprec = -1
    if not symprec > 0:
        raise SymmetryError(
            f"symprec: {settings['symprec']!r} in {where('symprec')} - expected a "
            "positive tolerance in Angstrom, e.g. 1.0e-3"
        )

    magmom = settings["magmom"]
    if magmom is False or (isinstance(magmom, str) and magmom.strip().lower() in ("off", "none")):
        magmom = "off"
    elif isinstance(magmom, dict):
        from pymatgen.core import Element

        checked = {}
        for element, value in magmom.items():
            if not Element.is_valid_symbol(str(element)):
                raise SymmetryError(
                    f"magmom: '{element}' in {where('magmom')} is not an element symbol"
                )
            checked[str(element)] = _number(value, f"magmom for {element}", where("magmom"))
        magmom = dict(sorted(checked.items()))
    elif isinstance(magmom, list):
        magmom = [_number(v, "magmom", where("magmom")) for v in magmom]
    elif magmom is not None:
        raise SymmetryError(
            f"magmom: {magmom!r} in {where('magmom')} - give moments per element "
            "({Fe: 5.0}), one per site in the input file's order, or off"
        )

    k = settings["k"]
    if k is not None:
        if not isinstance(k, list) or len(k) != 3:
            raise SymmetryError(
                f"k: {k!r} in {where('k')} - expected three numbers, e.g. [0.5, 0.5, 0.5]"
            )
        k = [_fraction(v, where("k")) for v in k]
        if not isinstance(magmom, dict):
            raise SymmetryError(
                f"k in {where('k')} needs magmom given per element (e.g. {{Ni: 2.0}}), "
                "which it modulates"
            )
    u = settings.get("u", "auto")
    if u is False or (isinstance(u, str) and u.strip().lower() in ("off", "none")):
        u = "off"
    elif isinstance(u, str) and u.strip().lower() == "auto":
        u = "auto"
    elif isinstance(u, dict):
        from pymatgen.core import Element

        checked = {}
        for element, value in u.items():
            if not Element.is_valid_symbol(str(element)):
                raise SymmetryError(f"u: '{element}' in {where('u')} is not an element symbol")
            checked[str(element)] = _number(value, f"u for {element}", where("u"))
        u = dict(sorted(checked.items()))
    else:
        raise SymmetryError(
            f"u: {u!r} in {where('u')} - expected auto, off, or values per element "
            "in eV (e.g. {Fe: 5.3})"
        )
    return {
        "cell": cell, "symprec": symprec, "magmom": magmom, "k": k, "u": u,
        "setting": setting,
    }


def _number(value, what, where):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SymmetryError(f"{what}: {value!r} in {where} is not a number") from None
    if not math.isfinite(number):
        raise SymmetryError(f"{what}: {value!r} in {where} is not a finite number")
    return number


def _fraction(value, where):
    try:
        # strings allow exact thirds etc: k: ["1/3", 0, 0]
        number = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        raise SymmetryError(f"k: {value!r} in {where} is not a number") from None
    return number


# --- symmetry helpers -------------------------------------------------------


def _spglib():
    import spglib

    return spglib


def _dataset(cell, symprec):
    spglib = _spglib()
    with warnings.catch_warnings():
        # spglib 2.x warns about its legacy error handling on every call
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return spglib.get_symmetry_dataset(cell, symprec=symprec)
        except Exception:
            return None


def _space_group(cell, symprec):
    """``(symbol, number)`` for an spglib cell, or None."""
    data = _dataset(cell, symprec)
    if data is None:
        return None
    return data.international, int(data.number)


def _typed_cell(lattice, frac, numbers, moments):
    """An spglib cell where each (element, moment) pair is its own type.

    Returns ``(cell, key_of_type)``; ``key_of_type`` maps each type back to its
    ``(Z, moment)``.
    """
    if moments is None:
        moments = [0.0] * len(numbers)
    keys = [(int(z), round(float(m), 4)) for z, m in zip(numbers, moments)]
    types = {key: i + 1 for i, key in enumerate(dict.fromkeys(keys))}
    cell = (
        np.array(lattice, dtype=float),
        np.array(frac, dtype=float),
        [types[key] for key in keys],
    )
    return cell, {t: key for key, t in types.items()}


def breaks_symmetry(species, moments):
    """True when some element carries more than one moment (e.g. AFM order)."""
    if not moments:
        return False
    seen = {}
    for element, moment in zip(species, moments):
        seen.setdefault(element, set()).add(round(float(moment), 4))
    return any(len(values) > 1 for values in seen.values())


def _source_moments(structure):
    """Collinear per-site moments a structure carries (a magCIF), or None.

    Non-collinear moments are projected onto the direction of the largest one,
    with a warning: only collinear order is supported.
    """
    raw = structure.site_properties.get("magmom")
    if raw is None:
        return None
    vectors = []
    for moment in raw:
        moment = getattr(moment, "global_moment", moment)
        vector = np.ravel(np.array(moment, dtype=float))
        vectors.append(vector if vector.size == 3 else np.array([0.0, 0.0, vector[0]]))
    vectors = np.array(vectors)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.any(norms > 1e-6):
        return None
    axis = vectors[int(np.argmax(norms))] / norms.max()
    values = vectors @ axis
    off_axis = np.linalg.norm(vectors - np.outer(values, axis), axis=1)
    if np.any(off_axis > 1e-3 * np.maximum(norms, 1.0)):
        print(
            "WARNING: the moments in this file are non-collinear. Only collinear "
            "order is supported, so each moment is projected onto the direction "
            "of the largest one."
        )
    return [round(float(v), 4) for v in values]


def declared_space_group(cif_path):
    """The space-group number a CIF declares, or None."""
    try:
        text = Path(cif_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    match = re.search(
        r"^\s*_(?:space_group_IT_number|space_group\.IT_number|"
        r"symmetry_Int_Tables_number)\s+['\"]?(\d+)",
        text,
        re.MULTILINE | re.IGNORECASE,
    )
    return int(match.group(1)) if match else None


# --- standardisation --------------------------------------------------------


@dataclass
class Standardised:
    """The result of :func:`standardise`."""

    structure: object  # pymatgen Structure, sorted by element
    rotation: object  # 3x3: Cartesian vector in the output frame = rotation @ input
    basis: object  # 3x3: output lattice vectors (rows) in terms of the input's
    magnetic: object  # True / False (switched off) / None (not given)
    moments: list  # per site of ``structure``, or None
    symprec: float  # the tolerance actually used
    input_group: tuple  # (symbol, number) of the input, spin-blind
    output_group: tuple  # (symbol, number) of the output, spin-blind
    magnetic_group: tuple  # (symbol, number) with the moments, or None
    magnetic_primitive_atoms: int  # atoms in the magnetic primitive cell, or None
    declared: int  # space-group number the CIF declares, or None
    note: str  # how the declared group was recovered, or why it was not


def _input_moments(structure, settings):
    """``(magnetic, moments)`` on the input sites before any k modulation."""
    magmom = settings["magmom"]
    if magmom == "off":
        return False, None
    if isinstance(magmom, list):
        if len(magmom) != len(structure):
            raise SymmetryError(
                f"magmom lists {len(magmom)} moments but the input has "
                f"{len(structure)} sites; give one per site, in the order of the "
                "input file (or give moments per element)"
            )
        return True, list(magmom)
    if isinstance(magmom, dict):
        return True, [magmom.get(site.specie.symbol, 0.0) for site in structure]
    moments = _source_moments(structure)
    return (True, moments) if moments is not None else (None, None)


def _modulate(structure, per_element, k, symprec):
    """The supercell holding the order of propagation vector ``k``.

    ``k`` is in the reciprocal basis of the standard conventional cell. Each
    magnetic site gets its element's moment with the sign of
    cos(2 pi k.(r - r0)), r0 being the first magnetic site, so
    k = (1/2, 1/2, 1/2) alternates the sign between neighbouring cells along
    all three axes.

    Returns ``(supercell, moments, dataset)``: the supercell is in the standard
    frame, and ``dataset`` is spglib's for the input (its setting change,
    origin shift and rotation lead back to the input's frame).
    """
    from pymatgen.core import Lattice, Structure

    data = _dataset(
        (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers),
        symprec,
    )
    if data is None:
        raise SymmetryError(f"spglib could not find the symmetry at {symprec:g} A")
    base = Structure(Lattice(data.std_lattice), list(data.std_types), data.std_positions)
    multipliers = [Fraction(v).limit_denominator(24).denominator for v in k]
    supercell = base.copy()
    supercell.make_supercell(multipliers)
    # positions in units of the conventional cell, measured from the first
    # magnetic site so that site is never on a node of the modulation
    r = supercell.frac_coords * np.array(multipliers)
    magnetic = [i for i, site in enumerate(supercell) if per_element.get(site.specie.symbol, 0.0)]
    if not magnetic:
        return supercell, [0.0] * len(supercell), data
    phases = 2 * math.pi * ((r - r[magnetic[0]]) @ np.array(k, dtype=float))
    # a site half-way along k (a face centre for k = [1/2, 0, 0]) falls on a
    # node; a pi/4 shift then gives the up-up-down-down order instead
    for shift in (0.0, math.pi / 4):
        factors = np.cos(phases + shift)
        if all(abs(factors[i]) > 0.1 for i in magnetic):
            break
    else:
        raise SymmetryError(
            f"k = {k} leaves some magnetic sites without a moment; choose a "
            "k with components such as 0, 1/2 or 1"
        )
    moments = []
    for site, factor in zip(supercell, factors):
        value = per_element.get(site.specie.symbol, 0.0) * float(np.sign(factor))
        moments.append(0.0 if abs(value) < 1e-6 else round(value, 4))
    return supercell, moments, data


def _std_rotation(lattice, frac, numbers, moments, symprec):
    """The Cartesian rotation spglib applies when it standardises this cell."""
    cell, _ = _typed_cell(lattice, frac, numbers, moments)
    data = _dataset(cell, symprec)
    return np.eye(3) if data is None else np.array(data.std_rotation_matrix, dtype=float)


def _to_input_frame(structure, data):
    """A structure in the standard frame, moved back onto the input's frame.

    Undoes the rotation and origin shift ``data`` (spglib's dataset for the
    input) describes, so the result overlays the input crystal.
    """
    from pymatgen.core import Lattice, Structure

    rotation = np.array(data.std_rotation_matrix, dtype=float)
    shift = np.array(data.origin_shift, dtype=float) @ np.array(data.std_lattice, dtype=float)
    lattice = structure.lattice.matrix @ rotation
    cart = (structure.cart_coords - shift) @ rotation
    return Structure(
        Lattice(lattice), structure.species, cart, coords_are_cartesian=True,
        site_properties=structure.site_properties,
    )


def _input_aligned(structure, input_lattice):
    """``structure`` as a supercell along the input's own axes, if one fits.

    Looks for the smallest multiples (n_a, n_b, n_c) of the input cell whose
    lattice contains the structure's; returns the structure re-expressed in
    that cell, or the structure unchanged when none fits within
    :data:`_INPUT_SUPERCELL_MAX`.
    """
    inverse = np.linalg.inv(structure.lattice.matrix)
    best = None
    for n in product(range(1, _INPUT_SUPERCELL_MAX + 1), repeat=3):
        matrix = np.diag(n) @ input_lattice @ inverse
        if np.allclose(matrix, np.round(matrix), atol=1e-3) and abs(np.linalg.det(matrix)) > 0.5:
            if best is None or np.prod(n) < np.prod(best[0]):
                best = (n, np.round(matrix).astype(int))
    if best is None:
        return structure
    supercell = structure.copy()
    supercell.make_supercell(best[1])
    return supercell


def _symmetrise_positions(lattice, frac, types, symprec):
    """Atom positions averaged over the cell's space-group operations.

    Every operation maps each atom onto a symmetry-equivalent one; averaging
    those images puts each atom exactly where the group says it belongs, so
    the cell then has its full symmetry at any tolerance. spglib's idealised
    cell fixes the lattice but leaves the positions as found.
    """
    frac = np.array(frac, dtype=float)
    types = np.array(types)
    data = _dataset((np.asarray(lattice), frac, list(types)), symprec)
    if data is None or len(data.rotations) <= 1:
        return frac
    lattice = np.asarray(lattice, dtype=float)
    total = np.zeros_like(frac)
    different = types[:, None] != types[None, :]
    for rotation, translation in zip(data.rotations, data.translations):
        mapped = frac @ np.asarray(rotation).T + np.asarray(translation)
        # delta[i, j]: from mapped atom i to atom j, nearest image
        delta = frac[None, :, :] - mapped[:, None, :]
        delta -= np.round(delta)
        distance = np.linalg.norm(delta @ lattice, axis=2)
        distance[different] = np.inf
        target = np.argmin(distance, axis=1)
        rows = np.arange(len(frac))
        # mapped atom i lands on atom target[i]: add its image next to it
        np.add.at(total, target, frac[target] - delta[rows, target])
    return total / len(data.rotations)


def _symmetrise_in_place(lattice, frac, numbers, moments, symprec):
    """Symmetrise a cell without changing its setting, origin, frame or atom order.

    spglib's idealised standard cell is mapped back through the cell's own
    setting change, origin shift and rotation, and each atom moves to its
    symmetrised position. Returns ``(lattice, frac, numbers, moments)``.
    """
    cell, _ = _typed_cell(lattice, frac, numbers, moments)
    data = _dataset(cell, symprec)
    if data is None:
        raise SymmetryError(
            f"spglib could not find the symmetry at a tolerance of {symprec:g} A"
        )
    to_std = np.array(data.transformation_matrix, dtype=float)
    rotation = np.array(data.std_rotation_matrix, dtype=float)
    std_lattice = np.array(data.std_lattice, dtype=float)
    new_lattice = to_std.T @ std_lattice @ rotation
    candidates = (np.array(data.std_positions) - np.array(data.origin_shift)) @ np.linalg.inv(to_std).T
    std_types = np.array(data.std_types)
    new_frac = np.array(frac, dtype=float).copy()
    for i, (position, kind) in enumerate(zip(frac, cell[2])):
        same = candidates[std_types == kind]
        delta = same - position
        delta -= np.round(delta)
        distance = np.linalg.norm(delta @ new_lattice, axis=1)
        best = int(np.argmin(distance))
        if distance[best] > max(10 * symprec, 0.05):
            raise SymmetryError(
                "could not map the symmetrised positions back onto the input "
                "cell; use the standard setting for this structure"
            )
        new_frac[i] = position + delta[best]
    return new_lattice, new_frac, list(numbers), moments


def _standard_cell(lattice, frac, numbers, moments, to_primitive, symprec):
    """spglib's standardised cell, keeping each (element, moment) distinct.

    Returns ``(lattice, frac, numbers, moments)`` (moments None when none were
    given), or raises :class:`SymmetryError`.
    """
    cell, key_of_type = _typed_cell(lattice, frac, numbers, moments)
    spglib = _spglib()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            result = spglib.standardize_cell(
                cell, to_primitive=to_primitive, no_idealize=False, symprec=symprec
            )
        except Exception:
            result = None
    if result is None:
        raise SymmetryError(
            f"spglib could not find the symmetry at a tolerance of {symprec:g} A "
            "(overlapping atoms, or a tolerance that is too large or too small). "
            "Fix the structure, or change symprec for it in structure.yaml"
        )
    new_lattice, new_frac, types = result
    out_numbers = [key_of_type[int(t)][0] for t in types]
    if moments is None:
        return new_lattice, new_frac, out_numbers
    return new_lattice, new_frac, out_numbers, [key_of_type[int(t)][1] for t in types]


def standardise(structure, settings, declared=None):
    """Standardise a pymatgen ``structure`` under ``settings``.

    ``settings`` is the validated dict from :func:`structure_settings`;
    ``declared`` is the space-group number the source file states, if any.
    Returns a :class:`Standardised`. Raises :class:`SymmetryError` when the
    structure cannot be standardised.
    """
    from pymatgen.core import Lattice, Structure

    if not structure.is_ordered:
        raise SymmetryError(
            "the structure has partially occupied sites; resolve the disorder "
            "(choose one ordered configuration) before setting it up"
        )
    cell = settings["cell"]
    symprec = settings["symprec"]

    # find the tolerance: the chosen one, or a looser one that recovers the
    # space group the file declares (rounded experimental coordinates)
    blind = (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers)
    input_group = _space_group(blind, symprec)
    if input_group is None:
        raise SymmetryError(
            f"spglib could not find the symmetry at a tolerance of {symprec:g} A"
        )
    note = ""
    if declared and declared != 1 and input_group[1] != declared:
        for looser in (t for t in _RECOVERY_TOLERANCES if t > symprec):
            group = _space_group(blind, looser)
            if group and group[1] == declared:
                note = (
                    f"found {input_group[0]} ({input_group[1]}) at {symprec:g} A; "
                    f"the file's space group {group[0]} ({declared}) was recovered "
                    f"at {looser:g} A, which was used"
                )
                symprec, input_group = looser, group
                break
        else:
            note = (
                f"the file declares space group {declared} but {input_group[0]} "
                f"({input_group[1]}) was found, also at tolerances up to "
                f"{_RECOVERY_TOLERANCES[-1]:g} A - check the structure"
            )

    magnetic, moments = _input_moments(structure, settings)
    source = structure
    pre_rotation = np.eye(3)
    if settings["k"] is not None:
        source, moments, base = _modulate(
            structure, settings["magmom"], settings["k"], symprec
        )
        pre_rotation = np.array(base.std_rotation_matrix, dtype=float)
        if settings["setting"] == "input":
            # back onto the input's frame, along its own axes where possible
            source.add_site_property("magmom", moments)
            source = _input_aligned(_to_input_frame(source, base), structure.lattice.matrix)
            moments = list(source.site_properties["magmom"])
            source.remove_site_property("magmom")

    lattice, frac, numbers = source.lattice.matrix, source.frac_coords, source.atomic_numbers
    if settings["setting"] == "input":
        out = _symmetrise_in_place(lattice, frac, numbers, moments, symprec)
        rotation = np.eye(3)
    else:
        out = _standard_cell(lattice, frac, numbers, moments, cell == "primitive", symprec)
        rotation = _std_rotation(lattice, frac, numbers, moments, symprec) @ pre_rotation
    out_lattice, out_frac, out_numbers = out[:3]
    out_moments = out[3] if len(out) > 3 else None
    # exact positions for the group found (with the moments as part of it)
    typed, _ = _typed_cell(out_lattice, out_frac, out_numbers, out_moments)
    out_frac = _symmetrise_positions(out_lattice, out_frac, typed[2], symprec)

    # group the sites by element (VASP needs one block per element), in the
    # input's element order; within an element, spin up before spin down
    order_of = {z: i for i, z in enumerate(dict.fromkeys(structure.atomic_numbers))}
    index = sorted(
        range(len(out_numbers)),
        key=lambda i: (
            order_of.get(out_numbers[i], len(order_of) + out_numbers[i]),
            -(out_moments[i] if out_moments is not None else 0.0),
        ),
    )
    result = Structure(
        Lattice(out_lattice),
        [out_numbers[i] for i in index],
        [np.mod(out_frac[i], 1.0) for i in index],
    )
    if out_moments is not None:
        out_moments = [float(out_moments[i]) for i in index]

    species = [site.specie.symbol for site in result]
    blind_out = (result.lattice.matrix, result.frac_coords, result.atomic_numbers)
    output_group = _space_group(blind_out, symprec) or input_group
    magnetic_group = None
    magnetic_primitive_atoms = None
    if out_moments is not None and breaks_symmetry(species, out_moments):
        typed, _ = _typed_cell(*blind_out, out_moments)
        magnetic_group = _space_group(typed, symprec)
        primitive = _standard_cell(*blind_out, out_moments, True, symprec)
        magnetic_primitive_atoms = len(primitive[2])

    # how the result relates to the input: calc = rotation . input (Cartesian),
    # and each output lattice vector in terms of the input's (rows)
    basis = np.asarray(out_lattice) @ np.linalg.inv(structure.lattice.matrix @ rotation.T)
    return Standardised(
        structure=result,
        rotation=rotation,
        basis=basis,
        magnetic=magnetic,
        moments=out_moments,
        symprec=symprec,
        input_group=input_group,
        output_group=output_group,
        magnetic_group=magnetic_group,
        magnetic_primitive_atoms=magnetic_primitive_atoms,
        declared=declared,
        note=note,
    )


# --- preparing a structure folder -------------------------------------------


def _read_record(path):
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def _write_poscar(structure, path, comment):
    from pymatgen.io.vasp import Poscar

    Poscar(structure, comment=comment).write_file(str(path))


def _read_structure(path):
    from pymatgen.core import Structure

    path = Path(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if path.name == INPUT_CELL_NAME or "POSCAR" in path.name or "CONTCAR" in path.name:
                from pymatgen.io.vasp import Poscar

                return Poscar.from_file(str(path), check_for_potcar=False).structure
            return Structure.from_file(str(path))
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        raise SymmetryError(f"{path} could not be read ({reason})") from None


def _magnetic_elements(species):
    from gogophono.tools.vasp_parse import magnetic_elements

    return sorted({s for s in species if s in magnetic_elements})


def hubbard_values(elements, setting):
    """The +U values (eV) for a structure with ``elements``, or None.

    ``setting`` is "auto" (:data:`MP_HUBBARD_U` when the structure contains O
    or F), "off", or explicit values per element (only those present count).
    """
    elements = set(elements)
    if setting == "off":
        return None
    if isinstance(setting, dict):
        values = {e: u for e, u in setting.items() if e in elements and u}
    elif elements & set(HUBBARD_ANIONS):
        values = {e: u for e, u in MP_HUBBARD_U.items() if e in elements}
    else:
        values = {}
    return dict(sorted(values.items())) or None


def _effective_settings(settings, sources, old):
    """``settings`` with a magnetic screen's result filled in.

    The order a screen found (see :mod:`gogophono.convergence.magnetic_screen`)
    stands in for a magmom nobody gave; an order given in structure.yaml always
    wins.
    """
    screened = (old or {}).get("screened")
    if not screened or settings["magmom"] is not None:
        return settings
    merged = dict(settings, magmom=screened.get("magmom"), k=screened.get("k"))
    where = {"magmom": "the magnetic screen", "k": "the magnetic screen"}
    return _validate(merged, dict(sources, **where))


def prepare_structure(poscar_path, structure=None, source=None):
    """Standardise the structure that ``poscar_path`` holds (or will hold).

    ``structure`` is a freshly read pymatgen Structure (a converted CIF, which
    may carry magnetic moments) and ``source`` the file it came from; without
    them the cell is read from ``INPUT_CELL`` beside the POSCAR (a structure
    standardised before) or from the POSCAR itself.

    Writes the standardised ``POSCAR``, keeps the input cell as ``INPUT_CELL``
    and records the result in ``symmetry.yaml``. A structure whose
    ``symmetry.yaml`` already matches its current settings is left alone, so
    this can be called at every pass. Returns ``(record, changed)``. Raises
    :class:`SymmetryError` when the structure cannot be standardised.
    """
    poscar_path = Path(poscar_path)
    folder = poscar_path.parent
    record_path = folder / RECORD_NAME
    input_cell = folder / INPUT_CELL_NAME
    settings, sources = structure_settings(folder)

    old = _read_record(record_path) if record_path.is_file() else None
    # a freshly converted file starts over; a re-run keeps the screen's result
    fresh = structure is not None
    if not fresh:
        settings = _effective_settings(settings, sources, old)
    if structure is None and old and old.get("settings") == settings and poscar_path.is_file():
        return old, False

    input_moments = None
    declared = None
    from_poscar = False
    if structure is not None:
        declared = declared_space_group(source) if source else None
        source_name = Path(source).name if source else poscar_path.name
        input_moments = _source_moments(structure)
    elif input_cell.is_file():
        structure = _read_structure(input_cell)
        source_name = (old or {}).get("input", {}).get("source", INPUT_CELL_NAME)
        declared = (old or {}).get("input", {}).get("declared")
        input_moments = (old or {}).get("input_magmom")
        if input_moments and len(input_moments) == len(structure):
            structure.add_site_property("magmom", input_moments)
    elif poscar_path.is_file():
        structure = _read_structure(poscar_path)
        source_name = poscar_path.name
        from_poscar = True
    else:
        raise SymmetryError(f"no structure found for {poscar_path}")

    result = standardise(structure, settings, declared=declared)

    if not input_cell.is_file():
        if from_poscar:
            # a POSCAR given as it is: keep the file exactly as it was
            input_cell.write_bytes(poscar_path.read_bytes())
        else:
            plain = structure.copy()
            for prop in list(plain.site_properties):
                plain.remove_site_property(prop)
            _write_poscar(
                plain, input_cell, f"{plain.composition.reduced_formula} input cell"
            )

    species = [site.specie.symbol for site in result.structure]
    group = result.magnetic_group or result.output_group
    _write_poscar(
        result.structure,
        poscar_path,
        f"{result.structure.composition.reduced_formula} {group[0]} "
        f"({settings['cell']} cell, symprec {result.symprec:g})",
    )

    record = {
        "settings": settings,
        "settings_from": dict(sorted(sources.items())) or None,
        "symprec_used": result.symprec,
        "input": {
            "source": source_name,
            "atoms": len(structure),
            "space_group": result.input_group[0],
            "number": result.input_group[1],
            "declared": result.declared,
        },
        "output": {
            "setting": settings["setting"],
            "cell": settings["cell"],
            "atoms": len(result.structure),
            "space_group": result.output_group[0],
            "number": result.output_group[1],
        },
        # Cartesian vectors in the calculation frame = rotation . input frame;
        # output lattice vectors (rows) in terms of the input's. Used to report
        # tensors in the input's axes (gogophono.tools.tensor_frames)
        "frame": {
            "rotation_from_input": np.round(result.rotation, 10).tolist(),
            "basis_from_input": np.round(result.basis, 6).tolist(),
        },
        "note": result.note or None,
        "magnetic": result.magnetic,
        "magnetic_space_group": (
            {"symbol": result.magnetic_group[0], "number": result.magnetic_group[1]}
            if result.magnetic_group else None
        ),
        "magnetic_primitive_atoms": result.magnetic_primitive_atoms,
        "magnetic_elements": _magnetic_elements(species) or None,
        "species": species,
        "magmom": result.moments,
        "input_magmom": input_moments,
        "hubbard_u": hubbard_values(species, settings["u"]),
        # a magnetic screen's result, kept across re-standardisation
        "screened": None if fresh else (old or {}).get("screened"),
    }
    write_record(folder, record)
    _report(folder.name, record)
    return record, True


def _report(name, record):
    """One line per structure; a second when something needs a look."""
    inp, out = record["input"], record["output"]
    line = (
        f"{name}: {inp['space_group']} ({inp['number']}), "
        f"{inp['atoms']} -> {out['atoms']} atoms, {out['cell']} cell"
    )
    if record["magnetic_space_group"]:
        mag = record["magnetic_space_group"]
        line += f"; magnetic order {mag['symbol']} ({mag['number']})"
        if record["magnetic_primitive_atoms"] and record["magnetic_primitive_atoms"] < out["atoms"]:
            line += (
                f", magnetic primitive cell {record['magnetic_primitive_atoms']} atoms"
                " (cell: primitive)"
            )
    elif record["magnetic"] is True:
        line += "; ferromagnetic"
    elif record["magnetic"] is False:
        line += "; non-magnetic"
    if record.get("hubbard_u"):
        line += "; +U " + ", ".join(f"{e} {u:g}" for e, u in record["hubbard_u"].items())
    if record["note"]:
        print(line)
        print(f"  NOTE: {record['note']}")
    else:
        say(line)


def needs_magnetic_order(record):
    """True when the structure has magnetic elements but no order was given."""
    return bool(record and record.get("magnetic") is None and record.get("magnetic_elements"))


# --- reading the stored order in later stages ------------------------------


@dataclass
class MagneticOrder:
    """The magnetic order stored for a POSCAR's structure."""

    magnetic: object  # True / False / None (not given: use the heuristic)
    moments: list  # per site of the POSCAR, or None
    species: list  # per site of the POSCAR

    @property
    def breaks_symmetry(self):
        return bool(self.magnetic) and breaks_symmetry(self.species, self.moments)


def _poscar_species(poscar_path):
    """The per-site element list of a VASP 5 POSCAR, or None."""
    try:
        with open(poscar_path, "r", encoding="utf-8") as handle:
            lines = [handle.readline() for _ in range(7)]
        symbols = lines[5].split()
        counts = [int(n) for n in lines[6].split()]
    except (OSError, ValueError, IndexError):
        return None
    if not symbols or symbols[0][0].isdigit() or len(symbols) != len(counts):
        return None
    species = []
    for symbol, count in zip(symbols, counts):
        # POTCAR-style labels (Fe_pv, Sn_d/abc123) name the element first
        species += [symbol.split("_")[0].split("/")[0]] * count
    return species


def stored_record(poscar_path):
    """The ``symmetry.yaml`` record of the structure ``poscar_path`` belongs to.

    Looks in the POSCAR's folder and the folders above it (a stage's POSCAR
    lives inside its structure folder). Returns None when there is none.
    """
    poscar_path = Path(poscar_path).resolve()
    for depth, folder in enumerate(poscar_path.parents):
        if depth >= _RECORD_SEARCH_DEPTH:
            break
        record_path = folder / RECORD_NAME
        if record_path.is_file():
            return _read_record(record_path)
    return None


def write_record(struct_dir, record):
    """Write ``record`` as the structure's ``symmetry.yaml``."""
    with open(Path(struct_dir) / RECORD_NAME, "w", encoding="utf-8") as handle:
        handle.write(_RECORD_HEADER)
        yaml.safe_dump(record, handle, sort_keys=False, default_flow_style=None)


def read_record(struct_dir):
    """The ``symmetry.yaml`` record in ``struct_dir``, or None."""
    path = Path(struct_dir) / RECORD_NAME
    return _read_record(path) if path.is_file() else None


def stored_order(poscar_path):
    """The stored magnetic order for the cell in ``poscar_path``, or None.

    Looks for ``symmetry.yaml`` in the POSCAR's folder and the folders above it
    (a stage's POSCAR lives inside its structure folder). The stored moments
    apply only when the POSCAR has the same atoms in the same order as the
    standardised structure, which every stage built on it keeps (a relaxation
    or a strained QHA volume); for any other cell None is returned.
    """
    record = stored_record(poscar_path)
    if not record:
        return None
    species = _poscar_species(poscar_path)
    if species is None or species != record.get("species"):
        return None
    moments = record.get("magmom")
    if moments is not None and len(moments) != len(species):
        return None
    return MagneticOrder(record.get("magnetic"), moments, species)


def map_moments_to_supercell(unit_poscar, supercell_poscar, tolerance=0.3):
    """Per-site moments for a (displaced) supercell of ``unit_poscar``.

    Each supercell atom is matched to the unit-cell atom it is a periodic image
    of (within ``tolerance`` Angstrom, so displaced atoms still match), which
    does not depend on how the supercell orders its atoms. Returns None when
    the unit cell has no stored moments or an atom cannot be matched.
    """
    order = stored_order(unit_poscar)
    if not order or not order.magnetic or order.moments is None:
        return None
    from ase.io import read

    try:
        unit = read(str(unit_poscar), format="vasp")
        supercell = read(str(supercell_poscar), format="vasp")
    except Exception:
        return None
    lattice = unit.cell.array
    unit_frac = unit.get_scaled_positions()
    unit_symbols = np.array(unit.get_chemical_symbols())
    frac = supercell.get_positions() @ np.linalg.inv(lattice)
    moments = []
    for position, symbol in zip(frac, supercell.get_chemical_symbols()):
        delta = unit_frac - position
        delta -= np.round(delta)
        distance = np.linalg.norm(delta @ lattice, axis=1)
        distance[unit_symbols != symbol] = np.inf
        best = int(np.argmin(distance))
        if distance[best] > tolerance:
            return None
        moments.append(order.moments[best])
    return moments


def _primitive_matrix(poscar_path, moments):
    """phonopy's primitive matrix for the cell, keeping up and down spins apart."""
    try:
        from ase.io import read
        from phonopy.structure.atoms import PhonopyAtoms
        from phonopy.structure.cells import guess_primitive_matrix
    except ImportError:
        return None
    atoms = read(str(poscar_path), format="vasp")
    cell, _ = _typed_cell(
        atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers, moments
    )
    # each (element, moment) type stands in as a distinct element
    typed = PhonopyAtoms(numbers=cell[2], cell=cell[0], scaled_positions=cell[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matrix = guess_primitive_matrix(typed, symprec=_STAGE_SYMPREC)
    # clear floating-point noise (-5.6e-17) and negative zeros
    return np.round(matrix, 10) + 0.0


def phonopy_cell_args(poscar_path):
    """The primitive-axis (and magnetic) arguments for phonopy / phono3py.

    ``--pa=auto`` unless the stored magnetic order lowers the symmetry (an
    antiferromagnet). Then the primitive matrix is worked out here with up and
    down spins kept apart, so phonopy cannot pick a primitive cell that merges
    them, whatever its version, and the moments are passed with ``--magmom`` so
    the displacements use the magnetic symmetry.
    """
    order = stored_order(poscar_path)
    if not order or not order.breaks_symmetry:
        return ["--pa=auto"]
    matrix = _primitive_matrix(poscar_path, order.moments)
    args = []
    if matrix is None:
        args.append("--pa=auto")
    else:
        args.append("--pa=" + " ".join(f"{v:.12g}" for v in np.ravel(matrix)))
    args.append("--magmom=" + " ".join(f"{m:g}" for m in order.moments))
    return args


def typed_numbers(poscar_path, numbers):
    """``numbers`` with up and down spins of an element told apart, if stored."""
    order = stored_order(poscar_path)
    if not order or not order.breaks_symmetry:
        return list(numbers)
    cell, _ = _typed_cell(np.eye(3), np.zeros((len(numbers), 3)), numbers, order.moments)
    return list(cell[2])
