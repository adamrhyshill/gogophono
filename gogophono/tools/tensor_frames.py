"""Report tensors in the IEEE frame and in the input's own axes.

Every calculation runs in the frame of the standardised cell (spglib's
idealised orientation: a along x, b in the xy plane). Scalars do not depend on
that, and every stage of a structure shares the frame, so the tensors are
consistent with each other. To read or compare them, though, they are also
written in two more frames:

* ``ieee`` - the IEEE 176 / Materials Project convention for the crystal's
  standard conventional cell (pymatgen's ``Tensor.get_ieee_rotation``), the
  frame published elastic, piezoelectric and dielectric tensors use. For a
  magnetic supercell it refers to the axes of the crystal itself.
* ``input`` - the Cartesian frame of the input file (``INPUT_CELL``): exactly
  the frame of a POSCAR or .vasp input; for a CIF, pymatgen's frame for its
  lattice (c along z, a in the xz plane), so for orthogonal lattices x, y, z
  run along the CIF's own a, b, c - in its setting, before any relabelling to
  the standard setting.

A rank-2 tensor T (calc frame) becomes R T R^T in a frame related by rotation
R. Voigt-ordered tensors use phono3py's component order: xx, yy, zz, yz, xz,
xy.
"""

import json
import warnings
from pathlib import Path

import numpy as np

from gogophono.tools import symmetry

FRAMES = ("ieee", "input")
FRAME_NOTES = {
    "calc": "the calculation frame: the standardised cell as computed",
    "ieee": "IEEE 176 / Materials Project convention for the crystal's standard "
            "conventional cell",
    "input": "the Cartesian frame of the input file (INPUT_CELL); for a CIF, "
             "pymatgen's frame for its lattice (c along z, a in the xz plane)",
}
FRAMES_RECORD = "tensor_frames.json"

# phono3py's order of the six independent components
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def voigt_to_matrix(values):
    """A symmetric 3x3 matrix from (xx, yy, zz, yz, xz, xy)."""
    matrix = np.zeros((3, 3))
    for value, (i, j) in zip(values, VOIGT):
        matrix[i, j] = matrix[j, i] = value
    return matrix


def matrix_to_voigt(matrix):
    return [float(matrix[i, j]) for i, j in VOIGT]


def rotate(tensor, rotation):
    """A rank-2 tensor in the frame ``rotation`` maps the calc frame onto."""
    rotation = np.asarray(rotation, dtype=float)
    return rotation @ np.asarray(tensor, dtype=float) @ rotation.T


def _ieee_rotation(poscar_path):
    from pymatgen.core.tensors import Tensor
    from pymatgen.io.vasp import Poscar

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = Poscar.from_file(str(poscar_path), check_for_potcar=False).structure
        return np.array(Tensor.get_ieee_rotation(structure), dtype=float)


def _input_rotation(poscar_path):
    """calc -> input rotation, or None when it is not known for this cell.

    Known when the POSCAR is the structure's standardised cell (or one built
    from it with the same atoms, such as POSCAR.Opt): its record holds the
    rotation from the input frame.
    """
    record = symmetry.stored_record(poscar_path)
    if not record or not (record.get("frame") or {}).get("rotation_from_input"):
        return None
    if symmetry._poscar_species(poscar_path) != record.get("species"):
        return None
    to_calc = np.array(record["frame"]["rotation_from_input"], dtype=float)
    return to_calc.T


def rotations(poscar_path):
    """``{frame: rotation}`` from the calc frame of ``poscar_path``'s cell.

    A frame that cannot be worked out (no record for ``input``; a structure
    pymatgen cannot analyse for ``ieee``) is left out.
    """
    found = {}
    try:
        found["ieee"] = _ieee_rotation(poscar_path)
    except Exception:
        pass
    rotation = _input_rotation(poscar_path)
    if rotation is not None:
        found["input"] = rotation
    return found


def write_frames_record(folder, poscar_path, found=None):
    """Write ``tensor_frames.json`` in ``folder``: what each frame is, and its rotation."""
    found = rotations(poscar_path) if found is None else found
    record = {
        "calc": {"description": FRAME_NOTES["calc"], "rotation": np.eye(3).tolist()},
    }
    for frame, rotation in found.items():
        record[frame] = {
            "description": FRAME_NOTES[frame],
            "rotation_from_calc": np.round(rotation, 10).tolist(),
        }
    path = Path(folder) / FRAMES_RECORD
    path.write_text(json.dumps(record, indent=2))
    return path


def frame_path(path, frame):
    """``kappa.csv`` -> ``kappa_ieee.csv``."""
    path = Path(path)
    return path.with_name(f"{path.stem}_{frame}{path.suffix}")


def write_voigt_csv_frames(csv_path, poscar_path, columns):
    """Copies of a CSV with Voigt tensor columns, rotated into each frame.

    ``columns`` names the six columns (in xx, yy, zz, yz, xz, xy order); other
    columns are copied unchanged. Writes ``<stem>_<frame>.csv`` beside the
    CSV and ``tensor_frames.json``; returns the paths written.
    """
    import pandas as pd

    found = rotations(poscar_path)
    if not found:
        return []
    table = pd.read_csv(csv_path)
    values = table[list(columns)].to_numpy(dtype=float)
    written = []
    for frame, rotation in found.items():
        rotated = table.copy()
        rotated[list(columns)] = [
            matrix_to_voigt(rotate(voigt_to_matrix(row), rotation)) for row in values
        ]
        out = frame_path(csv_path, frame)
        rotated.to_csv(out, index=False)
        written.append(out)
    write_frames_record(Path(csv_path).parent, poscar_path, found)
    return written


def rotate_elastic_voigt(voigt, rotation):
    """A 6x6 elastic tensor (GPa, standard Voigt xx yy zz yz xz xy) rotated.

    The rank-4 rotation is pymatgen's, which also handles the Voigt factors;
    a 3x6 piezoelectric or 3x3 dielectric tensor goes through :func:`rotate`.
    """
    from pymatgen.analysis.elasticity import ElasticTensor

    rotated = ElasticTensor.from_voigt(np.asarray(voigt, dtype=float)).rotate(
        np.asarray(rotation, dtype=float), tol=1e-3
    )
    return np.asarray(rotated.voigt, dtype=float)


def write_elastic_frames(csv_path, voigt, poscar_path):
    """Write a 6x6 elastic tensor (GPa, standard Voigt) in every frame.

    ``csv_path`` gets the calculation frame (one row per Voigt row, columns
    xx yy zz yz xz xy), and ``<stem>_<frame>.csv`` beside it each other frame
    that can be worked out, with ``tensor_frames.json``. Returns the paths
    written, the calculation-frame CSV first.
    """
    import csv

    labels = ["xx", "yy", "zz", "yz", "xz", "xy"]
    found = rotations(poscar_path)
    tables = {"calc": np.asarray(voigt, dtype=float)}
    for frame, rotation in found.items():
        try:
            tables[frame] = rotate_elastic_voigt(voigt, rotation)
        except Exception:
            continue
    written = []
    for frame, table in tables.items():
        out = Path(csv_path) if frame == "calc" else frame_path(csv_path, frame)
        with open(out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row", *labels])
            for label, row in zip(labels, table):
                writer.writerow([label, *np.round(row, 4)])
        written.append(out)
    if len(tables) > 1:
        write_frames_record(
            Path(csv_path).parent, poscar_path,
            {k: v for k, v in found.items() if k in tables},
        )
    return written


def parse_born_text(text):
    """``(factor_line, epsilon, born_charges)`` from the text of a BORN file.

    Read as phonopy reads it: line 1 is the unit-conversion factor line (or
    phonopy-vasp-born's ``# epsilon and Z* of atoms ...`` comment, which
    phonopy takes as "default factor"), line 2 the nine dielectric components,
    and every following line one atom's nine Born-charge components. Raises
    ValueError when the text does not have that shape, which is exactly when
    phonopy itself refuses the file.
    """
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) < 3:
        raise ValueError(
            f"{len(lines)} line(s); a BORN file needs the factor line, the "
            "dielectric tensor and at least one atom's Born charges"
        )
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        try:
            values = [float(v) for v in line.split()]
        except ValueError:
            values = []
        if len(values) != 9:
            raise ValueError(f"line {number} is not nine numbers: {line.strip()[:70]!r}")
        rows.append(np.array(values).reshape(3, 3))
    return lines[0], rows[0], rows[1:]


def read_born(born_path):
    """``(factor_line, epsilon, born_charges)`` from a phonopy BORN file."""
    return parse_born_text(Path(born_path).read_text())


def write_born_frames(born_path, poscar_path):
    """The dielectric tensor and Born charges of a BORN file in every frame.

    Writes ``born_tensors.csv`` beside the BORN file (one row per frame and
    quantity: epsilon_inf, then Z*_1, Z*_2, ... for phonopy's independent atoms,
    with the nine components xx ... zz) and ``tensor_frames.json``. The BORN
    file itself stays in the calculation frame, which is what phonopy reads.
    Returns the CSV path, or None.
    """
    import csv

    try:
        _, epsilon, charges = read_born(born_path)
    except (OSError, ValueError, IndexError):
        return None
    found = {"calc": np.eye(3), **rotations(poscar_path)}
    out = Path(born_path).with_name("born_tensors.csv")
    components = [f"{a}{b}" for a in "xyz" for b in "xyz"]
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "quantity", *components])
        for frame, rotation in found.items():
            writer.writerow(
                [frame, "epsilon_inf", *np.round(rotate(epsilon, rotation), 6).ravel()]
            )
            for n, charge in enumerate(charges, start=1):
                writer.writerow(
                    [frame, f"Z*_{n}", *np.round(rotate(charge, rotation), 6).ravel()]
                )
    write_frames_record(out.parent, poscar_path, {k: v for k, v in found.items() if k != "calc"})
    return out
