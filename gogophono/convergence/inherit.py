"""Reusing a parent structure's converged settings for a derived structure.

A structure written by following a soft mode (or any small distortion of an
already converged structure) has the same elements and pseudopotentials, so its
plane-wave cutoff is the parent's, and it needs the parent's k-point *spacing* -
not its mesh: a cell doubled along an axis needs half the k-points along it.
Running a fresh convergence sweep on the (often much larger) distorted cell
costs more than the optimisation it is for.

:func:`inherit_convergence` writes the derived structure a ``0_convergence_test``
that looks processed to the rest of the workflow - ``INCAR_CONV`` with the
parent's ENCUT, ``KPOINTS_CONV`` with the parent's spacing on the new cell,
``POSCAR`` and ``POTCAR`` - plus :data:`INHERITED_MARKER`, which says nothing
was converged for this cell and where the values came from. Batch optimisation
then picks the structure up directly, and the progress report shows the
convergence as inherited rather than complete.
"""

import json
import math
import shutil
from pathlib import Path

from gogophono.io_menu.file_validation import (
    find_opt_final,
    validate_conv_dir,
    validate_opt_dir,
)
from gogophono.tools import vasp_parse as vp

CONV_DIR_NAME = "0_convergence_test"
INHERITED_MARKER = "convergence_inherited.json"

# A new axis needs ceil(|b_new| / spacing) k-points; a ratio within this
# fraction above a whole number is rounded down, so a cell that relaxed a
# fraction of a percent smaller than the parent does not gain a k-point
# (8 -> 4.003 -> 4 rather than 5).
_ROUND_TOL = 0.02


def scale_kmesh(k_parent, b_parent, b_new, tol=_ROUND_TOL):
    """The parent's k-point spacing on a new cell.

    ``b_parent`` / ``b_new`` are the reciprocal-vector lengths of the two cells
    (any common convention). The spacing kept is the parent's finest axis, so no
    axis of the new mesh is coarser than any axis of the parent's.
    """
    spacing = min(b / k for b, k in zip(b_parent, k_parent))
    mesh = []
    for b in b_new:
        ratio = b / spacing
        mesh.append(max(1, math.ceil(ratio - tol * ratio)))
    return mesh


def inherited_from(conv_dir):
    """The inheritance record of a ``0_convergence_test``, or None."""
    marker = Path(conv_dir) / INHERITED_MARKER
    if not marker.is_file():
        return None
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"parent_structure": "?"}
    return record if isinstance(record, dict) else {"parent_structure": "?"}


def _species(poscar):
    """The element line of a VASP 5 POSCAR (line 6), as a list."""
    with open(poscar, encoding="utf-8") as handle:
        lines = handle.readlines()
    return lines[5].split() if len(lines) > 5 else []


def _parent_settings(parent_dir):
    """Where the parent's settings come from: its latest completed optimisation
    (what it actually ran with, including any user override), else its processed
    convergence test. Returns a dict, or None when the parent has neither."""
    parent_dir = Path(parent_dir)
    opt = find_opt_final(parent_dir)
    if validate_opt_dir(opt) and (opt / "KPOINTS").is_file() and (opt / "INCAR").is_file():
        return {
            "source": opt,
            "kpoints": opt / "KPOINTS",
            "incar": opt / "INCAR",
            "poscar": opt / "POSCAR.Opt",
            "potcar": opt / "POTCAR",
        }
    conv = parent_dir / CONV_DIR_NAME
    if validate_conv_dir(conv) and (conv / "POSCAR").is_file():
        return {
            "source": conv,
            "kpoints": conv / "KPOINTS_CONV",
            "incar": conv / "INCAR_CONV",
            "poscar": conv / "POSCAR",
            "potcar": conv / "POTCAR",
        }
    return None


def inherit_convergence(parent_dir, new_dir):
    """Give ``new_dir`` (holding a POSCAR) a ready ``0_convergence_test``
    built from ``parent_dir``'s settings; see the module docstring.

    Leaves an existing ``0_convergence_test`` alone. Returns the inheritance
    record, or None when nothing was written (the structure then goes through
    the usual convergence test).
    """
    parent_dir, new_dir = Path(parent_dir), Path(new_dir)
    conv_dir = new_dir / CONV_DIR_NAME
    if conv_dir.exists():
        print(f"  {conv_dir} already exists - convergence left as it is.")
        return inherited_from(conv_dir)

    settings = _parent_settings(parent_dir)
    if settings is None:
        print(
            f"  {parent_dir.name} has no completed optimisation or processed "
            "convergence test to inherit from - run the convergence test on "
            f"{new_dir.name} as usual."
        )
        return None

    try:
        k_parent = vp.parse_k_points(settings["kpoints"])
        encut = vp.parse_incar(settings["incar"])["ENCUT"]
        _, b_parent = vp.get_reciprocal_lattice_vectors_from_poscar(
            str(settings["poscar"])
        )
        _, b_new = vp.get_reciprocal_lattice_vectors_from_poscar(
            str(new_dir / "POSCAR")
        )
        if len(k_parent) != 3:
            raise ValueError(f"unexpected k-point line {k_parent}")
    except Exception as exc:
        print(
            f"  Could not read {parent_dir.name}'s settings from "
            f"{settings['source']} ({type(exc).__name__}: {exc}) - run the "
            "convergence test on "
            f"{new_dir.name} as usual."
        )
        return None
    k_new = scale_kmesh(k_parent, b_parent, b_new)

    conv_dir.mkdir(parents=True)
    try:
        shutil.copy(new_dir / "POSCAR", conv_dir / "POSCAR")
        # same elements in the same order -> the parent's POTCAR is the right one
        same_species = (
            settings["potcar"].is_file()
            and _species(settings["poscar"]) == _species(conv_dir / "POSCAR")
        )
        if same_species:
            shutil.copy(settings["potcar"], conv_dir / "POTCAR")
        elif not vp.create_potcar(conv_dir / "POSCAR"):
            raise RuntimeError("could not build a POTCAR for the new structure")
        vp.write_incar(conv_dir / "INCAR_CONV", encut, "INCAR_CONV", "conv")
        vp.write_k_points(conv_dir / "KPOINTS_CONV", k_new, "KPOINTS_CONV")
    except Exception as exc:
        # leave no half-built folder: the convergence test needs it absent
        shutil.rmtree(conv_dir, ignore_errors=True)
        print(
            f"  Could not set up inherited convergence for {new_dir.name} "
            f"({type(exc).__name__}: {exc}) - run its convergence test as usual."
        )
        return None

    record = {
        "parent_structure": parent_dir.name,
        "parent_path": str(parent_dir),
        "source": str(settings["source"]),
        "ENCUT": encut,
        "parent_kpoints": k_parent,
        "kpoints": k_new,
        "note": (
            "No convergence test was run for this structure: ENCUT and the "
            "k-point spacing are the parent's. Delete this folder to run a full "
            "convergence test instead (e.g. if the distortion changed the "
            "electronic character - a gap opening or closing - or the magnetic "
            "order)."
        ),
    }
    (conv_dir / INHERITED_MARKER).write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(
        f"  Convergence inherited from {parent_dir.name}: ENCUT {encut} eV, "
        f"k-mesh {'x'.join(map(str, k_parent))} -> {'x'.join(map(str, k_new))} "
        "(same spacing on the new cell). Ready for batch optimisation."
    )
    return record


def describe_inherited(record):
    """One-line status text for an inherited convergence."""
    parent = record.get("parent_structure", "?")
    parts = []
    if record.get("ENCUT") is not None:
        parts.append(f"ENCUT {record['ENCUT']} eV")
    if record.get("parent_kpoints") and record.get("kpoints"):
        parts.append(
            f"k-mesh {'x'.join(map(str, record['parent_kpoints']))} -> "
            f"{'x'.join(map(str, record['kpoints']))}"
        )
    detail = f": {', '.join(parts)}" if parts else ""
    return f"INHERITED from {parent} (no test run{detail})"
