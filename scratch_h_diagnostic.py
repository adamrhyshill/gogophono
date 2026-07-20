"""One-off diagnostic for the missing-hydrogen / tidy-CIF feature.

Run in the project environment (the one with chmpy, openbabel and pymatgen):

    python scratch_h_diagnostic.py path/to/d-mannitol.cif

It confirms *why* Open Babel adds nothing to the packed crystal, and prints the
chmpy attribute/accessor names the tidy code relies on, so any guard failure can
be pinned exactly. Safe to delete afterwards.
"""

import sys
import tempfile
import os

import numpy as np
from openbabel import pybel
import chmpy
from pymatgen.core import Structure

cif = sys.argv[1]

print("=== 1. Open Babel on the PACKED crystal (what the old code did) ===")
mol = next(pybel.readfile("cif", cif))
before = mol.OBMol.NumAtoms()
mol.OBMol.AddHydrogens()
print(f"atoms before={before}, after AddHydrogens={mol.OBMol.NumAtoms()} "
      f"(added {mol.OBMol.NumAtoms() - before})  <- expect ~0, the bug")

print("\n=== 2. pymatgen reference ===")
ref = Structure.from_file(cif)
print("cell abc:", np.round(ref.lattice.abc, 4))
print("heavy atoms in CIF:", sum(1 for s in ref if s.specie.symbol != "H"))

print("\n=== 3. chmpy unit-cell matrix candidates ===")
crystal = chmpy.Crystal.from_cif_file(cif)
for obj_name, obj in (("crystal.unit_cell", getattr(crystal, "unit_cell", None)),
                      ("crystal", crystal)):
    if obj is None:
        continue
    for attr in ("direct", "direct_matrix", "lattice", "cell", "matrix"):
        v = getattr(obj, attr, None)
        if v is None:
            continue
        try:
            m = np.array(v, dtype=float).reshape(3, 3)
            print(f"{obj_name}.{attr}: row-lengths={np.round(np.linalg.norm(m, axis=1), 4)}")
        except Exception as e:
            print(f"{obj_name}.{attr}: present but not 3x3 ({e})")

print("\n=== 4. chmpy molecule accessors ===")
for name in ("unit_cell_molecules", "symmetry_unique_molecules"):
    fn = getattr(crystal, name, None)
    if callable(fn):
        try:
            mols = list(fn())
            print(f"{name}(): {len(mols)} molecules, "
                  f"sizes={[len(m.elements) for m in mols]}")
        except Exception as e:
            print(f"{name}(): raised {e}")
    else:
        print(f"{name}: not present")
md = getattr(crystal, "molecule_dict", None)
if callable(md):
    flat = [m for g in md().values() for m in g]
    print(f"molecule_dict flattened: {len(flat)} molecules")

print("\n=== 5. Deficiency-based H addition on EVERY isolated molecule (the fix) ===")
print("(this mirrors what tidy_cifs does -- it processes all molecules, not just the first)")
VALENCE = {5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}
mols, src = ((list(crystal.unit_cell_molecules()), "unit_cell_molecules")
             if callable(getattr(crystal, "unit_cell_molecules", None))
             else ([m for g in md().values() for m in g], "molecule_dict"))
total_added = 0
per_mol = []
for i, m in enumerate(mols):
    fd, tmp = tempfile.mkstemp(suffix=".xyz")
    os.close(fd)
    m.to_xyz_file(tmp)
    ob = next(pybel.readfile("xyz", tmp))
    os.remove(tmp)
    b = ob.OBMol.NumAtoms()
    for atom in ob.atoms:
        oba = atom.OBAtom
        if oba.GetAtomicNum() == 1:
            continue
        deficiency = VALENCE.get(oba.GetAtomicNum(), 0) - oba.GetExplicitValence()
        oba.SetFormalCharge(0)
        oba.SetImplicitHCount(max(int(round(deficiency)), 0))
    ob.OBMol.AddHydrogens()
    a = ob.OBMol.NumAtoms()
    total_added += a - b
    per_mol.append(a - b)
    print(f"  molecule {i}: {b} -> {a} atoms (added {a - b})")
print(f"total added across {len(mols)} molecules ({src}): {total_added}")
if len(set(per_mol)) > 1:
    print("  !! identical-looking molecules got different H counts -> Open Babel "
          "bond-order perception is INCONSISTENT here; result is unreliable.")
