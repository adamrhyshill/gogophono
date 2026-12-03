"""K-mesh filtering for tetrahedron-method convergence runs.

VASP aborts an ISMEAR = -5 run whose mesh has fewer than four irreducible
k-points. Primitive fcc Si on a Gamma-centred 2x2x2 mesh has three (Gamma, X, L),
which killed its whole convergence job on the first test. These tests pin the
filter that skips such meshes, using the real spglib/ase (skipped without them).
"""

import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import spglib  # noqa: F401
    import ase.io  # noqa: F401

    HAVE_SYMMETRY = True
except Exception:
    HAVE_SYMMETRY = False

from gogophono.tools import vasp_parse as vp  # noqa: E402

SI_PRIMITIVE = """Si
1.0
0.0 2.7155 2.7155
2.7155 0.0 2.7155
2.7155 2.7155 0.0
Si
2
Direct
0.00 0.00 0.00
0.25 0.25 0.25
"""

STO_CUBIC = """SrTiO3
1.0
3.9127 0.0 0.0
0.0 3.9127 0.0
0.0 0.0 3.9127
Sr Ti O
1 1 3
Direct
0.0 0.0 0.0
0.5 0.5 0.5
0.5 0.0 0.5
0.5 0.5 0.0
0.0 0.5 0.5
"""


@unittest.skipUnless(HAVE_SYMMETRY, "needs spglib and ase")
class TetrahedronMeshFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _poscar(self, text):
        path = self.tmp / "POSCAR"
        path.write_text(text)
        return path

    def _incar(self, ismear):
        path = self.tmp / "INCAR"
        path.write_text(f"PREC = Accurate\n   ISMEAR =     {ismear}  \nSIGMA = 0.1\n")
        return path

    def _meshes(self, poscar):
        b_v, b_norm = vp.get_reciprocal_lattice_vectors_from_poscar(str(poscar))
        return vp.generate_kpoint_meshes(b_v, b_norm, 1.25, 0.10)

    def test_si_2x2x2_has_three_irreducible_points(self):
        poscar = self._poscar(SI_PRIMITIVE)
        self.assertEqual(vp.count_irreducible_kpoints(poscar, (2, 2, 2)), 3)

    def test_si_coarsest_mesh_dropped_under_tetrahedron(self):
        poscar = self._poscar(SI_PRIMITIVE)
        meshes = self._meshes(poscar)
        self.assertEqual(tuple(meshes[0][:3]), (2, 2, 2))

        kept, dropped = vp.drop_tetrahedron_unsafe_meshes(
            meshes, poscar, self._incar(-5)
        )
        self.assertEqual([tuple(m[:3]) for m in dropped], [(2, 2, 2)])
        self.assertEqual(tuple(kept[0][:3]), (3, 3, 3))

    def test_nothing_dropped_with_gaussian_smearing(self):
        poscar = self._poscar(SI_PRIMITIVE)
        meshes = self._meshes(poscar)
        kept, dropped = vp.drop_tetrahedron_unsafe_meshes(
            meshes, poscar, self._incar(0)
        )
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), len(meshes))

    def test_sto_2x2x2_is_kept(self):
        # four irreducible points (Gamma, X, M, R): exactly enough
        poscar = self._poscar(STO_CUBIC)
        meshes = self._meshes(poscar)
        kept, dropped = vp.drop_tetrahedron_unsafe_meshes(
            meshes, poscar, self._incar(-5)
        )
        self.assertEqual(dropped, [])
        self.assertEqual(tuple(kept[0][:3]), (2, 2, 2))

    def test_missing_incar_keeps_every_mesh(self):
        poscar = self._poscar(SI_PRIMITIVE)
        meshes = self._meshes(poscar)
        kept, dropped = vp.drop_tetrahedron_unsafe_meshes(
            meshes, poscar, self.tmp / "no_INCAR"
        )
        self.assertEqual((len(kept), dropped), (len(meshes), []))


if __name__ == "__main__":
    unittest.main()
