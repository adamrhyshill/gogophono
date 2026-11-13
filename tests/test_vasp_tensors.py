"""Tests for reading VASP's tensors by meaning (gogophono.tensors.vasp_tensors).

The OUTCAR fragments below copy VASP's real layout (headings, labels, dashed
rules). The SrTiO3 numbers are from the reference run; the low-symmetry tables
are made up so that every off-diagonal shear entry is distinct - cubic SrTiO3
has three equal shear constants, which would hide a Voigt-order mistake.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from gogophono.tensors import vasp_tensors as vt

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "gogophono/examples/full_manual_example/phonopy_workflow/phonopy_workflow"
    / "STO/3B_vasp_amset_stage"
)

DIELECTRIC_OUTCAR = """\
 HEAD OF MICROSCOPIC STATIC DIELECTRIC TENSOR (INDEPENDENT PARTICLE, excluding Hartree and local field effects)
 ------------------------------------------------------
           9.000000     0.000000     0.000000
           0.000000     9.000000     0.000000
           0.000000     0.000000     9.000000
 ------------------------------------------------------

 MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)
 ------------------------------------------------------
           6.500000     0.000000     0.000000
           0.000000     6.500000     0.000000
           0.000000     0.000000     6.500000
 ------------------------------------------------------

 MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)
 ------------------------------------------------------
           6.658752     0.000000     0.000000
           0.000000     6.658752    -0.000000
           0.000000     0.000000     6.658752
 ------------------------------------------------------

 PIEZOELECTRIC TENSOR (including local field effects)  for field in x, y, z        (e  Angst)
          XX          YY          ZZ          XY          YZ          ZX
  --------------------------------------------------------------------------------
  x    99.00000    99.00000    99.00000    99.00000    99.00000    99.00000
  y    99.00000    99.00000    99.00000    99.00000    99.00000    99.00000
  z    99.00000    99.00000    99.00000    99.00000    99.00000    99.00000

 PIEZOELECTRIC TENSOR (including local field effects)  for field in x, y, z        (C/m^2)
          XX          YY          ZZ          XY          YZ          ZX
  --------------------------------------------------------------------------------
  x     0.00000     0.00000     0.00000     0.10000     0.20000     0.30000
  y     0.00000     0.00000     0.00000     0.00000     0.00000     0.00000
  z     0.01000     0.02000     0.03000     0.00000     0.00000     0.00000

 MACROSCOPIC STATIC DIELECTRIC TENSOR IONIC CONTRIBUTION
 ------------------------------------------------------
         345.291541     0.000000     0.000000
           0.000000   345.288822     0.000000
           0.000000     0.000000   345.293269
 ------------------------------------------------------

 PIEZOELECTRIC TENSOR IONIC CONTR  for field in x, y, z        (C/m^2)
          XX          YY          ZZ          XY          YZ          ZX
  --------------------------------------------------------------------------------
  x     0.00000     0.00000     0.00000     1.00000     2.00000     3.00000
  y     0.00000     0.00000     0.00000     0.00000     0.00000     0.00000
  z     0.00000     0.00000     0.00000     0.00000     0.00000     0.00000
"""

# low-symmetry made-up moduli: entry (i, j) = 1000*(i+1) + 10*(j+1) kBar, so
# every position is identifiable after reordering. Clamped + ionic = total.
_ROWS = ("XX", "YY", "ZZ", "XY", "YZ", "ZX")


def _table(heading, value):
    lines = [
        f"  {heading}",
        " Direction    XX          YY          ZZ          XY          YZ          ZX",
        " " + "-" * 80,
    ]
    for i, label in enumerate(_ROWS):
        cells = "".join(f"{value(i, j):12.4f}" for j in range(6))
        lines.append(f" {label:<4}{cells}")
    lines.append(" " + "-" * 80)
    return "\n".join(lines) + "\n\n"


def _total(i, j):
    return 1000.0 * (i + 1) + 10.0 * (j + 1)


ELASTIC_OUTCAR = (
    _table("ELASTIC MODULI  (kBar)", lambda i, j: 7777.0)
    + _table("SYMMETRIZED ELASTIC MODULI (kBar)", lambda i, j: _total(i, j) - 1.0)
    + _table("ELASTIC MODULI CONTR FROM IONIC RELAXATION (kBar)", lambda i, j: 1.0)
    + _table("TOTAL ELASTIC MODULI (kBar)", _total)
)


class _OutcarFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _write(self, text):
        path = self.tmp / "OUTCAR"
        path.write_text(text, encoding="utf-8")
        return path


class DielectricTests(_OutcarFixture):
    def setUp(self):
        super().setUp()
        self.result = vt.read_dielectric(self._write(DIELECTRIC_OUTCAR))

    def test_vasps_macroscopic_static_tensor_is_epsilon_inf(self):
        # TRAP 1: VASP calls it "STATIC", but it is the clamped-ion response.
        # The last printing is the converged one; the MICROSCOPIC head is not it.
        self.assertAlmostEqual(self.result["epsilon_inf"][0][0], 6.658752)

    def test_the_ionic_contribution_is_read_separately(self):
        self.assertAlmostEqual(self.result["epsilon_ionic"][1][1], 345.288822)

    def test_static_is_electronic_plus_ionic(self):
        # TRAP 2: AMSET's static_dielectric is the sum
        self.assertAlmostEqual(
            self.result["epsilon_static"][0][0], 6.658752 + 345.291541, places=6
        )

    def test_piezo_is_summed_in_c_per_m2_and_reordered_to_standard_voigt(self):
        # VASP x row: XY=0.1+1, YZ=0.2+2, ZX=0.3+3. Standard order puts YZ, XZ, XY
        # in columns 4-6. The (e Angst) table (all 99s) must be ignored.
        x_row = self.result["piezo"][0]
        self.assertAlmostEqual(x_row[3], 2.2)  # yz
        self.assertAlmostEqual(x_row[4], 3.3)  # xz (= VASP ZX)
        self.assertAlmostEqual(x_row[5], 1.1)  # xy
        self.assertAlmostEqual(self.result["piezo"][2][2], 0.03)
        self.assertFalse(self.result["piezo_is_zero"])

    def test_a_run_without_ions_moving_has_no_static_dielectric(self):
        # LEPSILON at IBRION=-1: enough for BORN, not for AMSET's static value
        text = DIELECTRIC_OUTCAR.split(
            " MACROSCOPIC STATIC DIELECTRIC TENSOR IONIC CONTRIBUTION"
        )[0]
        result = vt.read_dielectric(self._write(text))
        self.assertIsNotNone(result["epsilon_inf"])
        self.assertIsNone(result["epsilon_ionic"])
        self.assertIsNone(result["epsilon_static"])

    def test_an_unreadable_file_gives_none(self):
        self.assertIsNone(vt.read_dielectric(self.tmp / "missing"))

    def test_clamped_ion_piezo_alone_is_withheld(self):
        # with no ionic piezo table, the electronic part alone is not the
        # relaxed-ion tensor AMSET wants
        text = DIELECTRIC_OUTCAR.split(" PIEZOELECTRIC TENSOR IONIC CONTR")[0]
        result = vt.read_dielectric(self._write(text))
        self.assertIsNone(result["piezo"])
        self.assertTrue(result["piezo_clamped_only"])
        settings, missing = vt.amset_material_settings(result, None)
        self.assertNotIn("piezoelectric_constant", settings)
        self.assertIn("clamped-ion", missing["piezoelectric_constant"])

    def test_zero_clamped_ion_piezo_is_still_zero(self):
        # centrosymmetric: the total is zero by symmetry even without the ionic
        # table, so it is reported as zero rather than missing
        text = DIELECTRIC_OUTCAR.split(" PIEZOELECTRIC TENSOR IONIC CONTR")[0]
        text = text.replace("0.10000     0.20000     0.30000", "0.00000     0.00000     0.00000")
        text = text.replace("0.01000     0.02000     0.03000", "0.00000     0.00000     0.00000")
        result = vt.read_dielectric(self._write(text))
        self.assertTrue(result["piezo_is_zero"])
        self.assertFalse(result["piezo_clamped_only"])


class ElasticTests(_OutcarFixture):
    def setUp(self):
        super().setUp()
        self.result = vt.read_elastic(self._write(ELASTIC_OUTCAR))

    def test_kbar_is_converted_to_gpa(self):
        self.assertAlmostEqual(self.result["total"][0][0], _total(0, 0) / 10.0)

    def test_the_total_table_is_used_not_the_unsymmetrised_one(self):
        self.assertNotAlmostEqual(self.result["total"][0][0], 777.7)
        self.assertAlmostEqual(
            self.result["clamped_ion"][0][0], (_total(0, 0) - 1.0) / 10.0
        )

    def test_rows_and_columns_are_reordered_to_standard_voigt(self):
        # TRAP 3: standard (yz, xz, xy) = VASP (YZ, ZX, XY) = VASP indices 4, 5, 3
        total = self.result["total"]
        vasp = {name: i for i, name in enumerate(_ROWS)}
        standard_from_vasp = ["XX", "YY", "ZZ", "YZ", "ZX", "XY"]
        for i, row_name in enumerate(standard_from_vasp):
            for j, col_name in enumerate(standard_from_vasp):
                expected = _total(vasp[row_name], vasp[col_name]) / 10.0
                self.assertAlmostEqual(total[i][j], expected, msg=(i, j))

    def test_the_reorder_is_a_permutation(self):
        self.assertEqual(sorted(vt.VASP_TO_STANDARD_VOIGT), list(range(6)))


class AmsetSettingsTests(_OutcarFixture):
    def test_settings_map_by_meaning(self):
        dielectric = vt.read_dielectric(self._write(DIELECTRIC_OUTCAR))
        elastic = vt.read_elastic(self._write(ELASTIC_OUTCAR))
        settings, missing = vt.amset_material_settings(dielectric, elastic)
        self.assertEqual(settings["high_frequency_dielectric"], dielectric["epsilon_inf"])
        self.assertEqual(settings["static_dielectric"], dielectric["epsilon_static"])
        self.assertEqual(settings["elastic_constant"], elastic["total"])
        self.assertIn("piezoelectric_constant", settings)
        self.assertEqual(missing, {})

    def test_a_zero_piezo_tensor_is_left_out_with_the_reason(self):
        dielectric = {
            "epsilon_inf": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]],
            "epsilon_static": [[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]],
            "piezo": [[0.0] * 6 for _ in range(3)],
            "piezo_is_zero": True,
        }
        settings, missing = vt.amset_material_settings(dielectric, None)
        self.assertNotIn("piezoelectric_constant", settings)
        self.assertIn("centrosymmetric", missing["piezoelectric_constant"])
        self.assertIn("IBRION = 6", missing["elastic_constant"])

    def test_a_missing_ionic_part_explains_itself(self):
        settings, missing = vt.amset_material_settings(
            {"epsilon_inf": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]}, None
        )
        self.assertIn("high_frequency_dielectric", settings)
        self.assertIn("IBRION = 7/8", missing["static_dielectric"])


@unittest.skipUnless(REFERENCE.is_dir(), "SrTiO3 reference run not present")
class SrTiO3ReferenceTests(unittest.TestCase):
    """The parsed values must reproduce the settings the manual run fed AMSET."""

    def test_dielectric_matches_the_reference_settings(self):
        d = vt.read_dielectric(REFERENCE / "4_Dielectric/2/OUTCAR")
        self.assertAlmostEqual(d["epsilon_inf"][0][0], 6.65875196, places=5)
        self.assertAlmostEqual(d["epsilon_static"][0][0], 351.950287, places=4)
        self.assertTrue(d["piezo_is_zero"])

    def test_elastic_matches_the_reference_settings(self):
        e = vt.read_elastic(REFERENCE / "3_Elastic/OUTCAR")
        self.assertAlmostEqual(e["total"][0][0], 368.669067, places=4)
        self.assertAlmostEqual(e["total"][0][1], 107.061867, places=4)
        self.assertAlmostEqual(e["total"][3][3], 109.666359, places=4)


if __name__ == "__main__":
    unittest.main()
