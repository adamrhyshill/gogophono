"""Standardising input structures and carrying their magnetic order through.

Covers gogophono.tools.symmetry (structure.yaml settings, spglib
standardisation with collinear magnetic order, the symmetry.yaml record) and
where the later stages read it: INCAR magnetism tags, supercell MAGMOM and the
phonopy/phono3py primitive-axis arguments.
"""

import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import yaml
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp import Poscar

from gogophono.io_menu import magnetism
from gogophono.tools import common_file_conversion
from gogophono.tools import symmetry
from gogophono.tools import vasp_parse as vp
from gogophono.tools.file_search import find_files
from gogophono.workflow import workflow

EXAMPLES = Path(common_file_conversion.__file__).parent.parent / "examples" / "batch_test"


def _sto():
    return Structure(
        Lattice.cubic(3.905),
        ["Sr", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )


def _nio_primitive():
    conventional = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.17), ["Ni", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    return conventional.get_primitive_structure()


def _settings(**changes):
    settings = {
        "cell": "conventional", "symprec": 1e-3, "magmom": None, "k": None, "u": "auto",
        "setting": "standard",
    }
    settings.update(changes)
    if settings["cell"] == "input" or settings["setting"] == "input":
        settings["cell"] = settings["setting"] = "input"
    return settings


class _TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # program-wide defaults, restored after each test
        cell, symprec = symmetry.get_cell(), symmetry.get_symprec()
        self.addCleanup(symmetry.set_cell, cell)
        self.addCleanup(symmetry.set_symprec, symprec)
        self.addCleanup(symmetry.set_hubbard, symmetry.get_hubbard())
        symmetry.set_hubbard("auto")
        mag = magnetism.get_magnetism()
        self.addCleanup(magnetism.set_magnetism, mag)
        symmetry.set_cell("conventional")
        symmetry.set_symprec(1e-3)

    def structure_dir(self, name, structure, settings_yaml=None):
        """A structure folder holding ``structure`` as an (unstandardised) POSCAR."""
        folder = self.tmp / name
        folder.mkdir(parents=True)
        Poscar(structure).write_file(str(folder / "POSCAR"))
        if settings_yaml is not None:
            (folder / symmetry.SETTINGS_NAME).write_text(settings_yaml)
        return folder

    def prepare(self, *args, **kwargs):
        with redirect_stdout(io.StringIO()):
            return symmetry.prepare_structure(*args, **kwargs)


class SettingsTests(_TmpCase):
    def test_defaults_without_any_file(self):
        settings, sources = symmetry.structure_settings(self.tmp)
        self.assertEqual(settings, _settings())
        self.assertEqual(sources, {})

    def test_batch_file_patterns_exact_names_and_folder_override(self):
        (self.tmp / symmetry.SETTINGS_NAME).write_text(
            "cell: primitive\n"
            "structures:\n"
            "  'Fe*':\n"
            "    magmom: {Fe: 2.2}\n"
            "  FeO:\n"
            "    magmom: {Fe: 4.0}\n"
            "    k: [0.5, 0.5, 0.5]\n"
        )
        fe = self.tmp / "sub" / "Fe_bcc"
        feo = self.tmp / "FeO"
        other = self.tmp / "MgO"
        for folder in (fe, feo, other):
            folder.mkdir(parents=True)
        (fe / symmetry.SETTINGS_NAME).write_text("cell: conventional\n")

        settings, _ = symmetry.structure_settings(fe)
        self.assertEqual(settings["cell"], "conventional")  # its own file wins
        self.assertEqual(settings["magmom"], {"Fe": 2.2})  # the pattern
        settings, sources = symmetry.structure_settings(feo)
        self.assertEqual(settings["magmom"], {"Fe": 4.0})  # exact name after pattern
        self.assertEqual(settings["k"], [0.5, 0.5, 0.5])
        self.assertIn("[FeO]", sources["k"])
        settings, _ = symmetry.structure_settings(other)
        self.assertEqual(settings, _settings(cell="primitive"))

    def test_magmom_off_in_yaml_forms(self):
        for text in ("magmom: off\n", "magmom: 'off'\n", "magmom: false\n"):
            (self.tmp / symmetry.SETTINGS_NAME).write_text(text)
            settings, _ = symmetry.structure_settings(self.tmp)
            self.assertEqual(settings["magmom"], "off", text)

    def test_fractional_k_strings(self):
        (self.tmp / symmetry.SETTINGS_NAME).write_text(
            "magmom: {Mn: 4}\nk: ['1/3', 0, 0.5]\n"
        )
        settings, _ = symmetry.structure_settings(self.tmp)
        self.assertAlmostEqual(settings["k"][0], 1 / 3)

    def test_invalid_settings_are_refused_with_where_they_came_from(self):
        cases = {
            "cel: primitive\n": "unknown setting",
            "cell: supercell\n": "expected one of",
            "symprec: -1\n": "positive tolerance",
            "magmom: {Xx: 2}\n": "not an element",
            "magmom: 5\n": "give moments per element",
            "k: [0.5, 0.5]\n": "three numbers",
            "k: [0.5, 0.5, 0.5]\n": "needs magmom given per element",
            "structures: [a, b]\n": "must map names",
            "cell: [\n": "could not be read as YAML",
        }
        for text, message in cases.items():
            (self.tmp / symmetry.SETTINGS_NAME).write_text(text)
            with self.assertRaises(symmetry.SymmetryError, msg=text) as caught:
                symmetry.structure_settings(self.tmp)
            self.assertIn(message, str(caught.exception))


class StandardiseTests(_TmpCase):
    def test_conventional_and_primitive_cells(self):
        mgo = Structure.from_file(str(EXAMPLES / "MgO.cif"))  # 2-atom P1 cell
        conventional = symmetry.standardise(mgo, _settings())
        self.assertEqual(len(conventional.structure), 8)
        self.assertEqual(conventional.input_group, ("Fm-3m", 225))
        primitive = symmetry.standardise(mgo, _settings(cell="primitive"))
        self.assertEqual(len(primitive.structure), 2)
        self.assertIsNone(primitive.magnetic)

    def test_input_cell_keeps_the_cell(self):
        mgo = Structure.from_file(str(EXAMPLES / "MgO.cif"))
        result = symmetry.standardise(mgo, _settings(cell="input"))
        np.testing.assert_allclose(
            result.structure.lattice.matrix, mgo.lattice.matrix, atol=1e-8
        )

    def test_sites_grouped_by_element_in_input_order(self):
        result = symmetry.standardise(_sto(), _settings())
        self.assertEqual(
            [s.specie.symbol for s in result.structure], ["Sr", "Ti", "O", "O", "O"]
        )

    def test_declared_space_group_is_recovered_at_a_looser_tolerance(self):
        rattled = _sto()
        rattled.perturb(0.02, min_distance=0.02)
        result = symmetry.standardise(rattled, _settings(), declared=221)
        self.assertEqual(result.input_group[1], 221)
        self.assertGreater(result.symprec, 1e-3)
        self.assertIn("recovered", result.note)

    def test_undeclared_lower_symmetry_is_left_alone(self):
        rattled = _sto()
        rattled.perturb(0.02, min_distance=0.02)
        result = symmetry.standardise(rattled, _settings())
        self.assertEqual(result.input_group[1], 1)
        self.assertEqual(result.note, "")

    def test_ferromagnetic_moments_do_not_change_the_cell(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        result = symmetry.standardise(
            fe, _settings(cell="primitive", magmom={"Fe": 2.2})
        )
        self.assertEqual(len(result.structure), 1)
        self.assertEqual(result.moments, [2.2])
        self.assertIsNone(result.magnetic_group)

    def test_afm_k_vector_gives_the_magnetic_cell(self):
        nio = _nio_primitive()
        settings = _settings(magmom={"Ni": 2.0}, k=[0.5, 0.5, 0.5])
        primitive = symmetry.standardise(nio, dict(settings, cell="primitive"))
        self.assertEqual(len(primitive.structure), 4)  # twice the 2-atom cell
        self.assertEqual(primitive.magnetic_group, ("R-3m", 166))
        self.assertEqual(sorted(primitive.moments), [-2.0, 0.0, 0.0, 2.0])
        conventional = symmetry.standardise(nio, settings)
        self.assertEqual(len(conventional.structure), 12)  # hexagonal setting
        self.assertEqual(conventional.magnetic_primitive_atoms, 4)

    def test_per_site_moments_and_their_count(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        result = symmetry.standardise(fe, _settings(magmom=[2.2, -2.2], cell="primitive"))
        # up and down are different atoms, so the bcc cell cannot be reduced
        self.assertEqual(len(result.structure), 2)
        self.assertEqual(result.magnetic_group, ("Pm-3m", 221))
        with self.assertRaises(symmetry.SymmetryError):
            symmetry.standardise(fe, _settings(magmom=[2.2]))

    def test_moments_from_a_magnetic_cif_and_settings_take_precedence(self):
        fe = Structure(
            Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]],
            site_properties={"magmom": [2.0, -2.0]},
        )
        from_file = symmetry.standardise(fe, _settings())
        self.assertTrue(from_file.magnetic)
        self.assertEqual(sorted(from_file.moments), [-2.0, 2.0])
        overridden = symmetry.standardise(fe, _settings(magmom="off"))
        self.assertFalse(overridden.magnetic)
        self.assertIsNone(overridden.moments)

    def test_partial_occupancy_is_refused(self):
        disordered = Structure(
            Lattice.cubic(4.0), [{"Fe": 0.5, "Co": 0.5}], [[0, 0, 0]]
        )
        with self.assertRaises(symmetry.SymmetryError):
            symmetry.standardise(disordered, _settings())


class PrepareStructureTests(_TmpCase):
    def test_writes_poscar_input_cell_and_record_once(self):
        folder = self.structure_dir("MgO", Structure.from_file(str(EXAMPLES / "MgO.cif")))
        original = (folder / "POSCAR").read_text()
        record, changed = self.prepare(folder / "POSCAR")
        self.assertTrue(changed)
        self.assertEqual((folder / symmetry.INPUT_CELL_NAME).read_text(), original)
        self.assertEqual(Poscar.from_file(str(folder / "POSCAR")).structure.num_sites, 8)
        saved = yaml.safe_load((folder / symmetry.RECORD_NAME).read_text())
        self.assertEqual(saved["output"]["atoms"], 8)
        self.assertEqual(saved["input"]["number"], 225)
        self.assertEqual(saved["species"], ["Mg"] * 4 + ["O"] * 4)
        # same settings: nothing is redone
        _, changed = self.prepare(folder / "POSCAR")
        self.assertFalse(changed)

    def test_new_settings_restandardise_from_the_input_cell(self):
        folder = self.structure_dir("MgO", Structure.from_file(str(EXAMPLES / "MgO.cif")))
        self.prepare(folder / "POSCAR")
        (folder / symmetry.SETTINGS_NAME).write_text("cell: primitive\n")
        record, changed = self.prepare(folder / "POSCAR")
        self.assertTrue(changed)
        self.assertEqual(record["output"]["atoms"], 2)
        self.assertEqual(record["input"]["atoms"], 2)  # still the original input

    def test_moments_from_the_source_survive_a_rerun(self):
        folder = self.tmp / "Fe"
        folder.mkdir()
        fe = Structure(
            Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]],
            site_properties={"magmom": [2.0, -2.0]},
        )
        self.prepare(folder / "POSCAR", structure=fe)
        (folder / symmetry.SETTINGS_NAME).write_text("cell: primitive\n")
        record, changed = self.prepare(folder / "POSCAR")
        self.assertTrue(changed)
        self.assertEqual(sorted(record["magmom"]), [-2.0, 2.0])

    def test_unreadable_poscar_is_a_symmetry_error(self):
        folder = self.tmp / "bad"
        folder.mkdir()
        (folder / "POSCAR").write_text("not a POSCAR\n")
        with self.assertRaises(symmetry.SymmetryError):
            self.prepare(folder / "POSCAR")

    def test_magnetic_elements_without_an_order_are_flagged(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        folder = self.structure_dir("Fe", fe)
        record, _ = self.prepare(folder / "POSCAR")
        self.assertTrue(symmetry.needs_magnetic_order(record))
        folder = self.structure_dir("Fe2", fe, "magmom: {Fe: 2.2}\n")
        record, _ = self.prepare(folder / "POSCAR")
        self.assertFalse(symmetry.needs_magnetic_order(record))


class CifConvertTests(_TmpCase):
    def test_standardised_conversion(self):
        cif = self.tmp / "MgO.cif"
        shutil.copy(EXAMPLES / "MgO.cif", cif)
        with redirect_stdout(io.StringIO()):
            out = common_file_conversion.cif_convert(cif, standardise=True)
        self.assertEqual(Poscar.from_file(str(out)).structure.num_sites, 8)
        self.assertTrue((self.tmp / symmetry.RECORD_NAME).exists())

    def test_plain_conversion_is_unchanged(self):
        cif = self.tmp / "MgO.cif"
        shutil.copy(EXAMPLES / "MgO.cif", cif)
        with redirect_stdout(io.StringIO()):
            out = common_file_conversion.cif_convert(cif)
        self.assertEqual(Poscar.from_file(str(out)).structure.num_sites, 2)
        self.assertFalse((self.tmp / symmetry.RECORD_NAME).exists())

    def test_magnetic_cif_keeps_its_order(self):
        from pymatgen.io.cif import CifWriter

        fe = Structure(
            Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]],
            site_properties={"magmom": [2.0, -2.0]},
        )
        mcif = self.tmp / "Fe_afm.mcif"
        CifWriter(fe, write_magmoms=True).write_file(str(mcif))
        self.assertIn(mcif, find_files(self.tmp, "cif"))
        with redirect_stdout(io.StringIO()):
            out = common_file_conversion.cif_convert(mcif, standardise=True)
        order = symmetry.stored_order(out)
        self.assertTrue(order.breaks_symmetry)
        self.assertEqual(sorted(order.moments), [-2.0, 2.0])


class LaterStageTests(_TmpCase):
    def afm_nio(self):
        folder = self.structure_dir(
            "NiO", _nio_primitive(), "cell: primitive\nmagmom: {Ni: 2}\nk: [0.5, 0.5, 0.5]\n"
        )
        self.prepare(folder / "POSCAR")
        return folder

    def test_stored_order_found_from_a_stage_folder(self):
        folder = self.afm_nio()
        stage = folder / "2_phonopy_calcs"
        stage.mkdir()
        shutil.copy(folder / "POSCAR", stage / "POSCAR")
        order = symmetry.stored_order(stage / "POSCAR")
        self.assertEqual(order.moments, [2.0, -2.0, 0.0, 0.0])
        self.assertTrue(order.breaks_symmetry)
        # a different cell (here: a supercell) is not matched
        Poscar(Poscar.from_file(str(folder / "POSCAR")).structure * (2, 1, 1)).write_file(
            str(stage / "SPOSCAR")
        )
        self.assertIsNone(symmetry.stored_order(stage / "SPOSCAR"))

    def test_incar_tags(self):
        folder = self.afm_nio()
        magnetism.set_magnetism("auto")
        with redirect_stdout(io.StringIO()):
            tags = vp.magnetism_tags(folder / "POSCAR")
        self.assertEqual(tags, {"ISPIN": 2, "MAGMOM": "1*2.0 1*-2.0 2*0.0"})
        magnetism.set_magnetism("off")
        self.assertEqual(vp.magnetism_tags(folder / "POSCAR"), {"ISPIN": 1, "MAGMOM": None})

    def test_incar_tags_for_magnetism_switched_off(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        folder = self.structure_dir("Fe", fe, "magmom: off\n")
        self.prepare(folder / "POSCAR")
        magnetism.set_magnetism("on")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                vp.magnetism_tags(folder / "POSCAR"), {"ISPIN": 1, "MAGMOM": None}
            )

    def test_incar_tags_without_a_record_use_the_heuristic(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        folder = self.structure_dir("Fe", fe)
        magnetism.set_magnetism("auto")
        with redirect_stdout(io.StringIO()):
            tags = vp.magnetism_tags(folder / "POSCAR")
        self.assertEqual(tags, {"ISPIN": 2, "MAGMOM": "2*5.0"})

    def test_supercell_moments_follow_the_atoms(self):
        from phonopy import Phonopy
        from phonopy.interface.vasp import read_vasp, write_vasp

        folder = self.afm_nio()
        unit = read_vasp(str(folder / "POSCAR"))
        phonon = Phonopy(unit, supercell_matrix=[2, 2, 2], primitive_matrix="P")
        phonon.generate_displacements(distance=0.03)
        displaced = phonon.supercells_with_displacements[0]
        write_vasp(str(self.tmp / "POSCAR-001"), displaced)
        moments = vp.supercell_magmom(folder / "POSCAR", self.tmp / "POSCAR-001")
        self.assertEqual(moments, list(np.repeat([2.0, -2.0, 0.0, 0.0], 8)))

    def test_supercell_moments_without_a_record_fall_back(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        folder = self.structure_dir("Fe", fe)
        with redirect_stdout(io.StringIO()):
            moments = vp.supercell_magmom(folder / "POSCAR", folder / "POSCAR")
        self.assertEqual(moments, [5.0, 5.0])

    def test_phonopy_arguments(self):
        plain = self.structure_dir("STO", _sto())
        self.prepare(plain / "POSCAR")
        self.assertEqual(symmetry.phonopy_cell_args(plain / "POSCAR"), ["--pa=auto"])

        folder = self.afm_nio()
        pa, magmom = symmetry.phonopy_cell_args(folder / "POSCAR")
        self.assertEqual(magmom, "--magmom=2 -2 0 0")
        matrix = np.array([float(v) for v in pa.split("=")[1].split()]).reshape(3, 3)
        # the magnetic cell is already primitive: no further reduction
        self.assertAlmostEqual(abs(np.linalg.det(matrix)), 1.0)

    def test_irreducible_kpoints_see_the_magnetic_order(self):
        folder = self.afm_nio()
        stage = folder / "0_convergence_test"
        stage.mkdir()
        shutil.copy(folder / "POSCAR", stage / "POSCAR")
        with_order = vp.count_irreducible_kpoints(stage / "POSCAR", (4, 4, 4))
        (folder / symmetry.RECORD_NAME).unlink()
        without = vp.count_irreducible_kpoints(stage / "POSCAR", (4, 4, 4))
        # without the moments the two Ni look alike, so more symmetry is found
        self.assertGreaterEqual(with_order, without)


class BatchTests(_TmpCase):
    def test_standardise_structures_reports_and_undoes(self):
        good = self.structure_dir("MgO", Structure.from_file(str(EXAMPLES / "MgO.cif")))
        bad = self.tmp / "bad"
        bad.mkdir()
        (bad / "POSCAR").write_text("not a POSCAR\n")
        original = (good / "POSCAR").read_text()
        with redirect_stdout(io.StringIO()) as out:
            ready, restores = workflow.standardise_structures(
                [good / "POSCAR", bad / "POSCAR"]
            )
        self.assertEqual(ready, [good / "POSCAR"])
        self.assertIn("could not be standardised", out.getvalue())
        self.assertEqual(len(restores), 1)
        restores[0][0]()
        self.assertEqual((good / "POSCAR").read_text(), original)
        self.assertFalse((good / symmetry.INPUT_CELL_NAME).exists())
        self.assertFalse((good / symmetry.RECORD_NAME).exists())

    def test_unordered_magnetic_structures_get_one_note(self):
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        folder = self.structure_dir("Fe", fe)
        with redirect_stdout(io.StringIO()) as out:
            workflow.standardise_structures([folder / "POSCAR"])
        self.assertIn("structure.yaml template", out.getvalue())

    def test_template_lists_magnetic_structures_and_is_valid_yaml(self):
        shutil.copy(EXAMPLES / "MgO.cif", self.tmp / "MgO.cif")
        fe = Structure(Lattice.cubic(2.87), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
        self.structure_dir("Fe_bcc", fe)
        with redirect_stdout(io.StringIO()):
            path = workflow.write_structure_settings_template(self.tmp)
        data = yaml.safe_load(path.read_text())
        self.assertEqual(data["structures"], {"Fe_bcc": {"magmom": {"Fe": 5.0}}})
        # read back through the settings loader
        settings, _ = symmetry.structure_settings(self.tmp / "Fe_bcc")
        self.assertEqual(settings["magmom"], {"Fe": 5.0})
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(workflow.write_structure_settings_template(self.tmp))


class HubbardTests(_TmpCase):
    def test_values(self):
        self.assertEqual(symmetry.hubbard_values({"Ni", "O"}, "auto"), {"Ni": 6.2})
        self.assertEqual(
            symmetry.hubbard_values({"Fe", "Mn", "F"}, "auto"), {"Fe": 5.3, "Mn": 3.9}
        )
        self.assertIsNone(symmetry.hubbard_values({"Fe"}, "auto"))  # not an oxide
        self.assertIsNone(symmetry.hubbard_values({"Ti", "O"}, "auto"))  # no MP U
        self.assertIsNone(symmetry.hubbard_values({"Ni", "O"}, "off"))
        self.assertEqual(
            symmetry.hubbard_values({"Fe", "S"}, {"Fe": 4.0, "Co": 3.0}), {"Fe": 4.0}
        )

    def test_settings(self):
        for text, expected in (("u: off\n", "off"), ("u: {Fe: 4}\n", {"Fe": 4.0})):
            (self.tmp / symmetry.SETTINGS_NAME).write_text(text)
            settings, _ = symmetry.structure_settings(self.tmp)
            self.assertEqual(settings["u"], expected)
        (self.tmp / symmetry.SETTINGS_NAME).write_text("u: 4\n")
        with self.assertRaises(symmetry.SymmetryError):
            symmetry.structure_settings(self.tmp)

    def test_recorded_and_written_per_poscar_species(self):
        folder = self.structure_dir("NiO", _nio_primitive())
        record, _ = self.prepare(folder / "POSCAR")
        self.assertEqual(record["hubbard_u"], {"Ni": 6.2})
        stage = folder / "2_phonopy_calcs"
        stage.mkdir()
        shutil.copy(folder / "POSCAR", stage / "POSCAR")
        tags = vp.hubbard_tags(stage / "POSCAR", {"LDAU": ".FALSE."})
        self.assertEqual(tags["LDAUL"], "2 -1")
        self.assertEqual(tags["LDAUU"], "6.2 0")
        self.assertEqual(tags["LMAXMIX"], 4)
        # a template that already switches LDAU on is left alone
        self.assertEqual(vp.hubbard_tags(stage / "POSCAR", {"LDAU": ".TRUE."}), {})

    def test_no_record_no_u(self):
        folder = self.structure_dir("NiO", _nio_primitive())
        self.assertEqual(vp.hubbard_tags(folder / "POSCAR"), {})


class ModulationTests(_TmpCase):
    def test_sites_on_nodes_still_get_full_moments(self):
        # k = [1/2, 0, 0] puts the fcc face centres on a node of cos(2 pi k.r);
        # every Ni still gets +-2 (up-up-down-down along a)
        result = symmetry.standardise(
            _nio_primitive(), _settings(magmom={"Ni": 2.0}, k=[0.5, 0, 0])
        )
        ni = [m for s, m in zip(result.structure, result.moments) if s.specie.symbol == "Ni"]
        self.assertEqual(sorted(set(ni)), [-2.0, 2.0])
        self.assertEqual(ni.count(2.0), ni.count(-2.0))

    def test_body_centre_site_is_not_lost(self):
        # perovskite B site at (1/2, 1/2, 1/2): phase measured from it
        lamno3 = Structure(
            Lattice.cubic(3.9), ["La", "Mn", "O", "O", "O"],
            [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        )
        for k, atoms in (([0, 0, 0.5], 10), ([0.5, 0.5, 0.5], 10), ([0, 0.5, 0.5], 10)):
            result = symmetry.standardise(
                lamno3, _settings(cell="primitive", magmom={"Mn": 4.0}, k=k)
            )
            self.assertEqual(len(result.structure), atoms, k)
            self.assertIsNotNone(result.magnetic_group, k)

    def test_type_one_order_on_fcc(self):
        result = symmetry.standardise(
            _nio_primitive(), _settings(cell="primitive", magmom={"Ni": 2.0}, k=[1, 0, 0])
        )
        self.assertTrue(symmetry.breaks_symmetry(
            [s.specie.symbol for s in result.structure], result.moments
        ))


class _ScreenCase(_TmpCase):
    def setUp(self):
        super().setUp()
        from gogophono.convergence import magnetic_screen
        from gogophono.io_menu import mode

        self.ms = magnetic_screen
        self.addCleanup(magnetic_screen.set_enabled, magnetic_screen.get_enabled())
        magnetic_screen.set_enabled(True)
        self.addCleanup(mode.set_mode_setting, mode.get_mode_setting())
        mode.set_mode_setting("mat")
        magnetism.set_magnetism("auto")

    def nio(self, settings_yaml=None):
        folder = self.structure_dir("NiO", _nio_primitive(), settings_yaml)
        self.prepare(folder / "POSCAR")
        conv = folder / "0_convergence_test"
        conv.mkdir()
        shutil.copy(folder / "POSCAR", conv / "POSCAR")
        (conv / "POTCAR").write_text("potcar")
        return folder


class MagneticScreenTests(_ScreenCase):
    def test_candidates_are_distinct_and_include_type_ii_afm(self):
        folder = self.nio()
        found = self.ms.candidates(folder, max_candidates=20)
        names = [c.name for c in found]
        self.assertEqual(names[0], "FM")
        self.assertIn("AFM_k0.5_0.5_0.5", names)  # NiO's AFM-II
        # type-I: one of the cubic-equivalent whole-number vectors, the others
        # merged with it
        type_one = {"AFM_k1_0_0", "AFM_k0_1_0", "AFM_k0_0_1"}
        self.assertEqual(len(type_one & set(names)), 1)
        self.assertEqual(len(names), len(set(names)))
        for candidate in found[1:]:
            self.assertTrue(symmetry.breaks_symmetry(
                [s.specie.symbol for s in candidate.structure], candidate.moments
            ))

    def test_what_needs_a_screen(self):
        from unittest import mock

        folder = self.nio()
        with mock.patch.object(self.ms, "convergence_magnetic", return_value=True):
            self.assertEqual(self.ms.assess(folder)[0], "screen")
            self.assertTrue(self.ms.blocks_optimisation(folder))
            self.ms.set_enabled(False)
            self.assertEqual(self.ms.assess(folder)[0], "not needed")

    def test_order_given_needs_no_screen(self):
        from unittest import mock

        folder = self.structure_dir("NiO2", _nio_primitive(), "magmom: {Ni: 2}\n")
        self.prepare(folder / "POSCAR")
        with mock.patch.object(self.ms, "convergence_magnetic", return_value=True):
            state, detail = self.ms.assess(folder)
        self.assertEqual((state, detail), ("not needed", "magnetic order given"))

    def test_vanished_moments_make_it_non_magnetic(self):
        from unittest import mock

        folder = self.nio()
        with mock.patch.object(self.ms, "convergence_magnetic", return_value=False), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(self.ms.assess(folder)[0], "non-magnetic")
        record = symmetry.read_record(folder)
        self.assertFalse(record["magnetic"])
        self.assertEqual(record["screened"]["result"], "non-magnetic")
        magnetism.set_magnetism("auto")
        self.assertEqual(vp.magnetism_tags(folder / "POSCAR"), {"ISPIN": 1, "MAGMOM": None})

    def run_screen(self, folder, energies, moments):
        """Set up the screen, then fake each candidate's finished run."""
        from unittest import mock

        from gogophono.convergence import conv_process
        import gogophono.io_menu.hpc_scripts as hpc

        def fake_incar(path, cutoff, name, stage, cores=12, nodes=1):
            Path(path).with_name(name).write_text(f"ENCUT={cutoff}\nISPIN=2\n")

        resources = hpc.JobResources(8, "1-0", 1)
        with mock.patch.object(conv_process, "get_conv_val", return_value=[6, 6, 6, 520]), \
                mock.patch.object(self.ms.vp, "write_incar", fake_incar), \
                mock.patch.object(self.ms.hpc, "submit_job", return_value=True), \
                mock.patch.object(self.ms.hpc, "write_job_script", return_value="#job\n"), \
                mock.patch.object(self.ms, "convergence_magnetic", return_value=True), \
                redirect_stdout(io.StringIO()):
            status = self.ms.advance(folder, resources)
        self.assertTrue(status.startswith("submitted"), status)
        manifest = yaml.safe_load((folder / self.ms.MAG_DIR_NAME / self.ms.MANIFEST_NAME).read_text())
        names = [c["name"] for c in manifest["candidates"]]
        for name in names:
            run = folder / self.ms.MAG_DIR_NAME / name
            incar = vp.parse_incar(run / "INCAR")
            self.assertEqual(incar["NSW"], 0)
            self.assertTrue((run / "KPOINTS").is_file())
            (run / "OUTCAR").write_text("done")

        def energy(path):
            return energies[Path(path).parent.name] * len(
                Poscar.from_file(str(Path(path).parent / "POSCAR")).structure
            )

        def magnetic(run, tol=0.1, silent=False):
            per_ion = moments(Path(run).name, vp.parse_incar(Path(run) / "INCAR"))
            return {"magnetic": any(abs(m) > tol for m in per_ion), "per_ion": per_ion,
                    "total_moment": sum(per_ion), "ordering": "", "complete": True}

        with mock.patch.object(self.ms.vp, "read_outcar_energy", energy), \
                mock.patch.object(self.ms.vp, "check_magnetic_output", magnetic), \
                mock.patch.object(self.ms, "convergence_magnetic", return_value=True), \
                redirect_stdout(io.StringIO()):
            return names, self.ms.advance(folder, resources)

    @staticmethod
    def _seeded(name, incar):
        """Moments that keep each run's starting MAGMOM."""
        values = []
        for token in str(incar["MAGMOM"]).replace("[", "").replace("]", "").replace(",", " ").split():
            count, _, value = token.partition("*")
            values += [float(value)] * int(count) if value else [float(count)]
        return [0.9 * v for v in values]

    def test_screen_picks_the_lowest_energy_order_and_its_cell(self):
        folder = self.nio()

        def moments(name, incar):
            return self._seeded(name, incar)

        names = self.ms.candidates(folder)
        energies = {c.name: (-5.0 if c.name == "AFM_k0.5_0.5_0.5" else -4.99) for c in names}
        _, status = self.run_screen(folder, energies, moments)
        self.assertTrue(status.startswith("done: AFM_k0.5_0.5_0.5"), status)
        record = symmetry.read_record(folder)
        self.assertEqual(record["magnetic_space_group"]["symbol"], "R-3m")
        self.assertEqual(record["output"]["atoms"], 12)  # conventional magnetic cell
        self.assertTrue((folder / self.ms.MAG_DIR_NAME / self.ms.RESULTS_NAME).is_file())
        # the optimisation starts from that cell, with a scaled k-mesh
        poscar, kmesh = self.ms.optimisation_inputs(folder / "0_convergence_test", [6, 6, 6])
        self.assertEqual(poscar, folder / "POSCAR")
        self.assertNotEqual(kmesh, [6, 6, 6])
        self.assertFalse(self.ms.blocks_optimisation(folder))

    def test_a_candidate_that_left_its_order_is_passed_over(self):
        folder = self.nio()
        found = self.ms.candidates(folder)
        self.assertIn("AFM_k0_0_1", [c.name for c in found])
        energies = {c.name: -4.9 for c in found}
        energies["AFM_k0_0_1"] = -5.0  # lowest, but its moments flip to FM below
        energies["FM"] = -4.95

        def moments(name, incar):
            seeded = self._seeded(name, incar)
            return [abs(m) for m in seeded] if name == "AFM_k0_0_1" else seeded

        _, status = self.run_screen(folder, energies, moments)
        self.assertTrue(status.startswith("done: FM"), status)

    def test_a_collapsed_winner_means_non_magnetic(self):
        folder = self.nio()
        energies = {c.name: (-5.0 if c.name == "FM" else -4.9) for c in self.ms.candidates(folder)}

        def moments(name, incar):
            return [0.0 for _ in self._seeded(name, incar)]

        _, status = self.run_screen(folder, energies, moments)
        self.assertTrue(status.startswith("done: non-magnetic"), status)
        self.assertFalse(symmetry.read_record(folder)["magnetic"])

    def test_unfinished_runs_wait(self):
        from unittest import mock

        folder = self.nio()
        manifest_dir = folder / self.ms.MAG_DIR_NAME
        manifest_dir.mkdir()
        (manifest_dir / self.ms.MANIFEST_NAME).write_text(
            '{"candidates": [{"name": "FM", "spec": {}, "atoms": 2, "moments": [5, 0]}]}'
        )
        with mock.patch.object(self.ms, "convergence_magnetic", return_value=True):
            status = self.ms.advance(folder, None)
        self.assertEqual(status, "waiting: 0 of 1 candidate run(s) finished")


class ScreenProgressTests(_ScreenCase):
    """The progress report's magnetic line (read-only)."""

    def status(self, folder, processed=True):
        from gogophono.workflow import status_report

        return status_report.screen_status(folder, processed=processed)

    def test_states(self):
        from unittest import mock

        folder = self.nio()
        self.assertEqual(
            self.status(folder, processed=False)["text"], "after the convergence thresholds"
        )
        with mock.patch.object(self.ms, "convergence_magnetic", return_value=True):
            status = self.status(folder)
        self.assertIn("to set up", status["text"])
        self.assertTrue(status["needed"])
        with mock.patch.object(self.ms, "convergence_magnetic", return_value=False):
            status = self.status(folder)
        self.assertIn("non-magnetic", status["text"])
        # reading the status never records anything
        self.assertIsNone(symmetry.read_record(folder)["screened"])

    def test_candidate_runs(self):
        screen = self.nio() / self.ms.MAG_DIR_NAME
        screen.mkdir()
        (screen / self.ms.MANIFEST_NAME).write_text(
            '{"candidates": [{"name": "FM"}, {"name": "AFM"}, {"name": "FiM"}]}'
        )
        for name in ("FM", "AFM", "FiM"):
            (screen / name).mkdir()
        (screen / "FM" / "OUTCAR").write_text(
            " General timing and accounting informations for this job:\n"
            " Voluntary context switches: 1\n"
        )
        self.assertEqual(self.status(screen.parent)["text"], "running (1/3 candidate runs finished)")
        (screen / "AFM" / "OUTCAR").write_text("partial")
        # what the run_single.py driver prints when VASP dies
        (screen / "AFM" / "slurm-1.out").write_text("Error: VASP run failed to complete.\n")
        status = self.status(screen.parent)
        self.assertTrue(status["failed"], status["text"])
        self.assertIn("AFM", status["text"])

    def test_done_and_irrelevant(self):
        folder = self.nio()
        with redirect_stdout(io.StringIO()):
            self.ms._record_result(folder, {
                "magmom": {"Ni": 5.0}, "k": [0.5, 0.5, 0.5],
                "result": "AFM_k0.5_0.5_0.5", "source": "magnetic screen",
            })
        status = self.status(folder)
        self.assertTrue(status["done"])
        self.assertIn("AFM_k0.5_0.5_0.5 (12 atoms, conventional cell, R-3m)", status["text"])
        # a non-magnetic composition gets no line at all
        mgo = self.structure_dir("MgO", Structure.from_file(str(EXAMPLES / "MgO.cif")))
        self.prepare(mgo / "POSCAR")
        self.assertFalse(self.status(mgo)["relevant"])


def _pbnm():
    """A GdFeO3-type perovskite in the non-standard Pbnm setting."""
    return Structure.from_spacegroup(
        "Pbnm", Lattice.orthorhombic(5.40, 5.59, 7.69), ["La", "Mn", "O", "O"],
        [[0.99, 0.05, 0.25], [0.5, 0, 0], [0.07, 0.49, 0.25], [0.72, 0.31, 0.04]],
    )


def _tight_group(structure):
    return symmetry._space_group(
        (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers), 1e-5
    )


class SettingAndFrameTests(_TmpCase):
    def test_setting_key(self):
        (self.tmp / symmetry.SETTINGS_NAME).write_text("setting: input\n")
        settings, _ = symmetry.structure_settings(self.tmp)
        self.assertEqual((settings["setting"], settings["cell"]), ("input", "input"))
        (self.tmp / symmetry.SETTINGS_NAME).write_text("cell: input\n")
        settings, _ = symmetry.structure_settings(self.tmp)
        self.assertEqual(settings["setting"], "input")
        (self.tmp / symmetry.SETTINGS_NAME).write_text("setting: pbnm\n")
        with self.assertRaises(symmetry.SymmetryError):
            symmetry.structure_settings(self.tmp)

    def test_standard_setting_relabels_and_records_how(self):
        result = symmetry.standardise(_pbnm(), _settings())
        self.assertEqual(result.output_group, ("Pnma", 62))
        # each output axis is one of the input's (a permutation, up to sign)
        basis = np.abs(np.round(result.basis, 6))
        self.assertTrue(np.allclose(np.sort(basis, axis=1)[:, -1], 1))
        self.assertTrue(np.allclose(basis.sum(axis=0), 1))
        # the rotation carries the input lattice onto the output one
        rotated = result.basis @ _pbnm().lattice.matrix @ result.rotation.T
        np.testing.assert_allclose(rotated, result.structure.lattice.matrix, atol=1e-6)

    def test_input_setting_keeps_axes_origin_and_order(self):
        rattled = _pbnm()
        rattled.perturb(0.002)
        result = symmetry.standardise(rattled, _settings(setting="input", symprec=0.01))
        out = result.structure
        np.testing.assert_allclose(out.lattice.abc, (5.40, 5.59, 7.69), atol=0.01)
        np.testing.assert_allclose(result.rotation, np.eye(3))
        self.assertEqual([s.specie.symbol for s in out], [s.specie.symbol for s in rattled])
        shifts = [out.lattice.get_distance_and_image(a, b)[0]
                  for a, b in zip(out.frac_coords, rattled.frac_coords)]
        self.assertLess(max(shifts), 0.01)
        self.assertEqual(_tight_group(out), ("Pnma", 62))

    def test_positions_are_fully_symmetrised(self):
        rattled = _sto()
        rattled.perturb(0.002)
        for setting in ("standard", "input"):
            out = symmetry.standardise(
                rattled, _settings(setting=setting, symprec=0.01)
            ).structure
            self.assertEqual(_tight_group(out), ("Pm-3m", 221), setting)

    def test_input_setting_magnetic_cell_along_the_input_axes(self):
        # A-type order: doubled along Pnma b, which is Pbnm c
        result = symmetry.standardise(
            _pbnm(), _settings(setting="input", magmom={"Mn": 4.0}, k=[0, 0.5, 0])
        )
        np.testing.assert_allclose(np.round(result.basis, 6), np.diag([1, 1, 2]))
        self.assertEqual(len(result.structure), 40)
        self.assertIsNotNone(result.magnetic_group)

    def test_record_holds_the_frame(self):
        folder = self.structure_dir("LaMnO3", _pbnm())
        record, _ = self.prepare(folder / "POSCAR")
        self.assertEqual(record["output"]["setting"], "standard")
        rotation = np.array(record["frame"]["rotation_from_input"])
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)


class TensorFrameTests(_TmpCase):
    def setUp(self):
        super().setUp()
        from gogophono.tools import tensor_frames

        self.tf = tensor_frames

    def test_voigt_round_trip_and_rotation(self):
        values = [1.0, 2.0, 3.0, 0.1, 0.2, 0.3]
        self.assertEqual(self.tf.matrix_to_voigt(self.tf.voigt_to_matrix(values)), values)
        swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float)
        rotated = self.tf.rotate(np.diag([1.0, 2.0, 3.0]), swap)
        np.testing.assert_allclose(np.diag(rotated), [2.0, 1.0, 3.0])

    def test_kappa_in_the_input_frame_follows_the_cif_axes(self):
        import pandas as pd

        folder = self.structure_dir("LaMnO3", _pbnm())
        self.prepare(folder / "POSCAR")
        # an anisotropic kappa along the calculation's (Pnma) axes
        result = symmetry.standardise(_pbnm(), _settings())
        calc_abc = result.structure.lattice.abc
        kappa = {round(l, 2): v for l, v in zip(calc_abc, (1.0, 2.0, 3.0))}
        csv = self.tmp / "kappa_lattice_vs_T.csv"
        pd.DataFrame(
            [[300, 1.0, 2.0, 3.0, 0, 0, 0, 2.0]],
            columns=["T [K]", "k_xx", "k_yy", "k_zz", "k_yz", "k_xz", "k_xy", "k_iso"],
        ).to_csv(csv, index=False)
        written = self.tf.write_voigt_csv_frames(
            csv, folder / "POSCAR", ["k_xx", "k_yy", "k_zz", "k_yz", "k_xz", "k_xy"]
        )
        self.assertEqual({p.name for p in written},
                         {"kappa_lattice_vs_T_ieee.csv", "kappa_lattice_vs_T_input.csv"})
        row = pd.read_csv(self.tmp / "kappa_lattice_vs_T_input.csv").iloc[0]
        # x, y, z of the input frame are the Pbnm a, b, c (5.40, 5.59, 7.69)
        expected = [kappa[l] for l in (5.40, 5.59, 7.69)]
        np.testing.assert_allclose([row.k_xx, row.k_yy, row.k_zz], expected, atol=1e-8)
        self.assertEqual(row.k_iso, 2.0)  # the trace is the same in every frame
        frames = yaml.safe_load((self.tmp / self.tf.FRAMES_RECORD).read_text())
        self.assertEqual(set(frames), {"calc", "ieee", "input"})

    def test_born_tensors_in_every_frame(self):
        import csv as csvlib

        folder = self.structure_dir("LaMnO3", _pbnm())
        self.prepare(folder / "POSCAR")
        born = self.tmp / "BORN"
        eps = "4 0 0 0 5 0 0 0 6"
        born.write_text(f"default\n{eps}\n{eps}\n")
        out = self.tf.write_born_frames(born, folder / "POSCAR")
        rows = list(csvlib.DictReader(open(out)))
        self.assertEqual({r["frame"] for r in rows}, {"calc", "ieee", "input"})
        self.assertEqual({r["quantity"] for r in rows}, {"epsilon_inf", "Z*_1"})
        traces = {
            r["frame"]: float(r["xx"]) + float(r["yy"]) + float(r["zz"])
            for r in rows if r["quantity"] == "epsilon_inf"
        }
        for trace in traces.values():
            self.assertAlmostEqual(trace, 15.0, places=6)

    def test_phonopy_vasp_borns_comment_line_is_the_factor_line(self):
        # phonopy-vasp-born's first line is a comment phonopy takes as the
        # factor line: the dielectric tensor is the line after it
        born = self.tmp / "BORN"
        born.write_text(
            "# epsilon and Z* of atoms 1 2\n4 0 0 0 5 0 0 0 6\n"
            "2 0 0 0 2 0 0 0 2\n-2 0 0 0 -2 0 0 0 -2\n"
        )
        _, epsilon, charges = self.tf.read_born(born)
        self.assertEqual(list(np.diag(epsilon)), [4.0, 5.0, 6.0])
        self.assertEqual(len(charges), 2)

    def test_no_record_no_input_frame(self):
        folder = self.structure_dir("STO", _sto())
        found = self.tf.rotations(folder / "POSCAR")
        self.assertNotIn("input", found)
        self.assertIn("ieee", found)


class SummaryStabilityQuestionTests(_TmpCase):
    def test_only_offered_once_some_structure_has_phonons(self):
        (self.tmp / "MgO" / "0_convergence_test").mkdir(parents=True)
        self.assertFalse(workflow.any_phonons_computed(self.tmp))
        phon = self.tmp / "MgO" / workflow.PHON_DIR_NAME
        phon.mkdir()
        (phon / "FORCE_SETS").write_text("forces")
        self.assertTrue(workflow.any_phonons_computed(self.tmp))


if __name__ == "__main__":
    unittest.main()
