import os
from ase import io
from pathlib import Path
from pymatgen.core import Structure, Molecule
from tqdm import tqdm
import chmpy
import shutil
from gogophono.tools.file_search import find_files


from gogophono.io_menu.file_validation import get_file_path
from gogophono.io_menu.output import say, progress
from gogophono.io_menu.prompts import ask

## script to convert between common filetypes using ASE
## intended to copy code into ichor for new options


# What ase.io.read raises for a file it cannot turn into a structure. Listed as
# a tuple: UnknownFileTypeError is not a ValueError subclass, and a file with no
# structure in it (e.g. a CIF with a cell but no atom sites) raises a bare,
# message-less StopIteration.
_READ_ERRORS = (io.formats.UnknownFileTypeError, ValueError, StopIteration)


def _read_error_reason(exc):
    """A readable reason for an ``ase.io.read`` failure (see ``_READ_ERRORS``)."""
    if isinstance(exc, StopIteration):
        return "No structure found in the input file."
    if isinstance(exc, io.formats.UnknownFileTypeError):
        return f"Unsupported file format for input file ({exc})."
    return f"Could not read input file: {exc or type(exc).__name__}"


def path_find_and_read(batch=False, file_path=""):
    """Find and read data into ASE atom object

    Returns:
        str : file path for input
        atomdata: ASE atomdata object
    """
    # readable formats for ASE
    read_format = [
        "abinit-gsr",
        "abinit-in",
        "abinit-out",
        "acemolecule-input",
        "acemolecule-out",
        "aims",
        "aims-output",
        "bundletrajectory",
        "castep-castep",
        "castep-cell",
        "castep-geom",
        "castep-md",
        "castep-phonon",
        "cfg",
        "cif",
        "cjson",
        "cmdft",
        "cp2k-dcd",
        "cp2k-restart",
        "crystal",
        "cube",
        "dacapo-text",
        "db",
        "dftb",
        "dlp-history",
        "dlp4",
        "dmol-arc",
        "dmol-car",
        "dmol-incoor",
        "elk",
        "eon",
        "espresso-in",
        "espresso-out",
        "extxyz",
        "gamess-us-out",
        "gamess-us-punch",
        "gaussian-in",
        "gaussian-out",
        "gen",
        "gpaw-out",
        "gpumd",
        "gpw",
        "gromacs",
        "gromos",
        "json",
        "jsv",
        "lammps-data",
        "lammps-dump-binary",
        "lammps-dump-text",
        "magres",
        "mol",
        "mustem",
        "mysql",
        "netcdftrajectory",
        "nomad-json",
        "nwchem-in",
        "nwchem-out",
        "octopus-in",
        "onetep-in",
        "onetep-out",
        "postgresql",
        "prismatic",
        "proteindatabank",
        "qbox",
        "res",
        "rmc6f",
        "sdf",
        "siesta-xv",
        "struct",
        "struct_out",
        "sys",
        "traj",
        "turbomole",
        "turbomole-gradient",
        "v-sim",
        "vasp",
        "vasp-out",
        "vasp-xdatcar",
        "vasp-xml",
        "wout",
        "xsd",
        "xsf",
        "xtd",
        "xyz",
    ]

    if not batch:
        # check file path exists and contains data
        # loop to continue searching until input is accepted
        correct_response = False
        while not correct_response:
            print("Accepted formats are: ", read_format)
            try:
                file_path = get_file_path("file conversion input")
                if os.path.exists(file_path) and os.stat(file_path).st_size > 0:
                    say("\n" + "Input file found. Reading data.\n")
                    try:
                        loaded_atoms = io.read(file_path)
                        say("Input file read in as atoms object.\n")
                        correct_response = True
                    except _READ_ERRORS as exc:
                        print(f"ERROR! {_read_error_reason(exc)}\n")
                        correct_response = False
                else:
                    print(
                        "\n"
                        + "ERROR: Input file not found or is empty. Please check your file path.\n"
                    )
                    correct_response = False
            except OSError:
                print("\nERROR: Critical error with file. Please check your input.\n")
                correct_response = False

    else:
        try:
            loaded_atoms = io.read(file_path)
            say("Input file read in as atoms object.\n")
            correct_response = True
        except _READ_ERRORS as exc:
            # raise rather than return None: the caller unpacks the result, and
            # a batch loop reports the message per file then carries on
            raise ValueError(_read_error_reason(exc)) from exc

    # returns path
    say("Input file is", file_path)
    say("Atom data loaded.")
    return file_path, loaded_atoms


# Formats for output files
def parse_formats():
    """Parses user input for output file format, checks if format is valid, then returns format.

    Returns:
        str: file format for output file
    """
    # writeable formats for ASE - useful lis for Ichor
    write_format = [
        "abinit-in",
        "aims",
        "bundletrajectory",
        "castep-cell",
        "castep-geom",
        "castep-md",
        "cfg",
        "cif",
        "crystal",
        "cube",
        "db",
        "dftb",
        "dlp4",
        "dmol-arc",
        "dmol-car",
        "dmol-incoor",
        "elk-in",
        "eon",
        "eps",
        "espresso-in",
        "extxyz",
        "findsym",
        "gamess-us-in",
        "gaussian-in",
        "gen",
        "gif",
        "gpumd",
        "gromacs",
        "gromos",
        "html",
        "json",
        "jsv",
        "lammps-data",
        "magres",
        "mp4",
        "mustem",
        "mysql",
        "netcdftrajectory",
        "nwchem-in",
        "onetep-in",
        "png",
        "postgresql",
        "pov",
        "prismatic",
        "proteindatabank",
        "py",
        "res",
        "rmc6f",
        "struct",
        "sys",
        "traj",
        "turbomole",
        "v-sim",
        "vasp",
        "vasp-xdatcar",
        "vti",
        "vtu",
        "x3d",
        "xsd",
        "xsf",
        "xtd",
        "xyz",
    ]

    # find file extensions in ASE and build a list to use the correct extension
    file_extensions = []
    for i in write_format:
        if len(io.formats.ioformats[i].extensions) > 0:
            file_extensions.append(str(io.formats.ioformats[i].extensions[0]))
        else:
            file_extensions.append(i)

    # loop to check what format is chosen
    correct_response = False
    print("Accepted formats are: ", write_format)
    while not correct_response:
        try:
            chosen_format = ask("\nPlease select an output file format: ").lower()
            # if it's in the file list - accept and set the extension correctly
            if chosen_format in write_format:
                print("\n" + "Supported format selected.")
                file_index = write_format.index(chosen_format)
                format_ext = file_extensions[file_index]
                correct_response = True
            # if it's in the file extension list, set the file type correctly for ASE
            elif chosen_format in file_extensions:
                format_ext = chosen_format
                file_index = file_extensions.index(chosen_format)
                chosen_format = write_format[file_index]
                print("\n" + "Supported format selected.")
                correct_response = True
            else:
                print(
                    "\n"
                    + "ERROR: Format not supported. Please select a format from "
                    + str(write_format)
                    + "\n"
                )
                correct_response = False
        except OSError:
            print("\nERROR: Critical error with format. Please check your input.\n")
            correct_response = False

    return chosen_format, format_ext


def setup_gas_confs(cif_path):
    """Extract gas conformers for a single cif into its own structure folder.

    Builds ``<cif_parent>/<stem>/Gas_mols`` (a subdirectory within the
    structure subdirectory, matching the solid workflow layout), copies the
    cif in, extracts the gas ``.poscar`` files there, then removes the copied
    cif so it is not picked up again in cif search loops.
    """
    cif_path = Path(cif_path)
    # the structure folder is named after the cif stem. Anchor to the cif's
    # actual location so nested cifs / a different working directory still land
    # in the right place. If the cif already lives inside its stem folder (e.g.
    # a copy left by the solid conversion), reuse it rather than nesting again.
    if cif_path.parent.name == cif_path.stem:
        struct_folder = cif_path.parent
    else:
        struct_folder = cif_path.parent / cif_path.stem
    gas_dir = struct_folder / "Gas_mols"
    dest_name = gas_dir / cif_path.name
    # make folder
    os.makedirs(gas_dir, exist_ok=True)
    # copy the cif that was actually found into its gas folder
    shutil.copy(cif_path, dest_name)
    extract_confs(dest_name)
    # remove cif to tidy and avoid infinite loops
    os.remove(dest_name)


def batch_confs(CIF_dir):
    # search for cifs
    say("scanning all CIFs")
    file_list = find_files(CIF_dir, "cif")
    if file_list:
        for src in tqdm(file_list):
            # skip cif copies that already live inside a structure folder
            # (e.g. left by the solid conversion) to avoid nesting them again
            if src.parent.name == src.stem:
                continue
            setup_gas_confs(src)
    else:
        print("NO CIF FILES FOUND IN DIRECTORY FOR GAS TRANSFORM")


# pull all conformers out of a solid and put in gas phase box
# good for building single point calcs for Elatt intra and inter
def extract_confs(input_struct):
    file_out = Path(input_struct).stem
    c = chmpy.Crystal.from_cif_file(input_struct)
    mols = c.molecule_dict()

    for mol_list in mols.values():
        for i, m in enumerate(mol_list):
            say(i, m)
            xyz_out = Path(input_struct).with_name(
                str(file_out) + f"_{m.molecular_formula}" + f"_{i}" + ".xyz"
            )
            cif_out = Path(input_struct).with_name(str(file_out) + f"_{i}" + ".cif")
            poscar_out = Path(input_struct).with_name(
                str(file_out) + f"_{i}" + ".poscar"
            )
            m.to_xyz_file(xyz_out)
            mol = Molecule.from_file(xyz_out)
            supercell = mol.get_boxed_structure(30, 30, 30)
            # supercell.to(fmt="CIF", filename=cif_out)
            supercell.to(fmt="poscar", filename=poscar_out)


## Write Function
def file_write(atom_data, file_format, file_format_str, input_path):
    """write function, creats output file

    Args:
        atom_data (AtomData): AtomData object from ASE with atom positions and type
        file_format (str): Filename for output file
        file_format_str (str): file extension in case it differs from name in ASE
        input_path (str): path for input file, used to define output path

    Returns:
        string: path to filename for output file, only used for printing
    """
    suffix = "." + file_format_str
    out_path = input_path.with_suffix(suffix)
    # try to write out file
    try:
        io.write(filename=out_path, images=atom_data, format=file_format)
    # check if data missing e.g. making a CIF or vasp file that needs crystal info
    except RuntimeError:
        print("ERROR: there are missing data in your input to convert to this output.")
        print(
            "ERROR: check if your output needs additional data like crystallographic information."
        )
        exit()
    return out_path


def cif_missing_hydrogens(cif_path):
    """Return True if the CIF looks like it is missing its hydrogens.

    Heuristic: a structure that contains carbon but no hydrogen at all is
    almost certainly an organic whose H were never located/refined (very common
    for X-ray CIFs). This deliberately only flags the clear-cut case; a molecule
    missing only *some* of its H is not detectable from composition alone.
    Returns False for anything that cannot be parsed.
    """
    try:
        s = Structure.from_file(cif_path)
    except (ValueError, OSError):
        return False
    symbols = {sp.symbol for sp in s.composition.elements}
    return "C" in symbols and "H" not in symbols


def warn_missing_hydrogens(cif_path):
    """Print a clear warning that ``cif_path`` appears to be missing hydrogens."""
    print(f"\nWARNING: {cif_path} contains carbon but no hydrogen atoms.")
    print("This CIF is very likely missing its hydrogens. Converting it as-is")
    print("produces a POSCAR with incomplete chemistry, so any forces and phonon")
    print("frequencies derived from it will be physically wrong.\n")


def _openbabel():
    """Return the ``pybel`` module, or ``None`` if Open Babel is not installed.

    Open Babel is an optional dependency (it does the valence-based hydrogen
    completion). Import it lazily so the rest of the tool works without it.
    """
    try:
        from openbabel import pybel

        return pybel
    except ImportError:
        return None


def _openbabel_hint():
    """Tell the user how to install Open Babel (needed to add hydrogens)."""
    print("Open Babel is not installed, so hydrogens cannot be added.")
    print(
        "Install it with `pip install openbabel-wheel` "
        "(or `conda install -c conda-forge openbabel`) and try again."
    )


def _csd_available():
    """True if the CSD Python API (``ccdc``) is importable (licensed install)."""
    try:
        import ccdc.io  # noqa: F401

        return True
    except ImportError:
        return False


def _add_h_with_csd(cif_path, out_path):
    """Add missing hydrogens with the CSD Python API, writing a new CIF.

    The CSD engine (``ccdc.crystal.Crystal.add_hydrogens``) works on the crystal
    directly and handles charged, aromatic and delocalised groups far more
    robustly than the Open Babel valence heuristic, so it is preferred when the
    (licensed) ``ccdc`` package is installed. ``mode="missing"`` keeps existing
    hydrogens and only fills the gaps. Returns the number of hydrogens added
    (0 if none were missing).
    """
    from ccdc.io import CrystalReader

    crystal = CrystalReader(str(cif_path))[0]
    before = len(crystal.molecule.atoms)
    crystal.add_hydrogens(mode="missing", add_sites=True)
    added = len(crystal.molecule.atoms) - before
    if added > 0:
        Path(out_path).write_text(crystal.to_string("cif"))
    return added


def _chmpy_cell_matrix(crystal, ref_abc):
    """Return chmpy's unit-cell matrix (rows = a, b, c in Angstrom) or None.

    chmpy's attribute name for the direct matrix varies between versions and it
    may be stored row- or column-wise, so try the likely attributes and both
    orientations, and accept only the one whose row lengths reproduce the CIF's
    cell parameters (``ref_abc``). This keeps us in chmpy's own cartesian frame,
    which is essential for turning chmpy cartesian coordinates back into
    fractional ones.
    """
    import numpy as np

    candidates = []
    for obj in (getattr(crystal, "unit_cell", None), crystal):
        if obj is None:
            continue
        for attr in ("direct", "direct_matrix", "lattice", "cell", "matrix"):
            value = getattr(obj, attr, None)
            if value is not None:
                candidates.append(value)
    for value in candidates:
        try:
            m = np.array(value, dtype=float).reshape(3, 3)
        except (ValueError, TypeError):
            continue
        for oriented in (m, m.T):
            if np.allclose(np.linalg.norm(oriented, axis=1), ref_abc, rtol=2e-2):
                return oriented
    return None


def _unit_cell_molecules(crystal):
    """Return (molecules, source_name) for every molecule in the unit cell.

    Prefer a whole-cell accessor so the reconstructed crystal is complete; fall
    back to ``molecule_dict`` (already used by ``extract_confs``) if needed.
    """
    for name in ("unit_cell_molecules", "symmetry_unique_molecules"):
        fn = getattr(crystal, name, None)
        if callable(fn):
            try:
                mols = list(fn())
            except Exception:
                continue
            if mols:
                return mols, name
    md = getattr(crystal, "molecule_dict", None)
    if callable(md):
        flat = []
        for group in md().values():
            flat.extend(group)
        return flat, "molecule_dict"
    return [], None


def _symmetry_unique_molecules(crystal):
    """Return (molecules, source_name) for the asymmetric-unit molecules, or
    (None, None) if chmpy can't provide them.

    Hydrogenating just these and regenerating the rest by symmetry keeps the
    space group exact -- crucial for rotatable H (hydroxyls, methyls) whose
    torsion Open Babel would otherwise pick inconsistently on each symmetry copy.
    """
    for name in ("symmetry_unique_molecules", "asymmetric_unit_molecules"):
        fn = getattr(crystal, name, None)
        if callable(fn):
            try:
                mols = list(fn())
            except Exception:
                continue
            if mols:
                return mols, name
    return None, None


def _expand_positions(frac, ops, lattice):
    """Apply fractional symmetry ops to ``frac`` positions, returning the full
    orbit with coincident images (special positions) de-duplicated.
    """
    import numpy as np

    matrix = lattice.matrix
    out = []
    for op in ops:
        for fc in frac:
            nf = np.mod(op.operate(fc), 1.0)
            duplicate = False
            for existing in out:
                delta = nf - existing
                delta -= np.round(delta)  # nearest periodic image
                if np.linalg.norm(delta @ matrix) < 0.5:  # < 0.5 Angstrom
                    duplicate = True
                    break
            if not duplicate:
                out.append(nf)
    return out


# Neutral valences used to work out how many H each heavy atom is missing.
_STANDARD_VALENCE = {
    5: 3,  # B
    6: 4,  # C
    7: 3,  # N
    8: 2,  # O
    9: 1,  # F
    14: 4,  # Si
    15: 3,  # P
    16: 2,  # S
    17: 1,  # Cl
    35: 1,  # Br
    53: 1,  # I
}


def _molecule_add_h(molecule, pybel):
    """Add hydrogens to one isolated chmpy molecule with Open Babel.

    Returns ``(element_symbols, cartesian_coords, n_added, residual_charge)``.
    Working on the isolated molecule (no crystal packing) avoids spurious
    intermolecular bonds, and coordinates stay in chmpy's cartesian frame.

    Open Babel's plain ``AddHydrogens()`` fills each atom's *implicit* H count,
    but perception of a coordinate-only, H-deficient molecule leaves that count
    at 0 (it repairs the under-coordination with formal charges instead). So the
    deficiency is computed here from the perceived bond orders
    (``standard valence - explicit valence``) and set explicitly before adding H.

    ``residual_charge`` sums the formal charges that adding H will *not* cancel
    (a charge on a site with no deficiency, e.g. a quaternary ammonium). These
    are genuine fixed charges rather than deficiency artefacts, so the caller can
    warn that the neutral-valence model may give the wrong H count.
    """
    import os as _os
    import tempfile
    from pymatgen.core.periodic_table import Element

    fd, tmp = tempfile.mkstemp(suffix=".xyz")
    _os.close(fd)
    try:
        molecule.to_xyz_file(tmp)
        ob = next(pybel.readfile("xyz", tmp))
    finally:
        _os.remove(tmp)

    before = ob.OBMol.NumAtoms()
    residual_charge = 0
    for atom in ob.atoms:
        oba = atom.OBAtom
        z = oba.GetAtomicNum()
        if z == 1:
            continue
        deficiency = _STANDARD_VALENCE.get(z, 0) - oba.GetExplicitValence()
        # a formal charge on a site that will get no H is a genuine fixed charge
        # (e.g. quaternary N+), not a deficiency artefact that H addition cancels.
        if oba.GetFormalCharge() != 0 and deficiency <= 0:
            residual_charge += oba.GetFormalCharge()
        # set every heavy atom explicitly so already-complete atoms (deficiency
        # <= 0) don't pick up spurious H from perception-assigned implicit counts.
        oba.SetFormalCharge(0)
        oba.SetImplicitHCount(max(int(round(deficiency)), 0))
    ob.OBMol.AddHydrogens()

    symbols, coords = [], []
    for atom in ob.atoms:
        symbols.append(Element.from_Z(atom.atomicnum).symbol)
        coords.append(tuple(atom.coords))
    return symbols, coords, ob.OBMol.NumAtoms() - before, residual_charge


def _h_positions_ok(structure):
    """True if every H sits at a bonding distance (~0.6-1.3 A) from a heavy atom.

    A failure means the reassembled coordinates are inconsistent (most likely a
    cartesian-frame mismatch), so the result should be discarded rather than
    written out as a physically wrong structure.
    """
    for site in structure:
        if site.specie.symbol != "H":
            continue
        neighbours = structure.get_neighbors(site, 1.3)
        if not any(
            n.specie.symbol != "H" and 0.6 <= n.nn_distance <= 1.3 for n in neighbours
        ):
            return False
    return True


def _hydrogenate_crystal(cif_path, pybel):
    """Build an H-complete pymatgen Structure for a molecular-crystal CIF.

    Every original atom is kept exactly where the CIF has it, and only the new
    hydrogens are appended, so the result overlays the input. The H are found by
    hydrogenating the asymmetric-unit molecules and expanding them with the
    crystal's symmetry operations (so rotatable-H torsions stay symmetric across
    copies), then each new H is attached next to its nearest original heavy atom.
    Falls back to hydrogenating every unit-cell molecule if chmpy cannot provide
    the asymmetric unit.

    Returns ``(structure, n_added)``, or None if hydrogens could not be added
    safely (nothing missing or a non-physical result).
    """
    import numpy as np
    import chmpy
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    reference = Structure.from_file(str(cif_path))
    ref_abc = np.array(reference.lattice.abc)

    crystal = chmpy.Crystal.from_cif_file(str(cif_path))
    cell = _chmpy_cell_matrix(crystal, ref_abc)
    if cell is None:
        print(f"{cif_path.name}: could not read a consistent unit cell; skipping.")
        return None
    inv_cell = np.linalg.inv(cell)

    # Prefer the asymmetric unit (+ symmetry expansion); fall back to whole cell.
    molecules, _ = _symmetry_unique_molecules(crystal)
    expand = molecules is not None
    if not expand:
        molecules, _ = _unit_cell_molecules(crystal)
    if not molecules:
        print(f"{cif_path.name}: chmpy found no molecules; skipping.")
        return None

    # collect only the NEWLY added H (Open Babel appends them after the original
    # atoms, so they are the last ``n`` of each molecule), in fractional coords.
    new_h_frac = []
    charged = False
    per_molecule = []  # (n_added, heavy-atom formula) for a consistency check
    for molecule in molecules:
        symbols, coords, n, residual = _molecule_add_h(molecule, pybel)
        charged = charged or residual != 0
        per_molecule.append((n, tuple(sorted(s for s in symbols if s != "H"))))
        if n > 0:
            new_h_frac.extend(list(np.array(coords[-n:]) @ inv_cell))

    if charged:
        print(
            f"WARNING: {cif_path.name} contains a molecule with a net formal "
            "charge that adding hydrogens cannot neutralise (e.g. a quaternary or "
            "ionic centre). The neutral-valence model may give the wrong hydrogen "
            "count here -- inspect the result, or use the CSD engine if available."
        )

    # chemically identical molecules (same heavy-atom formula) must gain the same
    # number of H. If not, Open Babel perceived a bond order inconsistently
    # between the copies (typically a double bond read as single), so the result
    # is untrustworthy -- refuse to write rather than corrupt the structure.
    counts_by_formula = {}
    for n, formula in per_molecule:
        counts_by_formula.setdefault(formula, set()).add(n)
    if any(len(counts) > 1 for counts in counts_by_formula.values()):
        print(
            f"{cif_path.name}: identical molecules received different hydrogen "
            "counts, so bond-order perception is unreliable here (often a double "
            "bond read as single). Not writing; inspect manually or use the CSD "
            "engine."
        )
        return None

    if not new_h_frac:
        say(f"{cif_path.name}: no missing hydrogens")
        return None

    # spread the asymmetric-unit H over the whole cell by symmetry so every copy
    # gets identical (symmetry-consistent) hydrogen positions.
    if expand:
        ops = SpacegroupAnalyzer(reference, symprec=0.01).get_symmetry_operations(
            cartesian=False
        )
        new_h_frac = _expand_positions(new_h_frac, ops, reference.lattice)

    # keep every original atom untouched; attach each H next to its nearest
    # original heavy atom (wrapping by whole lattice vectors only, which preserves
    # both the coordinates and the space group) so the output overlays the input.
    structure = reference.copy()
    heavy_idx = [i for i, s in enumerate(reference) if s.specie.symbol != "H"]
    heavy_frac = reference.frac_coords[heavy_idx]
    matrix = reference.lattice.matrix
    for hf in new_h_frac:
        delta = heavy_frac - hf
        delta -= np.round(delta)  # nearest periodic image of each heavy atom
        nearest = int(np.argmin(np.linalg.norm(delta @ matrix, axis=1)))
        hf_adj = hf - np.round(hf - heavy_frac[nearest])
        structure.append("H", hf_adj, coords_are_cartesian=False)

    if not _h_positions_ok(structure):
        print(
            f"{cif_path.name}: added hydrogens are not at bonding distances "
            "(likely a coordinate-frame mismatch); not writing. Add H manually."
        )
        return None

    added = len(structure) - len(reference)
    return structure, added


def _write_symmetrised_cif(
    structure, out_path, original_cif, tolerances=(0.05, 0.1, 0.2, 0.3)
):
    """Write ``structure`` to ``out_path`` as a CIF symmetrised to its space group.

    The Open Babel reassembly produces a P1 cell; this recovers the crystal
    symmetry and writes the reduced (asymmetric-unit + symmetry-ops) CIF. The
    target is the input's space group -- its heavy-atom framework is unchanged, so
    that symmetry is exactly supported; only the added H sit slightly off the
    symmetry positions. The position tolerance is therefore widened through
    ``tolerances`` until the input's space group is recovered (stopping there so
    the framework symmetry caps it and it can't over-symmetrise). Reports the
    result and, if the space group still can't be recovered, writes the best match
    with a warning. Falls back to a plain P1 CIF if symmetry analysis fails.
    """
    from pymatgen.io.cif import CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    name = Path(out_path).name

    # the target: the input crystal's space group (compared by number, which is
    # setting-independent, unlike the Hermann-Mauguin symbol).
    try:
        original = Structure.from_file(str(original_cif))
        target = SpacegroupAnalyzer(original, symprec=tolerances[0])
        target_no = target.get_space_group_number()
        target_sym = target.get_space_group_symbol()
    except Exception:
        target_no = target_sym = None

    chosen = None  # (symprec, symbol, number) that matches the target
    fallback = None  # first successful analysis, used if nothing matches
    for symprec in tolerances:
        try:
            sga = SpacegroupAnalyzer(structure, symprec=symprec)
            number = sga.get_space_group_number()
            symbol = sga.get_space_group_symbol()
        except Exception:
            continue
        if fallback is None:
            fallback = (symprec, symbol, number)
        if target_no is None or number == target_no:
            chosen = (symprec, symbol, number)
            break

    use = chosen or fallback
    if use is None:
        print(f"{name}: symmetry analysis failed; writing P1 instead.")
        structure.to(filename=str(out_path), fmt="cif")
        return

    symprec, symbol, number = use
    try:
        CifWriter(structure, symprec=symprec).write_file(str(out_path))
    except Exception as exc:
        print(f"{name}: could not write symmetrised CIF ({exc}); writing P1 instead.")
        structure.to(filename=str(out_path), fmt="cif")
        return

    if target_no is not None and number != target_no:
        print(
            f"{name}: best match was {symbol} (tolerance {symprec} A), but the "
            f"input was {target_sym}; the added hydrogens broke the symmetry beyond "
            "the tolerance range. Inspect the result."
        )
    else:
        say(f"{name}: symmetrised to space group {symbol} (tolerance {symprec} A)")


def add_hydrogens_to_cif(cif_path, out_path=None, symmetrise=False):
    """Add missing hydrogens to a molecular-crystal CIF, writing a new CIF.

    Uses the CSD Python API (``ccdc``) when it is installed, since it hydrogenates
    the crystal directly and handles charged/aromatic groups robustly. Otherwise
    it falls back to Open Babel: Open Babel cannot hydrogenate the packed crystal
    (it perceives bonds across the whole cell, so neighbouring molecules satisfy
    each atom's valence and nothing is added), so chmpy extracts the molecules,
    Open Babel fills their valences in isolation (catching partial deficiency such
    as a few deleted O-H as well as wholly absent H), and the new H are added to
    the original structure in place -- every original atom is kept exactly where
    the CIF has it so the output overlays the input.

    With ``symmetrise=True`` the Open Babel output is instead written reduced to
    its space group (asymmetric unit + symmetry ops); note this standardises the
    cell so it may no longer overlay the input. The default (P1) preserves the
    exact coordinates. The CSD engine always writes in the crystal's space group.

    The original file is never modified; when hydrogens are added the result is
    written to ``out_path`` (default ``<stem>_H.cif`` beside the input). Returns
    that path, or "" when nothing was added, no engine is available, or the
    reconstruction could not be validated.

    NOTE: the Open Babel fallback assumes neutral atoms and validated geometry
    (heavy-atom count and H bond distances), but always inspect the output before
    using it for production; charged/zwitterionic groups in particular can be
    mis-protonated (a warning is printed when one is detected).
    """
    cif_path = Path(cif_path)
    if out_path is None:
        out_path = cif_path.with_name(cif_path.stem + "_H.cif")

    # Prefer the CSD engine when it is licensed/installed.
    if _csd_available():
        try:
            added = _add_h_with_csd(cif_path, out_path)
        except Exception as exc:  # a CSD failure shouldn't abort a batch
            print(f"CSD hydrogen addition failed for {cif_path.name}: {exc}")
        else:
            if added <= 0:
                say(f"{cif_path.name}: no missing hydrogens")
                return ""
            say(f"{cif_path.name}: added {added} hydrogens (CSD) -> {out_path.name}")
            return out_path
        # CSD raised -- fall through to the Open Babel path below.

    pybel = _openbabel()
    if pybel is None:
        _openbabel_hint()
        return ""

    try:
        result = _hydrogenate_crystal(cif_path, pybel)
    except Exception as exc:  # chmpy/OB/pymatgen failures shouldn't abort a batch
        print(f"Could not add hydrogens to {cif_path.name}: {exc}")
        return ""

    if not result:
        return ""
    structure, added = result
    if symmetrise:
        # reduce to the space group (standardises the cell; may not overlay).
        _write_symmetrised_cif(structure, out_path, cif_path)
    else:
        # keep the exact original coordinates (P1) so the output overlays.
        structure.to(filename=str(out_path), fmt="cif")
    say(f"{cif_path.name}: added {added} hydrogens -> {Path(out_path).name}")
    return out_path


def _confirm(prompt):
    """Minimal y/n prompt (kept local to avoid importing the menu layer)."""
    while True:
        response = ask(prompt).strip().lower()
        if response == "y":
            return True
        if response == "n":
            return False
        print("Invalid input. Please enter 'y' or 'n'.")


def cif_convert(input_path, interactive=False, add_hydrogens=None, standardise=False):
    """Write a POSCAR beside ``input_path`` from a CIF (or magnetic .mcif).

    With ``standardise`` the cell is symmetrised and written in the standard
    setting the structure's settings ask for, keeping any magnetic moments the
    file carries (see :func:`gogophono.tools.symmetry.prepare_structure`);
    otherwise it is written exactly as pymatgen reads it. Returns the POSCAR
    path, or "" for a file that could not be read. A structure that cannot be
    standardised raises :class:`~gogophono.tools.symmetry.SymmetryError`.
    """
    say("Creating POSCAR from CIF with pymatgen")
    input_path = Path(input_path)
    original_path = input_path
    # flag CIFs that look like they are missing hydrogens; in interactive mode
    # offer to add them programmatically and convert the fixed CIF instead.
    # A caller that already asked (to keep all its questions before any file
    # is written) passes the answer as add_hydrogens instead.
    if cif_missing_hydrogens(input_path):
        if add_hydrogens is None:
            warn_missing_hydrogens(input_path)
            add_hydrogens = interactive and _confirm(
                "Add hydrogens programmatically now? (y/n): "
            )
        if add_hydrogens:
            fixed = add_hydrogens_to_cif(input_path)
            if fixed:
                input_path = Path(fixed)
    try:
        s = Structure.from_file(input_path)
    except ValueError:
        print(f"Error with CIF file {input_path}")
        print("Skipping file")
        return ""
    out_path = input_path.with_name("POSCAR")
    if standardise:
        from gogophono.tools import symmetry

        # the declared space group is read from the file as given (a
        # hydrogenated copy may have been written in P1)
        symmetry.prepare_structure(out_path, structure=s, source=original_path)
    else:
        s.to(fmt="poscar", filename=out_path)
    return out_path


def tidy_cifs(root_dir, symmetrise=False):
    """Add missing hydrogens to every CIF found under ``root_dir`` (recursive).

    The hydrogen engine (CSD if licensed, otherwise Open Babel) does the
    detection via valence filling, so *partial* deficiency -- e.g. a few deleted
    O-H -- is caught too, not just CIFs with no hydrogens at all. For each CIF
    that gains hydrogens a ``<stem>_H.cif`` is written beside it; originals are
    left untouched, and CIFs that are already complete (or produced by a previous
    tidy run) are skipped.

    By default (Open Babel path) the output keeps the input's exact coordinates
    (P1) so it overlays the original; pass ``symmetrise=True`` to instead reduce
    each output to its space group (which standardises the cell).
    """
    file_list = find_files(root_dir, "cif")
    if not file_list:
        print("No CIF files found under", root_dir)
        return

    # adding hydrogens needs an engine (CSD or Open Babel), so check once up
    # front rather than printing the hint for every single file.
    if not _csd_available() and _openbabel() is None:
        _openbabel_hint()
        return

    checked = fixed = complete = 0
    for cif in progress(file_list):
        # skip outputs from a previous tidy run so reruns don't stack _H_H...
        if cif.stem.endswith("_H"):
            continue
        checked += 1
        if add_hydrogens_to_cif(cif, symmetrise=symmetrise):
            fixed += 1
        else:
            complete += 1

    print(
        f"\nTidy complete: {checked} CIFs checked, {fixed} hydrogenated, "
        f"{complete} already complete or unreadable."
    )


def symmetrise_poscar(poscar_path):
    print("DO SOMETHING WITH POSCAR")


#### MAIN PROGRAM, triggers functions
def conversion(batch=False, file_path="", fmt_in="", fmt_out="", standardise=False):
    # standardise: CIFs only - see cif_convert
    # input path. ASE cannot read a magnetic CIF (.mcif); pymatgen reads it
    # below, so a batch skips the ASE read for one
    if batch and Path(file_path).suffix.lower() == ".mcif":
        input_path, atom_data = Path(file_path), None
    else:
        input_path, atom_data = path_find_and_read(batch, file_path)

    # SELECT OUTPUT FORMAT
    if not batch:
        file_out_name, file_ext = parse_formats()
    else:
        file_out_name = fmt_out
        file_ext = fmt_out

    # FUNCTION TO WRITE DATA INTO OUTPUT
    # ASE can't handle symmetry well - use pymatgen for CIFs
    if input_path.suffix.lower() not in (".cif", ".mcif"):
        file_out = file_write(atom_data, file_out_name, file_ext, input_path)
    # function for pymatgen instead
    else:
        file_out = cif_convert(
            input_path, interactive=not batch, standardise=standardise
        )
    if len(str(file_out)) > 0:
        say("Output file written to ", file_out)
    else:
        say("File skipped")

    ## function to check if POSCAR needs to be symmetrized
    # if file_ext == "poscar":
    #    symmetrise_poscar(file_out)
