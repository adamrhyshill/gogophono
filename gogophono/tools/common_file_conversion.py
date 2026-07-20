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

## script to convert between common filetypes using ASE
## intended to copy code into ichor for new options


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
                    except io.formats.UnknownFileTypeError and ValueError:
                        print("ERROR! Unsupported file format chosen for input file.\n")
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
        except io.formats.UnknownFileTypeError and ValueError:
            print("ERROR! Unsupported file format chosen for input file.\n")
            return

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
            chosen_format = input("\nPlease select an output file format: ").lower()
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


def add_hydrogens_to_cif(cif_path, out_path=None):
    """Add missing hydrogens to a CIF with Open Babel, writing a new CIF.

    Open Babel fills each atom's valence, so this catches *partial* deficiency
    (e.g. a couple of deleted O-H) as well as wholly absent hydrogens. The
    original file is never modified; if any H are added they are written to
    ``out_path`` (default ``<stem>_H.cif`` next to the input).

    Returns the path to the new CIF when hydrogens were added, or "" when none
    were needed, when Open Babel is unavailable, or on a read/perception failure.

    NOTE: Open Babel infers H positions by filling atomic valences from the bonds
    it perceives. For molecular crystals this is reliable for molecules lying
    wholly inside the unit cell, but it can misplace or miss H on molecules that
    straddle a cell boundary. Always inspect the result before using it.
    """
    pybel = _openbabel()
    if pybel is None:
        _openbabel_hint()
        return ""

    cif_path = Path(cif_path)
    if out_path is None:
        out_path = cif_path.with_name(cif_path.stem + "_H.cif")

    try:
        mol = next(pybel.readfile("cif", str(cif_path)))
    except (StopIteration, OSError):
        print(f"Could not read {cif_path} with Open Babel; skipping.")
        return ""

    before = mol.OBMol.NumAtoms()
    mol.OBMol.AddHydrogens()
    added = mol.OBMol.NumAtoms() - before
    if added == 0:
        say(f"{cif_path.name}: no missing hydrogens")
        return ""

    mol.write("cif", str(out_path), overwrite=True)
    say(f"{cif_path.name}: added {added} hydrogens -> {Path(out_path).name}")
    return out_path


def _confirm(prompt):
    """Minimal y/n prompt (kept local to avoid importing the menu layer)."""
    while True:
        response = input(prompt).strip().lower()
        if response == "y":
            return True
        if response == "n":
            return False
        print("Invalid input. Please enter 'y' or 'n'.")


def cif_convert(input_path, interactive=False):
    say("Creating POSCAR from CIF with pymatgen")
    input_path = Path(input_path)
    # flag CIFs that look like they are missing hydrogens; in interactive mode
    # offer to add them programmatically and convert the fixed CIF instead.
    if cif_missing_hydrogens(input_path):
        warn_missing_hydrogens(input_path)
        if interactive and _confirm("Add hydrogens programmatically now? (y/n): "):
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
    s.to(fmt="poscar", filename=out_path)
    return out_path


def tidy_cifs(root_dir):
    """Add missing hydrogens to every CIF found under ``root_dir`` (recursive).

    Open Babel does the detection here (via valence filling), so *partial*
    deficiency -- e.g. a few deleted O-H -- is caught too, not just CIFs with no
    hydrogens at all. For each CIF that gains hydrogens a ``<stem>_H.cif`` is
    written beside it; originals are left untouched, and CIFs that are already
    complete (or produced by a previous tidy run) are skipped.
    """
    file_list = find_files(root_dir, "cif")
    if not file_list:
        print("No CIF files found under", root_dir)
        return

    # detecting missing hydrogens (partial or total) needs Open Babel, so check
    # once up front rather than printing the hint for every single file.
    if _openbabel() is None:
        _openbabel_hint()
        return

    checked = fixed = complete = 0
    for cif in progress(file_list):
        # skip outputs from a previous tidy run so reruns don't stack _H_H...
        if cif.stem.endswith("_H"):
            continue
        checked += 1
        if add_hydrogens_to_cif(cif):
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
def conversion(batch=False, file_path="", fmt_in="", fmt_out=""):
    # input path
    input_path, atom_data = path_find_and_read(batch, file_path)

    # SELECT OUTPUT FORMAT
    if not batch:
        file_out_name, file_ext = parse_formats()
    else:
        file_out_name = fmt_out
        file_ext = fmt_out

    # FUNCTION TO WRITE DATA INTO OUTPUT
    # ASE can't handle symmetry well - use pymatgen for CIFs
    if input_path.suffix != ".cif":
        file_out = file_write(atom_data, file_out_name, file_ext, input_path)
    # function for pymatgen instead
    else:
        file_out = cif_convert(input_path, interactive=not batch)
    if len(str(file_out)) > 0:
        say("Output file written to ", file_out)
    else:
        say("File skipped")

    ## function to check if POSCAR needs to be symmetrized
    # if file_ext == "poscar":
    #    symmetrise_poscar(file_out)
