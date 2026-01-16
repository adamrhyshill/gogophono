import os
from ase import io
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import MinimumDistanceNN
from pymatgen.analysis.molecule_structure_comparator import MoleculeStructureComparator


from phonopy_workflow.io_menu.file_validation import get_file_path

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
                    print("\n" + "Input file found. Reading data.\n")
                    try:
                        loaded_atoms = io.read(file_path)
                        print("Input file read in as atoms object.\n")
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
            print("Input file read in as atoms object.\n")
            correct_response = True
        except io.formats.UnknownFileTypeError and ValueError:
            print("ERROR! Unsupported file format chosen for input file.\n")
            return

    # returns path
    print("Input file is", file_path)
    print("Atom data loaded.")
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


# pull all conformers out of a solid and put in gas phase box
# good for building single point calcs for Elatt intra and inter
def extract_confs(input_struct):
    file_out = Path(input_struct).stem
    structure = Structure.from_file(input_struct)
    # Build a molecule graph from the periodic structure
    sg = StructureGraph.with_local_env_strategy(structure, MinimumDistanceNN())
    # Extract connected molecular fragments
    fragments = sg.get_subgraphs_as_molecules()

    msc = MoleculeStructureComparator()
    unique_molecules = []
    for mol in fragments:
        if not any(msc.are_equal(mol, u) for u in unique_molecules):
            unique_molecules.append(mol)

    # write all unique molecules
    for i, mol in enumerate(unique_molecules):
        cif_out = str(file_out) + f"_{i}_" + ".cif"
        poscar_out = str(file_out) + f"_{i}_" + ".poscar"
        supercell = mol.get_boxed_structure(30, 30, 30)
        supercell = Structure.to(supercell, fmt="CIF", filename=cif_out)
        supercell = Structure.to(supercell, fmt="poscar", filename=poscar_out)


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


def cif_convert(input_path):
    print("Creating POSCAR from CIF with pymatgen")
    s = Structure.from_file(input_path)
    out_path = Path(input_path).with_name("POSCAR")
    s.to(fmt="poscar", filename=out_path)
    return out_path


def symmetrise_poscar(poscar_path):
    print("DO SOMETHING WITH POSCAR")


#### MAIN PROGRAM, triggers functions
def conversion(batch=False, file_path="", fmt_in="", fmt_out=""):
    # input path
    input_path, atom_data = path_find_and_read(batch, file_path)

    # SELECT OUTPUT FORMAT
    if not batch:
        file_out_name, file_ext = parse_formats(batch)
    else:
        file_out_name = fmt_out
        file_ext = fmt_out

    # FUNCTION TO WRITE DATA INTO OUTPUT
    # ASE can't handle symmetry well - use pymatgen for CIFs
    if input_path.suffix != ".cif":
        file_out = file_write(atom_data, file_out_name, file_ext, input_path)
    # function for pymatgen instead
    else:
        file_out = cif_convert(input_path)
    print("Output file written to ", file_out)

    ## function to check if POSCAR needs to be symmetrized
    # if file_ext == "poscar":
    #    symmetrise_poscar(file_out)
