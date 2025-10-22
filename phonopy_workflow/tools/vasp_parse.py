import math
import re
import os
import numpy as np
import shutil
from pathlib import Path
from phonopy_workflow.io_menu.file_validation import validate_file

from importlib_resources import files
silent = True


def parse_incar(filepath):
    incar_dict = {}
    with open(filepath, "r", encoding="utf-8") as file:
        for raw_line in file:
            # Strip out comments (`#` or `!`) and handle multiple segments via `;`
            comment_split = raw_line.split("#")[0].split("!")[0].strip()
            if not comment_split:
                continue

            segments = [seg.strip() for seg in comment_split.split(";") if seg.strip()]
            for segment in segments:
                if "=" in segment:
                    key, value = segment.split("=", 1)
                    key = key.strip().upper()
                    value = value.strip()

                    # Try to convert value to number or list
                    if " " in value:
                        tokens = value.split()
                        try:
                            value = [
                                (
                                    float(tok)
                                    if "." in tok
                                    else int(tok) if tok.isdigit() else tok
                                )
                                for tok in tokens
                            ]
                        except ValueError:
                            pass  # Fallback to list of strings
                    else:
                        try:
                            value = int(value)
                        except ValueError:
                            try:
                                value = float(value)
                            except ValueError:
                                pass  # Keep as string

                    incar_dict[key] = value
    return incar_dict

# extract k_points from existing file
def parse_k_points(filepath):
    with open(filepath, 'r') as file:
        lines = file.readlines()
        # extract kpoints on line 3
        target_line = lines[3]
        int_list = [int(x) for x in target_line.split()]
        return int_list


def error_catch(incar_data):
    if (
        incar_data.get("LHFCALC") in [".TRUE.", True]
        and str(incar_data.get("ALGO")).upper() == "FAST"
    ):
        print(
            "Hybrid functional calculation with FAST algorithm selected, swap to NORMAL to avoid issues"
        )


def read_poscar_coords(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()

    scale = float(lines[1].strip())
    lattice = (
        np.array([list(map(float, line.strip().split())) for line in lines[2:5]])
        * scale
    )

    atom_counts = list(map(int, lines[6].strip().split()))
    coord_type = lines[7].strip().lower()
    total_atoms = sum(atom_counts)
    coord_lines = lines[8 : 8 + total_atoms]

    coords = np.array(
        [list(map(float, line.strip().split()[:3])) for line in coord_lines]
    )
    if coord_type.startswith("d"):  # Direct coordinates
        coords = np.dot(coords, lattice)
    return coords


def check_all_overlaps(coords, tol=1e-3):
    n_atoms = len(coords)
    overlaps = []

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < tol:
                overlaps.append((i + 1, j + 1, dist))

    if overlaps:
        print(f"Found {len(overlaps)} overlapping atom pairs within {tol} Å:\n")
        for i, j, d in overlaps:
            print(f"  Atoms {i} and {j} are {d:.6f} Å apart")
        return False
    else:
        print("No overlapping atoms found.")
        return True


## Create POTCAR for POSCAR
def create_potcar(poscar_path):
    # find atom types in file - read line 6
    poscar = open(poscar_path, "r")
    pos_data = poscar.readlines()
    ### hardcoded for line 6 in POSCAR
    atom_line = pos_data[5].split()

    sim_dir = Path(poscar_path).parent
    # location for combined POTCAR to save
    potcar_path = Path(sim_dir / "POTCAR")
    # check if exists, delete if it does
    if potcar_path.exists():
        potcar_path.unlink()
    # open file for combining POTCARs
    potcar_file = open(potcar_path, "a")

    # specify POTCAR directory location - READ FROM LOCATION IN YAML
    ######
    potcar_dir = Path("/opt/software/RI/apps/VASP/5.4.4-iomkl-2020.02/pseudopotentials/potpaw_PBE.54/")
    #####

    # copy POTCARs to folder
    for i in range(len(atom_line)):
        # lookup POTCAR by atom type in location
        atom_str = atom_line[i]
        # path to main pseudopotential folder POTCAR
        potcar_src = Path(potcar_dir / atom_str / "POTCAR")
        # path to simulation directory POTCAR
        potcar_dest = Path(sim_dir / atom_str)
        
        ### will need to handle multiple results if a few POTCAR types exist for a single atom
        try:
            # copy file to location
            shutil.copy(potcar_src, potcar_dest)
        except PermissionError:
            # remove files in case of overwrite
            potcar_dest.unlink(missing_ok=True)
        except FileNotFoundError:
            # rename to _sv
            atom_str = atom_line[i] + "_sv"
            # path to main pseudopotential folder POTCAR
            potcar_src = Path(potcar_dir / atom_str / "POTCAR")
            # copy file to location
            shutil.copy(potcar_src, potcar_dest)

        # read POTCAR for each atom
        potcar_read = open(potcar_dest, "r")
        pot_data = potcar_read.readlines()
        potcar_read.close()
        # remove files
        potcar_dest.unlink(missing_ok=True)
        # write POTCAR data to combined POTCAR
        potcar_file.writelines(pot_data)
    potcar_file.close()

# Check INCAR:
def check_incar(incar_path):
    incar_data = parse_incar(incar_path)
    print(incar_data.keys())
    print(incar_data.values())
    error_catch(incar_data)


# Check POSCAR
def check_poscar(poscar_path):
    coords = read_poscar_coords(poscar_path)
    no_overlap = check_all_overlaps(coords)

    if no_overlap:
        return True


# TODO: Read magnetisation from OSZICAR file (if present).
def read_ibzkpt(file_path=r"IBZKPT"):
    # Read k-point coordinates and weights from IBZKPT files.

    k_points = None

    with open(file_path, "r") as input_reader:
        # Skip comment line.

        next(input_reader)

        # Read number of k-points.

        n_kpt = int(next(input_reader).strip())

        # Check that the k-point positions are given in terms of the reciprocal lattice.

        if next(input_reader).strip()[0] != "R":
            raise Exception(
                'Error: IBZKPT file "{0}" does not appear to specify k-point coordinates in terms of the reiprocal lattice.'.format(
                    file_path
                )
            )

        # Read k-point coordinates and weights.

        k_pts = []

        for i in range(0, n_kpt):
            elements = next(input_reader).strip().split()

            k_pts.append(
                (
                    np.array([float(item) for item in elements[:3]], dtype=np.float64),
                    int(elements[3]),
                )
            )

    # Return the numbers of reducible and irreducible k-points on the sampling mesh along with the coordinates and weights of the sampling points.

    return (len(k_pts), sum(w for _, w in k_pts), k_pts)


def read_outcar(file_path=r"OUTCAR"):
    external_pressure_regex = re.compile(
        r"external\s+pressure\s*=\s*(?P<p_ext>[+-]?\d+\.\d+)"
    )

    elapsed_time_regex = re.compile(r"Elapsed time \(sec\)\:\s*(?P<t_elapsed>\d+\.\d+)")
    p_ext, t_elapsed = None, None
    job_ok = False

    with open(file_path, "r") as input_reader:
        for line in input_reader:
            match = external_pressure_regex.search(line)

            if match:
                p_ext = float(match.group("p_ext"))

            else:
                match = elapsed_time_regex.search(line)

                if match:
                    t_elapsed = float(match.group("t_elapsed"))

                else:
                    if line.strip().startswith("Voluntary context switches:"):
                        job_ok = True
                        break

    if job_ok:
        return (p_ext, t_elapsed)
    else:
        return None


def read_oszicar(file_path=r"OSZICAR"):
    # Read an OSZICAR file and return the total energy and number of electronic steps in each ionic step.
    e0_regex = re.compile(r"E0\s*=\s*(?P<e_0>[+-]?(\d+)?(\.\d*)?(E[+-]?\d+)?)")
    num_steps_regex = re.compile(r"^[A-Z]{3}:\s*(?P<step_num>\d+)")

    total_energies, scf_step_counts = [], []

    with open(file_path, "r") as input_reader:
        step_num_prev = 0

        for line in input_reader:
            match = num_steps_regex.search(line)

            if match:
                step_num = int(match.group("step_num"))

                if step_num < step_num_prev:
                    scf_step_counts.append(step_num_prev)
                    step_num_prev = 0

                assert step_num == step_num_prev + 1

                step_num_prev = step_num

            match = e0_regex.search(line)

            if match:
                e_0 = float(match.group("e_0"))

                total_energies.append(e_0)

        if step_num_prev > 0:
            scf_step_counts.append(step_num_prev)

    assert len(total_energies) == len(scf_step_counts)

    return (total_energies, scf_step_counts)


def get_default_cutoffs_from_potcar(file_path=r"POTCAR"):
    default_cutoff_regex = re.compile(
        "ENMAX  =  (?P<enmax>\d+\.\d+); ENMIN  =  (?P<enmin>\d+\.\d+) eV"
    )
    max_enmin, max_enmax = 0.0, 0.0

    with open(file_path, "r") as input_reader:
        for line in input_reader:
            if "ENMAX" in line:
                match = default_cutoff_regex.search(line)

                if match:
                    max_enmin = max(max_enmin, float(match.group("enmin")))

                    max_enmax = max(max_enmax, float(match.group("enmax")))
                else:
                    raise Exception(
                        'Error: Unable to parse cutoffs line in POTCAR file "{0}".'.format(
                            file_path
                        )
                    )

    if not (max_enmin > 0.0 and max_enmax > 0.0):
        raise Exception(
            'Error: Unable to extract ENMIN/ENMAX values from POTCAR file "{0}".'.format(
                file_path
            )
        )

    return (max_enmin, max_enmax)


def get_reciprocal_lattice_vectors_from_poscar(file_path=r"POSCAR"):
    # Read lattice vectors from POSCAR file.

    a_v = None

    with open(file_path, "r") as input_reader:
        # Skip header row.

        next(input_reader)

        # Read scale factor.

        scale_factor = float(next(input_reader).strip())

        # Read lattice vectors.

        a_v = [
            np.array(
                [
                    scale_factor * float(item)
                    for item in next(input_reader).strip().split()[:3]
                ],
                dtype=np.float64,
            )
            for _ in range(0, 3)
        ]

    a1, a2, a3 = a_v

    # Calculate reciprocal lattice vectors.

    b_v = [
        2.0 * math.pi * (np.cross(a2, a3) / np.dot(a1, np.cross(a2, a3))),
        2.0 * math.pi * (np.cross(a3, a1) / np.dot(a2, np.cross(a3, a1))),
        2.0 * math.pi * (np.cross(a1, a2) / np.dot(a3, np.cross(a1, a2))),
    ]

    # Caculate norms.

    b_norm = [np.linalg.norm(v) for v in b_v]

    return (b_v, b_norm)


def generate_kpoint_meshes(b_v, b_norm, k_spacing_max, k_spacing_min, eq_tol=1.0e-5):
    # Index the reciprocal lattice vectors from longest to shortest.

    temp = [(i, norm) for i, norm in enumerate(b_norm)]

    temp.sort(key=lambda item: item[1], reverse=True)

    i1, i2, i3 = [i for i, _ in temp]

    # Generate k-point meshes.

    kpt_meshes = []

    # Calculate minimum and maximum number of subdivisions along the longest reciprocal lattice vector.

    min_num_div = max(1, int(math.ceil(b_norm[i1]) / k_spacing_max))

    max_num_div = max(min_num_div, int(math.ceil(b_norm[i1] / k_spacing_min)))

    for n1 in range(min_num_div, max_num_div):
        min_spacing = b_norm[i1] / n1

        if math.fabs(b_norm[i2] - b_norm[i1]) < eq_tol:
            n2 = n1
        else:
            n2 = int(math.floor(b_norm[i2] / min_spacing))

            n2 = max(n2, 1)

        if math.fabs(b_norm[i3] - b_norm[i2]) < eq_tol:
            n3 = n2
        else:
            n3 = int(math.floor(b_norm[i3] / min_spacing))

            n3 = max(n3, 1)

        if b_norm[i2] / n2 < k_spacing_max and b_norm[i3] / n3 < k_spacing_max:
            mesh = [None, None, None]

            mesh[i1] = n1
            mesh[i2] = n2
            mesh[i3] = n3

            kpt_meshes.append(mesh)

    # For each mesh, calculate the k-point density.

    b1, b2, b3 = b_v

    # Scalar triple product: V = |(a x b).c|.

    bz_vol = math.fabs(np.dot(np.cross(b1, b2), b3))

    for i, (n1, n2, n3) in enumerate(kpt_meshes):
        kpt_meshes[i] = (n1, n2, n3, (n1 * n2 * n3) / bz_vol)

    return kpt_meshes

def write_k_points(path, k_points, name):
    # make file with KPOINTS name
    k_path = path.with_name(name)

    # check if file exists and delete if so
    if validate_file(k_path, silent):
        k_path.unlink()
    
    # open file for writing
    k_file = open(k_path,"a")

    k_file.write("Automatic Mesh\n")
    k_file.write("0\n")
    k_file.write("Monkhorst-Pack\n")
    k_file.write(f"{k_points[0]}  {k_points[1]}  {k_points[2]} \n")
    k_file.write("0  0  0 \n")

def write_incar(path, cutoff, name, stage):
    # template directory for scripts to copy
    template_dir = files("phonopy_workflow") / "templates" / "vasp_inputs"
    # copy initial INCAR - WILL NEED TO UPDATE THIS FOR GENERALITY
    if stage == "conv":
        template_incar_path = Path(template_dir / "INCAR_conv_mat")
    elif stage == "opt":
        template_incar_path = Path(template_dir / "INCAR_opt_mat")
    
    incar_data = parse_incar(template_incar_path)
    incar_data["ENCUT"] = cutoff

    # make file called name
    incar_path = path.with_name(name)

    # check if file exists and delete if so
    if validate_file(incar_path, silent):
        incar_path.unlink()
    
    # write INCAR with converged encut value
    with open(incar_path, 'w') as file:
        for key, value in incar_data.items():
            file.write(f'{key}={value}\n')

def check_complete(file_path = r"OUTCAR"):
    """
    Inspects an OUTCAR file and (crudely!) determines whether a VASP job has finished cleanly.
    
    Params:
       file_path -- path to an OUTCAR-format file (default: OUTCAR)
    
    Returns:
       Number of ionic steps N if the calculation completed, or -1 otherwise.
    """
    
    # If file_path does not exist, assume VASP failed to start.
    
    if not os.path.isfile(file_path):
        return -1
    
    num_steps = 0
    
    if os.path.isfile(file_path):
        with open(file_path, 'r') as input_reader:
            for line in input_reader:
               if "LOOP+" in line:
                   # Identify ionic steps by the "LOOP+" string.
                   
                   num_steps += 1
               
               elif "Voluntary context switches" in line:
                   # Unless a user does something strange this string _should_ only appear in the last line of the OUTCAR.
                   
                   return num_steps
    
    return -1