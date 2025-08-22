import numpy as np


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


# Check INCAR:
def check_INCAR(INCAR_path):
    incar_data = parse_incar(INCAR_path)
    print(incar_data.keys())
    print(incar_data.values())
    error_catch(incar_data)


# Check POSCAR
def check_POSCAR(POSCAR_path):
    coords = read_poscar_coords(POSCAR_path)
    no_overlap = check_all_overlaps(coords)

    if no_overlap:
        return True
