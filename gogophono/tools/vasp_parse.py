import math
import re
import os
import numpy as np
import shutil
import warnings
import argparse
from pathlib import Path
from gogophono.io_menu.file_validation import validate_file
from gogophono.io_menu.config import get_config
from gogophono.io_menu.config import get_template_dir
from gogophono.io_menu.mode import get_struct_mode
from gogophono.io_menu.magnetism import get_magnetism
from gogophono.io_menu.output import ok, say
from gogophono.tools import potcar_select

from importlib_resources import files

silent = True


def format_incar_value(value):
    """Render a parsed INCAR value back into native VASP syntax.

    ``parse_incar`` turns a space-separated field (e.g. ``LDAUL = -1 -1 -1``)
    into a Python list. Writing that list straight through an f-string would emit
    ``LDAUL=[-1, -1, -1]`` (or ``['-1', '-1', '-1']``), which VASP cannot parse -
    it reports ``IERR=5, Found N=0 data items``. Join list/tuple values with
    spaces so multi-valued tags (LDAUL/LDAUU/LDAUJ, MAGMOM, ...) round-trip as
    real INCAR arrays; scalars pass through unchanged.
    """
    if isinstance(value, (list, tuple)):
        return " ".join(str(item) for item in value)
    return str(value)


def incar_change(incar_path, incar_tags_change, incar_values_change, add_missing=False):
    """Set (or remove) INCAR tags in-place.

    A value of ``None`` removes the tag from the INCAR (a no-op if it is
    absent). This is used to strip a conflicting ``NPAR`` whenever ``NCORE`` is
    set: VASP honours only one of the two, so leaving both aborts the run with
    ``M_divide: can not subdivide N nodes by M`` when they disagree.

    By default only tags already in the INCAR are replaced. ``add_missing``
    appends absent ones instead - for tags a run genuinely needs that the
    templates do not carry (e.g. POTIM / NFREE for finite differences).
    """
    incar_dict = parse_incar(incar_path)
    changed = False
    for tag, value in zip(incar_tags_change, incar_values_change):
        if value is None:
            # delete the tag if present; silently ignore an absent tag
            if incar_dict.pop(tag, None) is not None:
                changed = True
        elif tag in incar_dict or add_missing:
            incar_dict[tag] = value
            changed = True
        else:
            print("NO MATCHING TAG FOUND IN INCAR - CURRENTLY ONLY REPLACES VALUES")

    if changed:
        # check if file exists and delete if so
        if validate_file(incar_path, silent):
            incar_path.unlink()

        # rewrite the INCAR with the updated tags
        with open(incar_path, "w") as file:
            for key, value in incar_dict.items():
                file.write(f"{key}={format_incar_value(value)}\n")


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


def count_atoms(poscar_path):
    """Total number of atoms in a POSCAR/CONTCAR (sum of the species-count line).

    Handles VASP5 (species names on line 6, counts on line 7) and VASP4 (counts
    on line 6) by trying each candidate counts line in turn.
    """
    with open(poscar_path, "r") as handle:
        lines = handle.readlines()
    for index in (6, 5):  # 0-based: VASP5 counts (line 7) then VASP4 counts (line 6)
        try:
            counts = [int(token) for token in lines[index].split()]
        except (ValueError, IndexError):
            continue
        if counts:
            return sum(counts)
    raise ValueError(f"Could not read atom counts from {poscar_path}")


# extract k_points from existing file
def parse_k_points(filepath):
    with open(filepath, "r") as file:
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
        ok("No overlapping atoms found.")
        return True


def create_potcar(poscar_path):
    """Build the POTCAR for a POSCAR from the configured ``pot_dir``.

    One potential per species on the POSCAR's element line (line 6, VASP5),
    in that order. Which potential each element gets is VASP's recommendation
    for the set/functional in ``pot_dir`` and the accuracy chosen in the menu
    (see :mod:`gogophono.tools.potcar_select`). Returns True on success; on a
    missing potential returns False and leaves no POTCAR behind, so a rerun
    does not mistake a partial one for a finished one.
    """
    with open(poscar_path, "r") as poscar:
        atom_line = poscar.readlines()[5].split()

    potcar_path = Path(poscar_path).parent / "POTCAR"
    config = get_config()
    potcar_dir = Path(config["pot_dir"])
    names = potcar_select.potentials_for(atom_line, config)

    pieces = []
    for element, name in zip(atom_line, names):
        potcar_src = potcar_dir / name / "POTCAR"
        try:
            # bytes: concatenate the files exactly as distributed
            pieces.append(potcar_src.read_bytes())
        except OSError:
            print(f"No POTCAR for {element}: {potcar_src} not found.")
            potcar_path.unlink(missing_ok=True)
            return False

    potcar_path.write_bytes(b"".join(pieces))
    check_functional(potcar_path.with_name("INCAR"), potcar_path)
    return True


def check_functional(incar_path, potcar_path=None):
    """Warn when an INCAR's functional does not suit its POTCAR's potentials.

    VASP recommends PBE potentials for PBE and every other GGA, meta-GGA and
    hybrid, and LDA potentials only for LDA (wiki, "Choosing
    pseudopotentials"). Silent unless both files exist and disagree; each kind
    of mismatch is printed once per session, so a batch does not repeat it.
    Returns the warning text, or None.
    """
    incar_path = Path(incar_path)
    potcar_path = Path(potcar_path) if potcar_path else incar_path.with_name("POTCAR")
    if not (incar_path.is_file() and potcar_path.is_file()):
        return None
    message = potcar_select.functional_mismatch(
        parse_incar(incar_path), potcar_select.potcar_functionals(potcar_path)
    )
    if message:
        potcar_select.report_once(
            f"WARNING: {message} (first seen in {incar_path.parent})", key=message
        )
    return message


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


# Elements that commonly carry a local magnetic moment, with a sensible
# starting |MAGMOM| (Bohr magnetons) for a spin-polarised VASP run.
# Values follow the pymatgen/Materials Project defaults.
magnetic_elements = {
    "Sc": 5.0, "Ti": 5.0, "V": 5.0, "Cr": 5.0, "Mn": 5.0,
    "Fe": 5.0, "Co": 5.0, "Ni": 5.0, "Cu": 5.0,
    "Nb": 5.0, "Mo": 5.0, "Ru": 5.0, "Rh": 5.0, "W": 5.0,
    "Ce": 5.0, "Pr": 5.0, "Nd": 5.0, "Sm": 5.0, "Eu": 10.0,
    "Gd": 7.0, "Tb": 5.0, "Dy": 5.0, "Ho": 5.0, "Er": 5.0,
    "U": 5.0, "Np": 5.0, "Pu": 5.0,
}


# Check POSCAR for potentially magnetic elements
def check_magnetic(poscar_path):
    """
    Flag whether a structure is *potentially* magnetic based on its
    composition. A POSCAR contains no spin data, so this is a composition
    heuristic (matching how pymatgen/Materials Project seed MAGMOM), not a
    definitive result -- the converged moment must be read from OSZICAR/OUTCAR.

    Returns:
        (is_magnetic, magmom) where is_magnetic is a bool and magmom is a list
        of starting moments, one per atom in POSCAR species order, ready to
        write to INCAR.
    """
    with open(poscar_path, "r") as poscar:
        pos_data = poscar.readlines()

    # line 6: species, line 7: counts
    atom_types = pos_data[5].split()
    atom_counts = list(map(int, pos_data[6].split()))

    magnetic_species = [a for a in atom_types if a in magnetic_elements]
    is_magnetic = len(magnetic_species) > 0

    # per-atom MAGMOM in POSCAR species order (0.6 default for the rest)
    magmom = []
    for atom, count in zip(atom_types, atom_counts):
        magmom.extend([magnetic_elements.get(atom, 0.6)] * count)

    if is_magnetic:
        print(
            f"Potentially magnetic: found {', '.join(magnetic_species)}. "
            "Setting ISPIN=2 and MAGMOM."
        )
    else:
        print("No common magnetic elements found; likely non-magnetic.")

    return is_magnetic, magmom


def magnetism_tags(poscar_path):
    """The ISPIN / MAGMOM tags for an INCAR computing ``poscar_path``.

    Returns a dict of tag -> value, where None means "remove the tag", and an
    empty dict when the template's own settings should stand. In order:

    * the global magnetism setting "off" forces non-magnetic (ISPIN=1, no
      MAGMOM) for every structure;
    * otherwise a magnetic order stored for the structure (from structure.yaml
      or a magnetic CIF, see :mod:`gogophono.tools.symmetry`) is used: its
      per-site moments, or non-magnetic for 'magmom: off';
    * otherwise the composition heuristic decides, as before: "on" always
      spin-polarises with the seeded MAGMOM, "auto" only when a usually
      magnetic element is present.
    """
    from gogophono.tools import symmetry

    magnetism = get_magnetism()
    if magnetism == "off":
        # note the mat templates default to ISPIN=2, so it is set explicitly
        return {"ISPIN": 1, "MAGMOM": None}
    if not validate_file(poscar_path, silent):
        return {}
    order = symmetry.stored_order(poscar_path)
    if order is not None and order.magnetic is False:
        say("Magnetism switched off for this structure (structure.yaml).")
        return {"ISPIN": 1, "MAGMOM": None}
    if order is not None and order.magnetic and order.moments is not None:
        say("MAGMOM from the structure's stored magnetic order.")
        return {"ISPIN": 2, "MAGMOM": format_magmom(order.moments)}
    is_magnetic, magmom = check_magnetic(poscar_path)
    if magnetism == "on" or is_magnetic:
        return {"ISPIN": 2, "MAGMOM": format_magmom(magmom)}
    return {}


def _is_true(value):
    return str(value).strip().strip(".").upper() in ("TRUE", "T")


def _poscar_symbols(poscar_path):
    """The element line of a VASP 5 POSCAR (POTCAR order), or None."""
    try:
        with open(poscar_path, "r", encoding="utf-8") as handle:
            lines = [handle.readline() for _ in range(6)]
    except OSError:
        return None
    symbols = lines[5].split()
    if not symbols or symbols[0][0].isdigit():
        return None
    return [s.split("_")[0].split("/")[0] for s in symbols]


def hubbard_tags(poscar_path, incar_data=None):
    """The DFT+U tags for an INCAR computing ``poscar_path``.

    The values were decided once for the structure when it was standardised
    (see :func:`gogophono.tools.symmetry.hubbard_values`: the Materials Project
    U for oxides and fluorides by default) and are read back from its record,
    so every stage of a structure uses the same U. Returns {} when no U applies,
    when the structure has no record (set up before +U was automatic), or when
    ``incar_data`` (the template) already switches LDAU on - a template you
    set up by hand is left alone.
    """
    from gogophono.tools import symmetry

    if incar_data is not None and _is_true(incar_data.get("LDAU", False)):
        return {}
    record = symmetry.stored_record(poscar_path) if validate_file(poscar_path, silent) else None
    values = (record or {}).get("hubbard_u")
    symbols = _poscar_symbols(poscar_path) if values else None
    if not values or not symbols:
        return {}
    return {
        "LDAU": ".TRUE.",
        "LDAUTYPE": 2,
        "LDAUL": " ".join("2" if s in values else "-1" for s in symbols),
        "LDAUU": " ".join(f"{values.get(s, 0.0):g}" for s in symbols),
        "LDAUJ": " ".join("0" for _ in symbols),
        # d-electron mixing, needed for a stable +U run
        "LMAXMIX": 4,
    }


def supercell_magmom(unit_poscar, supercell_poscar):
    """Per-atom MAGMOM for a (displaced) supercell built from ``unit_poscar``.

    A stored magnetic order is carried over atom by atom, so an
    antiferromagnetic pattern survives; without one the composition heuristic
    seeds the supercell as before.
    """
    from gogophono.tools import symmetry

    moments = symmetry.map_moments_to_supercell(unit_poscar, supercell_poscar)
    if moments is None:
        _, moments = check_magnetic(supercell_poscar)
    return moments


def format_magmom(magmom):
    """Compress a per-atom MAGMOM list into VASP's 'n*value' shorthand."""
    groups = []
    for value in magmom:
        if groups and groups[-1][1] == value:
            groups[-1][0] += 1
        else:
            groups.append([1, value])
    return " ".join(f"{count}*{value}" for count, value in groups)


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


def read_outcar_energy(file_path=r"OUTCAR"):
    """Return the final total energy, energy(sigma->0) in eV, from an OUTCAR.

    Reads the value from the last ionic step. Returns None if the run did not
    finish cleanly (no "Voluntary context switches" line) or no energy was
    found, so callers never use an energy from an incomplete run.
    """
    energy_regex = re.compile(
        r"energy\(sigma->0\)\s*=\s*(?P<e>[+-]?\d+\.\d+)"
    )
    energy = None
    completed = False

    with open(file_path, "r") as input_reader:
        for line in input_reader:
            match = energy_regex.search(line)
            if match:
                energy = float(match.group("e"))
            elif "Voluntary context switches" in line:
                completed = True
                break

    return energy if completed else None


def read_eigenval(file_path=r"EIGENVAL"):
    """Eigenvalues and occupancies from an EIGENVAL file.

    Returns ``(energies, occupancies)`` as flat lists covering every
    (k-point, band, spin) state, or None if the file cannot be parsed.

    The per-band lines carry the band index, then one energy per spin channel,
    then one occupancy per spin channel - three columns for a non-spin-polarised
    run and five for a spin-polarised one - so the split is worked out from the
    column count rather than by reading ISPIN from the header.
    """
    energies, occupancies = [], []

    try:
        with open(file_path, "r") as input_reader:
            # the header is six lines; the sixth holds NELECT, NKPTS and NBANDS
            lines = input_reader.readlines()
    except OSError:
        return None

    for line in lines[6:]:
        fields = line.split()
        # k-point lines (4 columns) and blank separators carry no eigenvalues
        if len(fields) < 3 or (len(fields) - 1) % 2 != 0:
            continue
        n_spin = (len(fields) - 1) // 2
        try:
            values = [float(field) for field in fields[1:]]
        except ValueError:
            continue
        energies.extend(values[:n_spin])
        occupancies.extend(values[n_spin:])

    if not energies:
        return None
    return energies, occupancies


def get_band_gap(file_path=r"EIGENVAL", occ_tol=0.5):
    """Band gap (eV) from the occupancies in an EIGENVAL file.

    Returns ``(gap, vbm, cbm)`` - the gap, the valence band maximum and the
    conduction band minimum - or None if the file cannot be read.

    A state counts as occupied when its occupancy is above ``occ_tol`` of the
    largest occupancy in the file, which sidesteps VASP's differing conventions
    for spin-polarised and non-spin-polarised runs. The gap is the highest
    occupied energy subtracted from the lowest unoccupied one, and is clamped at
    zero: partially filled bands crossing the Fermi level put the VBM above the
    CBM, and a zero gap is exactly what that means (the system is metallic).
    """
    result = read_eigenval(file_path)
    if result is None:
        return None
    energies, occupancies = result

    max_occ = max(occupancies)
    if not max_occ > 0.0:
        return None
    threshold = occ_tol * max_occ

    occupied = [e for e, occ in zip(energies, occupancies) if occ > threshold]
    empty = [e for e, occ in zip(energies, occupancies) if occ <= threshold]
    if not occupied or not empty:
        # every band filled or none at all - too few bands to place a gap
        return None

    vbm, cbm = max(occupied), min(empty)
    return max(0.0, cbm - vbm), vbm, cbm


def get_band_gap_from_dir(calc_dir):
    """Band gap from the completed VASP run in ``calc_dir``; see :func:`get_band_gap`.

    A static run leaves EIGENVAL beside its inputs, while a relaxation runs in
    Opt-XXX subfolders, so the last of those holds the converged bands. Returns
    ``(gap, vbm, cbm)``, or None if no readable EIGENVAL is there.
    """
    calc_dir = Path(calc_dir)

    result = get_band_gap(calc_dir / "EIGENVAL")
    if result is not None:
        return result

    opt_dirs = sorted(d for d in calc_dir.glob("Opt-*") if d.is_dir())
    for opt_dir in reversed(opt_dirs):
        result = get_band_gap(opt_dir / "EIGENVAL")
        if result is not None:
            return result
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


def read_oszicar_magnetisation(file_path=r"OSZICAR"):
    """
    Read the total cell magnetisation from each ionic step of an OSZICAR.

    Returns a list of the 'mag=' values, one per ionic step. Each entry is a
    float for collinear (ISPIN=2) runs or a list [mx, my, mz] for non-collinear
    runs. Returns an empty list if no magnetisation is present (e.g. an ISPIN=1
    run), which itself indicates a non-spin-polarised calculation.
    """
    mag_regex = re.compile(r"mag=\s*(?P<mag>[-+.\dEe\s]+?)\s*$")

    magnetisations = []
    with open(file_path, "r") as input_reader:
        for line in input_reader:
            match = mag_regex.search(line.rstrip())
            if match:
                values = [float(v) for v in match.group("mag").split()]
                magnetisations.append(values[0] if len(values) == 1 else values)

    return magnetisations


def read_outcar_magnetisation(file_path=r"OUTCAR"):
    """
    Parse per-ion magnetic moments from the final 'magnetization (x)' block of
    an OUTCAR (collinear ISPIN=2 runs).

    Returns a list of per-ion total moments (Bohr magnetons) from the last such
    block, or an empty list if none is present.
    """
    with open(file_path, "r") as input_reader:
        lines = input_reader.readlines()

    # locate the last 'magnetization (x)' block (OUTCAR writes one per step)
    block_start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("magnetization (x)"):
            block_start = i

    if block_start is None:
        return []

    # walk the block: ion rows begin with an integer index, 'tot' ends it
    moments = []
    for line in lines[block_start:]:
        stripped = line.strip()
        parts = stripped.split()
        if parts and parts[0].isdigit():
            moments.append(float(parts[-1]))
        elif stripped.startswith("tot") and moments:
            break

    return moments


def check_magnetic_output(sim_dir=".", tol=0.1, silent=False, require_complete=True):
    """
    Confirm from completed VASP outputs whether a material is actually magnetic.

    Uses the total cell moment from OSZICAR and, when available, per-ion moments
    from OUTCAR. The cell is called magnetic if the final total moment or any
    per-ion moment exceeds `tol` (Bohr magnetons). Ordering is inferred from the
    per-ion moments: opposite signs summing to ~0 => antiferromagnetic;
    opposite signs with a net moment => ferrimagnetic; otherwise ferromagnetic.

    If `require_complete` is True the OUTCAR is first checked with
    `check_complete`; if the run did not finish cleanly the moments are not
    trusted and 'magnetic' is returned as None.

    Returns a dict:
    {'magnetic', 'total_moment', 'per_ion', 'ordering', 'complete'}.
    """
    sim_dir = Path(sim_dir)
    oszicar = sim_dir / "OSZICAR"
    outcar = sim_dir / "OUTCAR"

    # only trust the numbers if the run actually finished
    complete = check_complete(outcar) != -1
    if require_complete and not complete:
        if not silent:
            print(
                "VASP run did not complete cleanly (OUTCAR incomplete); "
                "magnetisation not trusted."
            )
        return {
            "magnetic": None,
            "total_moment": None,
            "per_ion": [],
            "ordering": "unknown",
            "complete": False,
        }

    total_moment = None
    if validate_file(oszicar, silent=True):
        mags = read_oszicar_magnetisation(oszicar)
        if mags:
            total_moment = mags[-1]

    per_ion = []
    if validate_file(outcar, silent=True):
        per_ion = read_outcar_magnetisation(outcar)

    # collapse the total moment to a scalar magnitude (handles non-collinear)
    if total_moment is None:
        total_scalar = None
    elif isinstance(total_moment, list):
        total_scalar = float(np.linalg.norm(total_moment))
    else:
        total_scalar = abs(total_moment)

    max_ion = max((abs(m) for m in per_ion), default=0.0)

    magnetic = (total_scalar is not None and total_scalar > tol) or max_ion > tol

    ordering = "non-magnetic"
    if magnetic:
        ordering = "ferromagnetic"
        has_up = any(m > tol for m in per_ion)
        has_down = any(m < -tol for m in per_ion)
        if has_up and has_down:
            if total_scalar is not None and total_scalar < tol:
                ordering = "antiferromagnetic"
            else:
                ordering = "ferrimagnetic"

    if not silent:
        if total_moment is None and not per_ion:
            print("No magnetisation data found (non-spin-polarised run?).")
        else:
            print(f"Total cell moment: {total_moment} muB")
            if per_ion:
                print(f"Per-ion moments (tot): {per_ion}")
            print(f"Magnetic: {magnetic} ({ordering})")

    return {
        "magnetic": magnetic,
        "total_moment": total_moment,
        "per_ion": per_ion,
        "ordering": ordering,
        "complete": complete,
    }


def get_default_cutoffs_from_potcar(file_path=r"POTCAR"):
    default_cutoff_regex = re.compile(
        r"ENMAX  =  (?P<enmax>\d+\.\d+); ENMIN  =  (?P<enmin>\d+\.\d+) eV"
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


def get_lattice_lengths_from_poscar(file_path=r"POSCAR"):
    """Real-space lattice vector lengths (Angstrom) from a POSCAR/CONTCAR.

    Applies the POSCAR scale line: a positive value is a direct linear scale,
    while a negative value is a target cell volume (VASP's convention), which is
    converted to the equivalent linear factor. Returns ``[|a|, |b|, |c|]`` -
    used to size a phonon supercell so each axis reaches a target length.
    """
    with open(file_path, "r") as input_reader:
        # skip the comment line, then read the scale factor
        next(input_reader)
        scale = float(next(input_reader).strip())
        vecs = [
            np.array(
                [float(item) for item in next(input_reader).strip().split()[:3]],
                dtype=np.float64,
            )
            for _ in range(3)
        ]

    if scale < 0:
        # negative scale == target volume; convert to a linear scale factor
        cell_volume = abs(np.dot(vecs[0], np.cross(vecs[1], vecs[2])))
        scale = (abs(scale) / cell_volume) ** (1.0 / 3.0)

    return [float(np.linalg.norm(scale * v)) for v in vecs]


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


# VASP's tetrahedron methods (ISMEAR = -4 / -5) abort with "Tetrahedron method
# fails for NKPT<4" when the irreducible wedge of the mesh holds fewer than four
# k-points. High-symmetry cells hit this on the coarsest convergence meshes -
# primitive fcc Si on Gamma-centred 2x2x2 has only 3 (Gamma, X, L).
TETRAHEDRON_ISMEARS = (-4, -5)
TETRAHEDRON_MIN_KPOINTS = 4


def count_irreducible_kpoints(poscar_path, mesh):
    """Irreducible k-points of a Gamma-centred ``mesh`` (VASP's NKPT).

    Uses spglib with time-reversal symmetry, as VASP does. A magnetic order
    stored for the structure (see :mod:`gogophono.tools.symmetry`) is taken into
    account by telling up and down spins apart. Returns None when spglib is
    unavailable or the POSCAR cannot be read.
    """
    try:
        import spglib
        from ase.io import read
        from gogophono.tools import symmetry
    except ImportError:
        return None
    try:
        atoms = read(str(poscar_path), format="vasp")
        numbers = symmetry.typed_numbers(poscar_path, atoms.numbers)
        cell = (atoms.cell.array, atoms.get_scaled_positions(), numbers)
        # spglib 2.x warns about its legacy error handling on every call
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            mapping, _ = spglib.get_ir_reciprocal_mesh(
                [int(n) for n in mesh], cell, is_shift=[0, 0, 0]
            )
    except Exception:
        return None
    return int(len(np.unique(mapping)))


def drop_tetrahedron_unsafe_meshes(kpt_meshes, poscar_path, incar_path):
    """Remove k-meshes too coarse for a tetrahedron-method (ISMEAR -4/-5) run.

    ``kpt_meshes`` are ``(n1, n2, n3, rho)`` tuples from
    :func:`generate_kpoint_meshes`. When the INCAR does not use the tetrahedron
    method, or the irreducible count cannot be computed, every mesh is kept.
    Returns ``(kept, dropped)`` so callers can report what was skipped.
    """
    try:
        ismear = parse_incar(incar_path).get("ISMEAR")
    except OSError:
        return list(kpt_meshes), []
    if ismear not in TETRAHEDRON_ISMEARS:
        return list(kpt_meshes), []

    kept, dropped = [], []
    for mesh in kpt_meshes:
        n_irr = count_irreducible_kpoints(poscar_path, mesh[:3])
        if n_irr is not None and n_irr < TETRAHEDRON_MIN_KPOINTS:
            dropped.append(mesh)
        else:
            kept.append(mesh)
    return kept, dropped


def write_k_points(path, k_points, name):
    # make file with KPOINTS name
    k_path = path.with_name(name)

    # check if file exists and delete if so
    if validate_file(k_path, silent):
        k_path.unlink()

    # Gamma-centred, matching the meshes the convergence test (run_conv.py) ran
    # on. An even Monkhorst-Pack mesh is shifted off Gamma, which breaks the
    # symmetry of hexagonal and fcc lattices (VASP warns "k-point grid is not
    # commensurate to the symmetry of the lattice") and is not the mesh that was
    # converged; odd meshes are identical under either scheme.
    with open(k_path, "w") as k_file:
        k_file.write("Automatic Mesh\n")
        k_file.write("0\n")
        k_file.write("Gamma\n")
        k_file.write(f"{k_points[0]}  {k_points[1]}  {k_points[2]} \n")
        k_file.write("0  0  0 \n")


def write_incar(path, cutoff, name, stage, cores=12, nodes=1):
    # operation mode ('mol'/'mat') comes from the central control point. When the
    # user left the mode on "auto", refresh it from the structure about to be
    # computed (the POSCAR written alongside this INCAR) so the correct mol/mat
    # template is chosen for THIS calculation, regardless of the default. A switch
    # is worth flagging prominently; an unchanged/verbose note goes through say().
    from gogophono.tools.mode_detect import resolve_auto_mode

    poscar_path = path.with_name("POSCAR")
    mode, note, changed = resolve_auto_mode(poscar_path)
    if note:
        (print if changed else say)(note)
    # template directory for scripts to copy
    template_dir = get_template_dir()
    # copy initial INCAR - WILL NEED TO UPDATE THIS FOR GENERALITY
    if stage == "conv":
        if mode == "mol":
            template_incar_path = Path(template_dir / "INCAR_conv_mol")
        elif mode == "mat":
            template_incar_path = Path(template_dir / "INCAR_conv_mat")
    elif stage == "opt":
        if mode == "mol":
            template_incar_path = Path(template_dir / "INCAR_opt_mol")
        elif mode == "mat":
            template_incar_path = Path(template_dir / "INCAR_opt_mat")
    elif stage == "phon":
        # static single-point INCAR for phonopy force calculations
        if mode == "mol":
            template_incar_path = Path(template_dir / "INCAR_phon_mol")
        elif mode == "mat":
            template_incar_path = Path(template_dir / "INCAR_phon_mat")

    incar_data = parse_incar(template_incar_path)
    incar_data["ENCUT"] = cutoff

    # decide spin polarisation / MAGMOM (see magnetism_tags) and DFT+U
    # (see hubbard_tags)
    tags = dict(magnetism_tags(poscar_path))
    tags.update(hubbard_tags(poscar_path, incar_data))
    for tag, value in tags.items():
        if value is None:
            incar_data.pop(tag, None)
        else:
            incar_data[tag] = value

    # make file called name
    incar_path = path.with_name(name)

    # check if file exists and delete if so
    if validate_file(incar_path, silent):
        incar_path.unlink()

    # write INCAR with converged encut value
    with open(incar_path, "w") as file:
        for key, value in incar_data.items():
            file.write(f"{key}={format_incar_value(value)}\n")

    # the stages copy their POTCAR in before writing the INCAR, so this is
    # where the two first meet (no-op while there is no POTCAR yet)
    check_functional(incar_path)

    # set NCORE to a divisor of the total MPI ranks (cores * nodes) and drop any
    # NPAR (VASP honours only one of the two; leaving a stale NPAR aborts the run
    # with "M_divide: can not subdivide N nodes by M"). Imported lazily to avoid
    # a module-level import cycle with hpc_scripts.
    import gogophono.io_menu.hpc_scripts as hpc

    incar_change(
        incar_path, ["NCORE", "NPAR"], [hpc.compute_ncore(cores, nodes), None]
    )


def read_outcar_max_force(file_path=r"OUTCAR"):
    """Maximum residual force on any atom (eV/Angstrom) from an OUTCAR.

    Reads the last ``TOTAL-FORCE (eV/Angst)`` block - the forces at the final
    ionic step - and returns ``(max_force, drift)`` where ``max_force`` is the
    largest force magnitude over all atoms and ``drift`` is the magnitude of the
    net force on the cell (the ``total drift`` line VASP prints just below the
    block). A well-relaxed structure has a small max force (below EDIFFG) and a
    negligible drift. Returns ``(None, None)`` if no force block is found.
    """
    max_force = None
    drift = None

    with open(file_path, "r") as input_reader:
        lines = input_reader.readlines()

    # locate the last 'TOTAL-FORCE' block (one per ionic step)
    block_start = None
    for i, line in enumerate(lines):
        if "TOTAL-FORCE" in line:
            block_start = i

    if block_start is None:
        return None, None

    # the block is: header, a '----' rule, then one 'x y z fx fy fz' row per
    # atom, closed by another '----' rule
    forces = []
    row = block_start + 2
    while row < len(lines):
        stripped = lines[row].strip()
        if stripped.startswith("-") or not stripped:
            break
        fields = stripped.split()
        if len(fields) < 6:
            break
        try:
            fx, fy, fz = (float(fields[3]), float(fields[4]), float(fields[5]))
        except ValueError:
            break
        forces.append(math.sqrt(fx * fx + fy * fy + fz * fz))
        row += 1

    if forces:
        max_force = max(forces)

    # the 'total drift' line follows the closing rule
    for line in lines[row:]:
        if "total drift" in line.lower():
            nums = [float(tok) for tok in re.findall(r"[+-]?\d+\.\d+", line)]
            if len(nums) >= 3:
                dx, dy, dz = nums[:3]
                drift = math.sqrt(dx * dx + dy * dy + dz * dz)
            break

    return max_force, drift


def read_poscar_cell(file_path=r"POSCAR"):
    """Cell geometry of a POSCAR/CONTCAR.

    Returns a dict with the scaled lattice vectors (``cell``), the vector
    lengths ``a``/``b``/``c`` (Angstrom), the cell angles ``alpha``/``beta``/
    ``gamma`` (degrees) and the cell ``volume`` (Angstrom^3). The POSCAR scale
    line is applied the same way as :func:`get_lattice_lengths_from_poscar`
    (a negative value is a target volume rather than a linear factor).
    """
    with open(file_path, "r") as input_reader:
        next(input_reader)  # comment line
        scale = float(next(input_reader).strip())
        vecs = np.array(
            [
                [float(item) for item in next(input_reader).strip().split()[:3]]
                for _ in range(3)
            ],
            dtype=np.float64,
        )

    if scale < 0:
        cell_volume = abs(np.dot(vecs[0], np.cross(vecs[1], vecs[2])))
        scale = (abs(scale) / cell_volume) ** (1.0 / 3.0)

    cell = scale * vecs
    a, b, c = (float(np.linalg.norm(v)) for v in cell)

    def _angle(v1, v2):
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        return float(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))))

    alpha = _angle(cell[1], cell[2])
    beta = _angle(cell[0], cell[2])
    gamma = _angle(cell[0], cell[1])
    volume = float(abs(np.dot(cell[0], np.cross(cell[1], cell[2]))))

    return {
        "cell": cell,
        "a": a,
        "b": b,
        "c": c,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "volume": volume,
    }


def check_k_points(kpoints_path):
    """Print and sanity-check a KPOINTS file.

    Reports the sampling scheme and the mesh subdivisions, and flags the common
    problems: an unreadable file, a non-positive subdivision, or an explicit
    k-list (which this workflow's automatic-mesh helpers do not write). Returns
    the mesh as a list of ints, or None if it could not be read.
    """
    try:
        with open(kpoints_path, "r") as handle:
            lines = handle.readlines()
    except OSError as exc:
        print(f"Could not read KPOINTS: {exc}")
        return None

    if len(lines) < 4:
        print("KPOINTS file is too short to be valid (expected at least 4 lines).")
        return None

    comment = lines[0].strip()
    try:
        n_kpts = int(lines[1].split()[0])
    except (ValueError, IndexError):
        print("KPOINTS line 2 (number of k-points) is not an integer.")
        return None
    scheme = lines[2].strip()

    print(f"Comment      : {comment}")
    if n_kpts != 0:
        print(
            f"Mode         : explicit k-point list ({n_kpts} points). This "
            "workflow writes automatic Gamma-centred meshes (line 2 = 0); an "
            "explicit list will not be updated by the convergence tools."
        )
        return None

    print(f"Scheme       : {scheme} (automatic mesh)")
    try:
        mesh = [int(x) for x in lines[3].split()[:3]]
    except (ValueError, IndexError):
        print("KPOINTS line 4 (mesh subdivisions) could not be parsed.")
        return None

    print(f"Subdivisions : {mesh[0]} x {mesh[1]} x {mesh[2]}")
    if any(n <= 0 for n in mesh):
        print("WARNING: a mesh subdivision is <= 0; VASP will reject this KPOINTS.")
    else:
        print("KPOINTS looks valid.")
    return mesh


def check_complete(file_path=r"OUTCAR"):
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
        with open(file_path, "r") as input_reader:
            for line in input_reader:
                if "LOOP+" in line:
                    # Identify ionic steps by the "LOOP+" string.

                    num_steps += 1

                elif "Voluntary context switches" in line:
                    # Unless a user does something strange this string _should_ only appear in the last line of the OUTCAR.

                    return num_steps

    return -1


# the last line VASP writes to an OUTCAR, in its closing timing block, and how
# much of the file's end is read to look for it (the block is ~1 KB)
_OUTCAR_END_MARKER = b"Voluntary context switches"
_OUTCAR_TAIL_BYTES = 16384


def outcar_complete(file_path=r"OUTCAR", tail_bytes=_OUTCAR_TAIL_BYTES):
    """True if the OUTCAR at ``file_path`` finished cleanly.

    The same test as :func:`check_complete`, VASP's closing timing block, but
    reading only the end of the file where that block sits, not the whole
    OUTCAR. For status checks over many runs, which need a yes or no and not
    the ionic step count. False when the file is missing or unreadable.
    """
    try:
        with open(file_path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - tail_bytes))
            return _OUTCAR_END_MARKER in handle.read()
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description="Run specific functions")
    parser.add_argument(
        "command",
        choices=["potcar", "poscar", "magnetic", "magout"],
        help="Function to run",
    )
    parser.add_argument(
        "path",
        help="path to input POSCAR, or (for 'magout') the run directory",
    )
    args = parser.parse_args()

    if args.command == "potcar":
        create_potcar(args.path)
    elif args.command == "poscar":
        check_poscar(args.path)
    elif args.command == "magnetic":
        check_magnetic(args.path)
    elif args.command == "magout":
        check_magnetic_output(args.path)


if __name__ == "__main__":
    main()
