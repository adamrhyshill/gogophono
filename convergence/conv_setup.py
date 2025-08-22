import os
import shutil
import csv
import math
import os
import re
import shutil

import numpy as np
import pandas as pd
from pathlib import Path
from io_menu.file_validation import validate_file
from tools.VASP_input_parse import check_POSCAR

# TODO: Read magnetisation from OSZICAR file (if present).


InputFilesDir = None

CutoffMinMax = None
CutoffStep = None

KSpacingMaxMin = (1.250, 0.100)

VASPBinaries = {
    "gam": r"mpirun -n 12 vasp_gam_par",
    "std": r"mpirun -n 12 vasp_std_par",
}

# Default values.

_DefaultCutoffMax = 1000.0
_DefaultCutoffStep = 50.0

_DefaultKSpacingMax = 0.50
_DefaultKSpacingMin = 0.05


def ReadIBZKPT(file_path=r"IBZKPT"):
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
                    filePath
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


def ReadOUTCAR(file_path=r"OUTCAR"):
    _ReadOUTCAR_ExternalPressureRegex = re.compile(
        r"external\s+pressure\s*=\s*(?P<p_ext>[+-]?\d+\.\d+)"
    )

    _ReadOUTCAR_ElapsedTimeRegex = re.compile(
        r"Elapsed time \(sec\)\:\s*(?P<t_elapsed>\d+\.\d+)"
    )
    p_ext, t_elapsed = None, None
    job_ok = False

    with open(file_path, "r") as input_reader:
        for line in input_reader:
            match = _ReadOUTCAR_ExternalPressureRegex.search(line)

            if match:
                p_ext = float(match.group("p_ext"))

            else:
                match = _ReadOUTCAR_ElapsedTimeRegex.search(line)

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


def ReadOSZICAR(file_path=r"OSZICAR"):
    # Read an OSZICAR file and return the total energy and number of electronic steps in each ionic step.
    _ReadOSZICAR_E0Regex = re.compile(
        r"E0\s*=\s*(?P<e_0>[+-]?(\d+)?(\.\d*)?(E[+-]?\d+)?)"
    )
    _ReadOSZICAR_NumStepsRegex = re.compile(r"^[A-Z]{3}:\s*(?P<step_num>\d+)")

    total_energies, scf_step_counts = [], []

    with open(file_path, "r") as input_reader:
        step_num_prev = 0

        for line in input_reader:
            match = _ReadOSZICAR_NumStepsRegex.search(line)

            if match:
                step_num = int(match.group("step_num"))

                if step_num < step_num_prev:
                    scf_step_counts.append(step_num_prev)
                    step_num_prev = 0

                assert step_num == step_num_prev + 1

                step_num_prev = step_num

            match = _ReadOSZICAR_E0Regex.search(line)

            if match:
                e_0 = float(match.group("e_0"))

                total_energies.append(e_0)

        if step_num_prev > 0:
            scf_step_counts.append(step_num_prev)

    assert len(total_energies) == len(scf_step_counts)

    return (total_energies, scf_step_counts)


def GetDefaultCutoffsFromPOTCAR(file_path=r"POTCAR"):
    _GetDefaultCutoffsFromPOTCAR_DefaultCutoffRegex = re.compile(
        "ENMAX  =  (?P<enmax>\d+\.\d+); ENMIN  =  (?P<enmin>\d+\.\d+) eV"
    )
    max_enmin, max_enmax = 0.0, 0.0

    with open(file_path, "r") as input_reader:
        for line in input_reader:
            if "ENMAX" in line:
                match = _GetDefaultCutoffsFromPOTCAR_DefaultCutoffRegex.search(line)

                if match:
                    max_enmin = max(max_enmin, float(match.group("enmin")))

                    max_enmax = max(max_enmax, float(match.group("enmax")))
                else:
                    raise Exception(
                        'Error: Unable to parse cutoffs line in POTCAR file "{0}".'.format(
                            filePath
                        )
                    )

    if not (max_enmin > 0.0 and max_enmax > 0.0):
        raise Exception(
            'Error: Unable to extract ENMIN/ENMAX values from POTCAR file "{0}".'.format(
                filePath
            )
        )

    return (max_enmin, max_enmax)


def GetReciprocalLatticeVectorsFromPOSCAR(file_path=r"POSCAR"):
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


def GenerateKPointMeshes(b_v, b_norm, k_spacing_max, k_spacing_min, eq_tol=1.0e-5):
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


def run_conv():
    if InputFilesDir == None:
        InputFilesDir = "./"

    k_spacing_max, k_spacing_min = None, None

    if KSpacingMaxMin != None:
        k_spacing_max, k_spacing_min = max(KSpacingMaxMin), min(KSpacingMaxMin)
    else:
        k_spacing_max = _DefaultKSpacingMax
        k_spacing_min = _DefaultKSpacingMin

    cutoff_step = CutoffStep if CutoffStep is not None else _DefaultCutoffStep

    cutoff_min, cutoff_max = None, None

    if CutoffMinMax != None:
        cutoff_min, cutoff_max = min(CutoffMinMax), max(CutoffMinMax)
    else:
        _, cutoff_min = GetDefaultCutoffsFromPOTCAR(
            os.path.join(InputFilesDir, r"POTCAR")
        )

        cutoff_min = cutoff_step * math.ceil(cutoff_min / cutoff_step)

        cutoff_max = _DefaultCutoffMax

    # Obtain range of plane-wave cutoffs to test.

    cutoffs = np.arange(cutoff_min, cutoff_max + 1.0e-5, cutoff_step)

    # Obtain list of k-point meshes to test.

    b_v, b_norm = GetReciprocalLatticeVectorsFromPOSCAR(
        os.path.join(InputFilesDir, r"POSCAR")
    )

    kpt_meshes = GenerateKPointMeshes(b_v, b_norm, k_spacing_max, k_spacing_min)

    # Prepare and run tests.

    n1, n2, n3, rho = kpt_meshes[0]

    tests = [(cutoff, (n1, n2, n3), rho) for cutoff in cutoffs]

    for n1, n2, n3, rho in kpt_meshes[1:]:
        tests.append((cutoffs[0], (n1, n2, n3), rho))

    with open(r"Conv.csv", "w") as output_writer:
        output_writer_csv = csv.writer(
            output_writer, delimiter=",", quotechar='"', quoting=csv.QUOTE_ALL
        )

        output_writer_csv.writerow(
            [
                "Cutoff [eV]",
                "nk_1",
                "nk_2",
                "nk_3",
                "n_k,red",
                "n_k",
                r"\rho_k [A^-3]",
                "E_0 [eV]",
                "p_ext [kbar]",
                "# SCF",
                "t [s]",
            ]
        )

    for i, (cutoff, (n1, n2, n3), rho) in enumerate(tests):
        dir_name = r"{0:0>7.2f}eV_{1:0>2}x{2:0>2}x{3:0>2}".format(cutoff, n1, n2, n3)

        if not os.path.isdir(dir_name):
            os.mkdir(dir_name)

            for input_file in r"POSCAR", r"POTCAR":
                shutil.copy(
                    os.path.join(InputFilesDir, input_file),
                    os.path.join(dir_name, input_file),
                )

            with open(os.path.join(dir_name, "INCAR"), "w") as output_writer:
                with open(os.path.join(InputFilesDir, r"INCAR"), "r") as input_reader:
                    for line in input_reader:
                        output_writer.write(line)

                output_writer.write("! Added by ConvergenceTest.py\n")
                output_writer.write("\n")

                output_writer.write("ENCUT = {0:.3f}\n".format(cutoff))

            with open(os.path.join(dir_name, "KPOINTS"), "w") as output_writer:
                output_writer.write("Automatic {0}x{1}x{2}\n".format(n1, n2, n3))

                output_writer.write("0\n")
                output_writer.write("Gamma\n")

                output_writer.write("  {0} {1} {2}\n".format(n1, n2, n3))

        result = None

        os.chdir(dir_name)

        if os.path.isfile(r"OUTCAR"):
            result = ReadOUTCAR(r"OUTCAR")

        if result is None:
            vasp_command = VASPBinaries["std"]

            if n1 == n2 == n3 == 1:
                vasp_command = VASPBinaries["gam"]

            os.system('{0} > "../{1}.out"'.format(vasp_command, dir_name))

            result = ReadOUTCAR(r"OUTCAR")

        os.chdir("..")

        # Hack for MKL bug on Thomas.

        if result is None:
            raise Exception("Error: Job failed.")

        if result is not None:
            n_kpt_red, n_kpt, _ = ReadIBZKPT(os.path.join(dir_name, r"IBZKPT"))

            assert n_kpt == n1 * n2 * n3

            p_ext, t_elapsed = result

            total_energies, scf_step_counts = ReadOSZICAR(
                os.path.join(dir_name, r"OSZICAR")
            )

            with open(r"Conv.csv", "a") as output_writer:
                output_writer_csv = csv.writer(
                    output_writer, delimiter=",", quotechar='"', quoting=csv.QUOTE_ALL
                )

                output_writer_csv.writerow(
                    [
                        cutoff,
                        n1,
                        n2,
                        n3,
                        n_kpt_red,
                        n_kpt,
                        rho,
                        total_energies[-1],
                        p_ext,
                        scf_step_counts[-1],
                        t_elapsed,
                    ]
                )

            print(
                "[{0:0>2}/{1:0>2}] {2}: Completed in {3:.2f} s".format(
                    i + 1, len(tests), dir_name, t_elapsed
                )
            )
        else:
            print("[{0:0>2}/{1:0>2}] {2}: Failed!".format(i + 1, len(tests), dir_name))


def conv_setup(POSCAR_path):
    # template directory for scripts to copy
    template_dir = Path("./templates").absolute()

    parent_folder = Path(POSCAR_path).parent
    # make convergence folder
    conv_folder_path = Path(parent_folder / "Convergence_Test")
    os.makedirs(conv_folder_path, exist_ok=True)

    # copy files to simulation folder
    incar_path = Path(template_dir / "INCAR")
    shutil.copy(incar_path, conv_folder_path)
    conv_script_path = Path(template_dir / "Conv.py")
    shutil.copy(conv_script_path, conv_folder_path)
    conv_job_path = Path(template_dir / "convergence_python_CSF4.sub")
    shutil.copy(conv_job_path, conv_folder_path)

    # check if folder contains POSCAR, POTCAR and KPOINTS
    if check_POSCAR(POSCAR_path):
        validate_file(POSCAR_path.with_name("POTCAR"))
        validate_file(POSCAR_path.with_name("KPOINTS"))
    else:
        print("OVERLAPPING ATOMS IN POSCAR, CONVERGENCE WILL NOT CONTINUE.")
