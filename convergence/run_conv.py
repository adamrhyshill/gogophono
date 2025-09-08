import os
import shutil
import csv
import math
import numpy as np
from pathlib import Path

import tools.VASP_parse

# Default values.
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

if __name__ == "__main__":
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
        _, cutoff_min = tools.VASP_parse.GetDefaultCutoffsFromPOTCAR(
            os.path.join(InputFilesDir, r"POTCAR")
        )

        cutoff_min = cutoff_step * math.ceil(cutoff_min / cutoff_step)

        cutoff_max = _DefaultCutoffMax

    # Obtain range of plane-wave cutoffs to test.

    cutoffs = np.arange(cutoff_min, cutoff_max + 1.0e-5, cutoff_step)

    # Obtain list of k-point meshes to test.

    b_v, b_norm = tools.VASP_parse.GetReciprocalLatticeVectorsFromPOSCAR(
        os.path.join(InputFilesDir, r"POSCAR")
    )

    kpt_meshes = tools.VASP_parse.GenerateKPointMeshes(
        b_v, b_norm, k_spacing_max, k_spacing_min
    )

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
            result = tools.VASP_parse.ReadOUTCAR(r"OUTCAR")

        if result is None:
            vasp_command = VASPBinaries["std"]

            if n1 == n2 == n3 == 1:
                vasp_command = VASPBinaries["gam"]

            os.system('{0} > "../{1}.out"'.format(vasp_command, dir_name))

            result = tools.VASP_parse.ReadOUTCAR(r"OUTCAR")

        os.chdir("..")

        # Hack for MKL bug on Thomas.

        if result is None:
            raise Exception("Error: Job failed.")

        if result is not None:
            n_kpt_red, n_kpt, _ = tools.VASP_parse.ReadIBZKPT(
                os.path.join(dir_name, r"IBZKPT")
            )

            assert n_kpt == n1 * n2 * n3

            p_ext, t_elapsed = result

            total_energies, scf_step_counts = tools.VASP_parse.ReadOSZICAR(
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
