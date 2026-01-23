# adapted version of Conv.py
import os
import sys
import shutil
import csv
import math
import time
import numpy as np
import phonopy_workflow.tools.vasp_parse as vp
from phonopy_workflow.config import config

# Default values.
input_files_dir = None

cutoff_min_max = None
cutoff_step = None

kspacing_max_min = (1.250, 0.100)

if len(sys.argv) > 1:
    vasp_binaries = {
        "gam": (
            f'{config["software"]["vasp_gam"]["executable_cmd"]} {sys.argv[1]} {config["software"]["vasp_gam"]["executable_name"]}'
        ),
        "std": (
            f'{config["software"]["vasp_std"]["executable_cmd"]} {sys.argv[1]} {config["software"]["vasp_std"]["executable_name"]}'
        ),
    }
else:
    vasp_binaries = {
        "gam": (
            f'{config["software"]["vasp_gam"]["executable_cmd"]} {config["software"]["vasp_gam"]["executable_name"]}'
        ),
        "std": (
            f'{config["software"]["vasp_std"]["executable_cmd"]} {config["software"]["vasp_std"]["executable_name"]}'
        ),
    }

# Default values.

default_cutoff_max = 1000.0
default_cutoff_step = 50.0

default_kspacing_max = 0.50
default_kspacing_min = 0.05

if __name__ == "__main__":
    if input_files_dir == None:
        input_files_dir = "./"

    k_spacing_max, k_spacing_min = None, None

    if kspacing_max_min != None:
        k_spacing_max, k_spacing_min = max(kspacing_max_min), min(kspacing_max_min)
    else:
        k_spacing_max = default_kspacing_max
        k_spacing_min = default_kspacing_min

    cutoff_step = cutoff_step if cutoff_step is not None else default_cutoff_step

    cutoff_min, cutoff_max = None, None

    if cutoff_min_max != None:
        cutoff_min, cutoff_max = min(cutoff_min_max), max(cutoff_min_max)
    else:
        _, cutoff_min = vp.get_default_cutoffs_from_potcar(
            os.path.join(input_files_dir, r"POTCAR")
        )

        cutoff_min = cutoff_step * math.ceil(cutoff_min / cutoff_step)

        cutoff_max = default_cutoff_max

    # Obtain range of plane-wave cutoffs to test.

    cutoffs = np.arange(cutoff_min, cutoff_max + 1.0e-5, cutoff_step)

    # Obtain list of k-point meshes to test.

    b_v, b_norm = vp.get_reciprocal_lattice_vectors_from_poscar(
        os.path.join(input_files_dir, r"POSCAR")
    )

    kpt_meshes = vp.generate_kpoint_meshes(b_v, b_norm, k_spacing_max, k_spacing_min)

    # Prepare and run tests.

    n1, n2, n3, rho = kpt_meshes[0]

    tests = [(cutoff, (n1, n2, n3), rho) for cutoff in cutoffs]

    for n1, n2, n3, rho in kpt_meshes[1:]:
        tests.append((cutoffs[0], (n1, n2, n3), rho))

    with open(r"convergence_test.csv", "w") as output_writer:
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
                    os.path.join(input_files_dir, input_file),
                    os.path.join(dir_name, input_file),
                )

            with open(os.path.join(dir_name, "INCAR"), "w") as output_writer:
                with open(os.path.join(input_files_dir, r"INCAR"), "r") as input_reader:
                    for line in input_reader:
                        output_writer.write(line)

                output_writer.write("! Added by run_conv.py\n")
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
            result = vp.read_outcar(r"OUTCAR")

        if result is None:
            vasp_command = vasp_binaries["std"]

            if n1 == n2 == n3 == 1:
                vasp_command = vasp_binaries["gam"]

            os.system('{0} > "../{1}.out"'.format(vasp_command, dir_name))
            time.sleep(10)

            result = vp.read_outcar(r"OUTCAR")

        os.chdir("..")

        # Hack for MKL bug on Thomas.

        if result is None:
            raise Exception("Error: Job failed.")

        if result is not None:
            n_kpt_red, n_kpt, _ = vp.read_ibzkpt(os.path.join(dir_name, r"IBZKPT"))

            assert n_kpt == n1 * n2 * n3

            p_ext, t_elapsed = result

            total_energies, scf_step_counts = vp.read_oszicar(
                os.path.join(dir_name, r"OSZICAR")
            )

            with open(r"convergence_test.csv", "a") as output_writer:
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
