import os
import shutil

from pathlib import Path
from importlib_resources import files

import gogophono.io_menu.file_validation as fv
import gogophono.tools.vasp_parse as vp
import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.output import say


def opt_setup(
    conv_folder_path,
    conv_data,
    override,
    exists,
    resources=hpc.JobResources(12, "1-0", 1),
):
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    parent_folder = Path(conv_folder_path).parent

    # make opt folder
    opt_folder_path = Path(parent_folder / "1_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # size cores/nodes from the converged structure before NCORE/jobscript are
    # written (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(
        resources, Path(conv_folder_path) / "POSCAR"
    )

    # copy files to simulation folder if convergence exists

    if exists:
        # copy POSCAR from conv
        new_poscar_path = Path(conv_folder_path / "POSCAR")
        shutil.copy(new_poscar_path, opt_folder_path)
        # copy POTCAR from conv
        potcar_path = Path(conv_folder_path / "POTCAR")
        shutil.copy(potcar_path, opt_folder_path)

    ## write new INCAR
    opt_data_path = Path(opt_folder_path / "INCAR")
    # overwrite with new cutoff value
    vp.write_incar(
        opt_data_path, conv_data[3], "INCAR", "opt", resources.cores, resources.nodes
    )

    # make new KPOINTS file from converged data
    vp.write_k_points(opt_data_path, conv_data[:3], "KPOINTS")

    if override:
        # new POSCAR file needs to be defined because the program doesn't know where it is
        if not exists:
            print("User inputs chosen, a POSCAR is needed for atom positions.")
            poscar_path = fv.get_file_path("POSCAR for optimisation calc")
            if fv.validate_file(poscar_path):
                shutil.copy(poscar_path, opt_folder_path / "POSCAR")
                new_poscar_path = Path(opt_folder_path / "POSCAR")
                if not vp.create_potcar(new_poscar_path):
                    print("CANNOT CREATE COMPLETE POTCAR. ABORTING")
                    return
            else:
                print("POSCAR does not exist. Optimisation cannot continue.")
                return

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
            resources.cores,
            resources.time,
            resources.nodes,
        )
        # write jobscript
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        # submit job
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)


def check_opt_results(opt_folder_path):
    """Report the results of a completed structure optimisation.

    Reads the OUTCAR/OSZICAR in ``opt_folder_path`` and prints whether the run
    finished cleanly along with the key results (ionic steps, final energy,
    external pressure and elapsed time). Results are printed directly so they
    remain visible even in silent mode, as this is user-requested key output.
    """
    opt_folder_path = Path(opt_folder_path)
    outcar_path = opt_folder_path / "OUTCAR"

    if not fv.validate_file(outcar_path):
        print(f"No OUTCAR found in {opt_folder_path}. Has the calculation run?")
        return

    # number of ionic steps if the run finished cleanly, -1 otherwise
    num_steps = vp.check_complete(outcar_path)
    if num_steps == -1:
        print(
            "Optimisation did not complete cleanly (OUTCAR incomplete). "
            "The structure may not be fully relaxed - check the calculation."
        )
        return

    # results from the completed run
    final_energy = vp.read_outcar_energy(outcar_path)
    outcar_data = vp.read_outcar(outcar_path)
    p_ext, t_elapsed = outcar_data if outcar_data is not None else (None, None)

    print("\n--- Optimisation Results ---")
    print(f"Path                : {opt_folder_path}")
    print(f"Completed           : yes ({num_steps} ionic steps)")
    if final_energy is not None:
        print(f"Final energy        : {final_energy} eV")
    if p_ext is not None:
        print(f"External pressure   : {p_ext} kbar")
    if t_elapsed is not None:
        print(f"Elapsed time        : {t_elapsed} s")

    # confirm the relaxed structure was written for downstream stages
    opt_poscar = opt_folder_path / "POSCAR.Opt"
    if opt_poscar.is_file() and opt_poscar.stat().st_size > 0:
        print(f"Optimised structure : {opt_poscar}")
    else:
        print(
            "Optimised structure : NOT written (POSCAR.Opt missing/empty) - "
            "downstream stages will fail."
        )
    print("")


def reopt_setup(
    opt_folder_path,
    incar_tag_change,
    incar_value_change,
    resources=hpc.JobResources(12, "1-0", 1),
):
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    # find parent folder
    parent_folder = Path(opt_folder_path).parent
    opt_dirs_list = fv.find_opt_dirs(parent_folder)

    say(opt_dirs_list)

    # find labels from folder names
    labels = [fv.extract_label(opt_dir) for opt_dir in opt_dirs_list]

    say(labels)
    # parse label to find max one
    max_label_folder = fv.max_label(labels)

    # increment label
    new_label = fv.increment_label(max_label_folder)

    # make opt folder
    opt_folder_path = Path(parent_folder / f"{new_label}_structure_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)

    # prev folder
    prev_folder_path = Path(
        parent_folder / f"{max_label_folder}_structure_optimisation"
    )

    # copy INCAR from previous opt stage
    incar_path = prev_folder_path / "INCAR"
    shutil.copy(incar_path, opt_folder_path)
    new_incar_path = opt_folder_path / "INCAR"

    if incar_tag_change is not None and incar_value_change is not None:
        # function to edit value in INCAR
        vp.incar_change(new_incar_path, incar_tag_change, incar_value_change)

    # copy KPOINTS from previous opt stage
    kpoints_path = prev_folder_path / "KPOINTS"
    shutil.copy(kpoints_path, opt_folder_path)
    # copy POTCAR from previous opt stage
    potcar_path = prev_folder_path / "POTCAR"
    shutil.copy(potcar_path, opt_folder_path)
    # copy POSCAR.Opt from previous opt stage - rename to POSCAR to run calc
    poscar_path = prev_folder_path / "POSCAR.Opt"
    new_poscar_path = opt_folder_path / "POSCAR"
    shutil.copy(poscar_path, new_poscar_path)

    # size cores/nodes from the structure (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
            resources.cores,
            resources.time,
            resources.nodes,
        )
        # write jobscript
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        # submit job
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)


def opt_gas_setup(
    gas_file_path,
    conv_parent,
    conv_values,
    resources=hpc.JobResources(12, "1-0", 1),
):
    mol = gas_file_path.stem
    # template directory for scripts to copy
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    # find parent folder
    parent_folder = Path(conv_parent).parent

    # make opt folder
    opt_folder_path = Path(parent_folder / "Gas_mols" / f"1_{mol}_optimisation")
    os.makedirs(opt_folder_path, exist_ok=True)
    # copy files to simulation folder if convergence exists
    # don't want to copy POSCAR from conv - just use gas but rename
    new_poscar_path = Path(opt_folder_path / "POSCAR")
    shutil.copy(gas_file_path, new_poscar_path)
    # create potcar for gas mol
    vp.create_potcar(new_poscar_path)

    # size cores/nodes from the gas molecule before NCORE/jobscript are written
    # (no-op unless auto-sizing was requested)
    resources = hpc.resolve_resources_for_poscar(resources, new_poscar_path)

    ## write new INCAR
    opt_data_path = Path(opt_folder_path / "INCAR")
    # overwrite with new cutoff value
    vp.write_incar(
        opt_data_path, conv_values[3], "INCAR", "opt", resources.cores, resources.nodes
    )
    # fix cell size for gas
    vp.incar_change(opt_data_path, ["ISIF"], [1])
    # a gas molecule sits isolated in a box, so sample the gamma point only
    # regardless of the crystal's converged k-mesh (only the ENCUT above is
    # inherited from convergence)
    vp.write_k_points(opt_data_path, [1, 1, 1], "KPOINTS")

    # copy python script
    python_template_path = Path(python_template_dir / "run_opt.py")
    shutil.copy(python_template_path, opt_folder_path)

    # check if folder contains POSCAR, POTCAR
    if vp.check_poscar(new_poscar_path):
        say("FOLDER SET UP FOR OPTIMISATION")
        # define jobscript path
        sub_job_path = Path(opt_folder_path / "optimise_python_VASP.sub")
        # create jobscript contents
        script_contents = hpc.write_job_script(
            "run_opt.py",
            "VASP_opt",
            resources.cores,
            resources.time,
            resources.nodes,
        )
        # write jobscript
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        # submit job
        hpc.submit_job(sub_job_path)
    else:
        print("OVERLAPPING ATOMS IN POSCAR, OPTIMISATION WILL NOT CONTINUE.")
        print("CLEANING UP DIRECTORY.")
        shutil.rmtree(opt_folder_path)
