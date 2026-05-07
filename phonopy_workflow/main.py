import os
from pathlib import Path
from art import *

## internal functions
from phonopy_workflow.tools.vasp_parse import check_incar, check_poscar
from phonopy_workflow.tools.common_file_conversion import (
    conversion,
    extract_confs,
    batch_confs,
)
from phonopy_workflow.io_menu.file_validation import (
    get_file_path,
    validate_file,
    validate_conv_dir,
    validate_opt_dir,
    find_opt_final,
)
from phonopy_workflow.convergence.conv_process import (
    conv_setup,
    process_conv,
    get_conv_val,
)
from phonopy_workflow.optimisation.opt_process import opt_setup, reopt_setup
from phonopy_workflow.phonopy_calcs.phonopy_process import phonopy_setup
import phonopy_workflow.workflow.workflow as workflow
from phonopy_workflow.io_menu.hpc_scripts import prompt_job_resources
from phonopy_workflow.config import load_workflow_config

silent = True
struct_mode = "mol"

# ensure yaml file is present - copy if not
load_workflow_config()


# clear the screen to tidy menu
def clear_screen():
    # Windows
    if os.name == "nt":
        os.system("cls")
        tprint("GoGoPhono", font="small")
    # macOS and Linux
    else:
        os.system("clear")
        tprint("GoGoPhono", font="small")


# checking that a float has been entered
def get_float(prompt="Enter a float value: "):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a valid number.")


# checking that an int has been entered
def get_int(prompt="Enter an int value: "):
    while True:
        try:
            return int(input(prompt))
        except ValueError:
            print("Invalid input. Please enter a valid number.")


# loop for user confirmation
def get_confirm(prompt):
    while True:
        response = input(prompt).strip().lower()
        if response == "y":
            return True
        elif response == "n":
            return False
        else:
            print("Invalid input. Please enter 'y' or 'n'.")


####### convergence menu function ######
def convergence_menu():
    safe_mode = True
    # defaults for now
    threshold_k = 1.0
    threshold_cut = 1.0

    while True:
        clear_screen()
        print("\n--- Convergence Menu ---")
        print("1. Set up convergence calculation")
        print("2. Check convergence reached")
        print(f"3. Activate / deactivate safe mode (currently {safe_mode})")
        print("4. Change k-points threshold")
        print("5. Change planewave cutoff threshold")
        print("0. Return to main menu \n")
        # print values for cutoffs for reference
        print(f"k-points threshold = {threshold_k} kbar")
        print(f"Planewave cutoff = {threshold_cut} meV per atom\n")
        choice = input("\nChoose a convergence option: ")

        match choice:
            case "1":
                print("Set up convergence calculation: ")
                poscar_path = get_file_path("POSCAR for convergence calc")
                if validate_file(poscar_path, silent):
                    user_cores, user_time, user_nodes = prompt_job_resources()
                    conv_setup(
                        poscar_path,
                        struct_mode,
                        silent,
                        user_cores,
                        user_time,
                        user_nodes,
                    )
                else:
                    print("POSCAR does not exist.")
                input("Press Enter to continue...")

            case "2":
                poscar_path = get_file_path("POSCAR for convergence calc")
                if validate_file(poscar_path, silent):
                    conv_csv_path = get_file_path("csv containing convergence data")
                    if validate_file(conv_csv_path, silent):
                        process_conv(
                            poscar_path,
                            conv_csv_path,
                            threshold_k,
                            threshold_cut,
                            safe_mode,
                            struct_mode,
                        )
                    else:
                        print("csv path does not exist.")
                else:
                    print("POSCAR does not exist.")
                input("Press Enter to continue...")

            case "3":
                if safe_mode:
                    safe_mode = False
                    print("Safe mode disabled. First converged value will be used.")
                else:
                    safe_mode = True
                    print(
                        "Safe mode enabled. All subsequent values must be converged for parameters to be chosen."
                    )
            case "4":
                threshold_k = get_float(
                    "Enter a new value for k-points cutoff (kbar): "
                )
            case "5":
                threshold_cut = get_float(
                    "Enter a new value for planewaves cutoff (meV/atom): "
                )
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in convergence menu.")


####### convergence menu function ######
def optimisation_menu():
    # default path is where program is started for now
    convergence_path = Path("./0_convergence_test")
    conv_values = [0, 0, 0, 0]
    conv_loaded = False
    conv_existing = False
    override = False

    while True:
        clear_screen()
        if validate_conv_dir(convergence_path):
            if not override:
                # find convergence values from prior calc
                conv_values = get_conv_val(convergence_path)
                conv_loaded = True
                conv_existing = True
        else:
            conv_existing = False
            if override:
                conv_loaded = True

        print("\n--- Optimisation Menu ---")
        print("1. Update path to converged calculation folder")
        print("2. Set up optimisation calculation")
        print("3. Check optimisation calculation results")
        print("4. Override k-points choice")
        print("5. Override planewave cutoff")
        print("6. Reoptimise with new parameters")
        print("0. Return to main menu \n")

        if conv_loaded:
            # print values for cutoffs for reference
            print(f"Default convergence path = {convergence_path}")
            print(
                f"Current k_points = {conv_values[0]}, {conv_values[1]}, {conv_values[2]}"
            )
            print(f"Current planewave cutoff (eV) {conv_values[3]}\n")
        else:
            print(f"\nNO CONVERGENCE DATA FOUND IN SELECTED PATH {convergence_path}")
            print("PLEASE SELECT A FOLDER CONTAINING A COMPLETED CONVERGENCE TEST.")

        choice = input("\nChoose an optimisation option: ")

        match choice:
            # choose path to read converged files
            case "1":
                print("1. Update path to converged calculation folder: ")
                convergence_path = get_file_path("Converged calculation folder")
                if validate_conv_dir(convergence_path, silent):
                    print("New converged calculation folder selected.")
                    override = False
                else:
                    print(
                        "Error with converged calculation folder. Please check your results."
                    )
                input("Press Enter to continue...")
            # setup optimisation
            case "2":
                print("Set up optimisation calculation: ")
                # flag to go ahead with calculation or not
                confirm = False
                # if values have been overridden - make new files with user inputs
                if override:
                    print("Override of converged k-point and encut values detected.")
                    print(
                        "Would you like to skip convergence and use your own input values? (RISKY)"
                    )
                    # ask for confirmation first
                    if get_confirm("Do you want to continue? (y/n): "):
                        print("Running with user values.")
                        confirm = True
                    else:
                        print("Optimisation cancelled.")
                        confirm = False
                # if no override - use values from converged calcs
                else:
                    if validate_conv_dir(convergence_path, silent):
                        print("Valid convergence folder found. Continuing.")
                        confirm = True
                # will only go ahead if confirmation given
                if confirm:
                    user_cores, user_time, user_nodes = prompt_job_resources()
                    opt_setup(
                        convergence_path,
                        conv_values,
                        override,
                        conv_existing,
                        struct_mode,
                        silent,
                        user_cores,
                        user_time,
                        user_nodes,
                    )
                else:
                    print("OPTIMISATION CANCELLED - NO INPUT DATA AVAILABLE")
                input("Press Enter to continue...")
            case "3":
                print("Path for optimised calculation: ")
                # Export data from optimised calc
                input("Press Enter to continue...")
            case "4":
                conv_values[0] = get_int("Enter a new number for kx points: ")
                conv_values[1] = get_int("Enter a new number for ky points: ")
                conv_values[2] = get_int("Enter a new number for kz points: ")
                override = True
                ## function to edit kpoints file
            case "5":
                conv_values[3] = get_float(
                    "Enter a new value for planewave cutoff (eV): "
                )
                override = True
            case "6":
                print("Set up a reoptimisation with new parameters")
                if get_confirm("Change INCAR parameter? (y/n): "):
                    incar_tag_read = input(
                        "Type replacement parameter keys from INCAR (e.g. ISIF or IVDW) separated by commas: "
                    ).upper()
                    incar_tag_change = incar_tag_read.split(",")
                    print(incar_tag_change)
                    incar_value_read = input(
                        "Type new values for INCAR parameters (e.g. number or .TRUE.) separated by commas: "
                    )
                    incar_value_change = incar_value_read.split(",")
                    print(incar_value_change)
                else:
                    incar_tag_change = None
                    incar_value_change = None
                opt_path = get_file_path("Optimised calculation folder")
                if validate_opt_dir(opt_path, silent=False):
                    print("Optimised calculation folder selected.")
                    user_cores, user_time, user_nodes = prompt_job_resources()
                    reopt_setup(
                        opt_path,
                        incar_tag_change,
                        incar_value_change,
                        struct_mode,
                        silent,
                        user_cores,
                        user_time,
                        user_nodes,
                    )
                else:
                    print(
                        "Error with optimised calculation folder. Please check your results."
                    )
                input("Press Enter to continue...")
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in optimisation menu.")


def phonopy_menu():
    disp_values = [0, 0, 0]
    # default path is where program is started for now
    parent_folder = Path("./")
    last_opt_path = find_opt_final(parent_folder, False)
    opt_exists = False
    ### function to find last optimised calc
    while True:
        clear_screen()
        # check if auto loaded path is correct
        if validate_opt_dir(last_opt_path):
            opt_path = last_opt_path
            opt_exists = True
        else:
            opt_path = parent_folder
            opt_exists = False
        print("\n--- Phonopy Menu (WIP) ---")
        print("1. Update path to optimised calculation folder")
        print("2. Create displaced supercells.")
        print("3. Create force sets.")
        print("4. Generate BORN file.")
        print("5. Create primitive cell.")
        print("6. Generate band plot.")
        print("0. Return to main menu")

        if opt_exists:
            # print values for cutoffs for reference
            print(f"Default optimised calc path = {opt_path}")
        else:
            print(f"\nNO OPTIMISED STRUCTURE FOUND IN SELECTED PATH {opt_path}")
            print("PLEASE SELECT A FOLDER CONTAINING A COMPLETED OPTIMISATION TEST.")

        choice = input("\nChoose phonopy option: ")

        match choice:
            case "1":
                print("Update path to optimised calculation folder: ")
                opt_path = get_file_path("Optimised calculation folder")
                if validate_opt_dir(opt_path, silent):
                    print("New optimisation calculation folder selected.")
                    opt_exists = True
                else:
                    print(
                        "Error with optimised calculation folder. Please check your results."
                    )
                input("Press Enter to continue...")
            case "2":
                print("Create displaced supercells: ")
                disp_values[0] = get_int("Enter value for supercell (a-axis): ")
                disp_values[1] = get_int("Enter value for supercell (b-axis): ")
                disp_values[2] = get_int("Enter value for supercell (c-axis): ")
                phonopy_setup(disp_values, opt_path, opt_exists, silent)
                # phonopy produce displaced files
                # parameters for displaced cells
                # call job script
            case "3":
                print("Extract 1st derivative force sets data: ")
                # Show drifts values to help with symmetry
                # parameters for force sets calcs - what params to change?
                # Run force sets calc command
            case "4":
                print("Generating BORN file.")
                # Check for quad_data.json file - WHERE DOES THIS COME FROM?
                # If present, copy here and run calc
                # Call job for BORN calc
            case "5":
                print("Reducing cell to primitive.")
                # Phonopy command for producing primitive unit cell.
            case "6":
                print("Generating band plot.")
                # Phonopy command for plotting phonon bands.
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in phonopy menu.")


def phono3py_menu():
    while True:
        clear_screen()
        print("\n--- Phono3py Menu (WIP) ---")
        print("1. Create displaced supercells.")
        print("2. Create force sets.")
        print("3. Boltzmann Transport Equation (BTE).")
        print("4. Wigner corrections.")
        print("5. Lifetime calculations.")
        print("6. JDOS and weighted JDOS calculation.")
        print("0. Return to main menu")
        choice = input("\nChoose a phono3py option: ")

        match choice:
            case "1":
                print("Create displaced supercells: ")
                # read displacement size
                # phono3py produce displaced files
                # parameters for displaced cells
                # call job script
            case "2":
                print("Extract 2nd derivative force sets data: ")
                # Show drifts values to help with symmetry?
                # parameters for force sets calcs - what params to change?
                # Run force sets calc command with phonopy
            case "3":
                print("LBTE calcs.")
                # placeholder - will need to discuss
            case "4":
                print("Wigner corrections.")
                # placeholder - will need to discuss
            case "5":
                print("Lifetime calculations.")
                # placeholder - will need to discuss
            case "6":
                print("JDOS / weighted JDOS.")
                # placeholder - will need to discuss
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in phono3py menu.")


def amset_menu():
    while True:
        clear_screen()
        print("\n--- Amset Menu ---")
        print("1. Wavefunction calculation.")
        print("2. Deformation calculation.")
        print("3. Elastic calculation.")
        print("4. Dielectric calculation.")
        print("5. Convergence run.")
        print("6. Production run.")
        print("0. Return to main menu")
        choice = input("\nChoose an amset menu option: ")

        match choice:
            case "1":
                print("Calculate wavefunction: ")
                # one calc for pbesol
                # one hybrid
                # h5 file and band gap
            case "2":
                print("Deformation calculation: ")
                # Create deform files
                # Extract h5 file and bands
            case "3":
                print("Elastic calculation: ")
                # Run and write matrix section from elastic
            case "4":
                print("Dielectric calculation: ")
                # Calculations with single, double and triple KPOINTS
                # Need BORN file here
            case "5":
                print("Convergence run.")
                # check all files are present
                # need POP file if not generated yet.
                # sort out csv files and where things will be loaded
                # check convergence from amset files
            case "6":
                print("Production run.")
                # rerun with converged choice
                # also use tighter spacing
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in amset menu.")


def tools_menu():
    while True:
        clear_screen()
        print("\n--- Tools Menu ---")
        print("1. Band plots.")
        print("2. PDOS plots.")
        print("3. ZT plots.")
        print("4. Check POSCAR for errors.")
        print("5. Check INCAR for errors.")
        print("6. Convert between common file types.")
        print("0. Return to main menu")
        choice = input("\nChoose a tools menu option: ")

        match choice:
            case "1":
                print("Band plots. ")
                # functions for plotting band plots
                # not sure what else here
            case "2":
                print("PDOS plots: ")
                # plot PDOS
                # other plots? IR etc
            case "3":
                print("ZT plots: ")
                # Run ZT plotting scripts
            case "4":
                print("Checking POSCAR... ")
                # check for POSCAR file path with autocompleter
                poscar_path = get_file_path("POSCAR for error checking")
                # if file exists, try reading POSCAR
                if validate_file(poscar_path, silent):
                    check_poscar(poscar_path)
                else:
                    print("POSCAR does not exist.")
                input("Press Enter to continue...")
            case "5":
                print("Checking INCAR... ")
                # check for INCAR file path with autocompleter
                incar_path = get_file_path("INCAR for error checking")
                # if file exists, try reading INCAR
                if validate_file(incar_path, silent):
                    check_incar(incar_path)
                else:
                    print("INCAR does not exist.")
                input("Press Enter to continue...")
            case "6":
                print("Convert between common file types: ")
                conversion()
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in tools menu.")
                input("Press Enter to continue...")


def workflow_menu():
    safe_mode = True
    # defaults for now
    threshold_k = 1.0
    threshold_cut = 1.0
    conv_values = [0, 0, 0, 0]
    override = False
    while True:
        clear_screen()
        print("\n--- Workflow Menu ---")
        print("1. Batch convergence calc CIFs")
        print("2. Batch convergence calc POSCARs")
        print("3. Batch compute convergence thresholds")
        print("4. Batch optimisation of converged calcs")
        print("5. Batch reoptimisation of optimised calcs")
        print("6. Batch gas conformer calculation")
        # print("7. Construct workflow.")
        print("0. Return to main menu")
        choice = input("\nChoose a workflow menu option: ")

        match choice:
            case "1":
                print("Batch convergence submit for CIFs")
                cif_dir = get_file_path("dir containing CIFs")
                workflow.cif_convert_batch(cif_dir)
                user_cores, user_time, user_nodes = prompt_job_resources()
                workflow.POSCAR_convert_batch(
                    cif_dir,
                    struct_mode,
                    silent,
                    user_cores,
                    user_time,
                    user_nodes,
                )
                input("Press Enter to continue...")
            case "2":
                print("Batch convergence submit for POSCARs")
                poscar_parent_dir = get_file_path("Parent dir containing POSCARs")
                user_cores, user_time, user_nodes = prompt_job_resources()
                workflow.POSCAR_convert_batch(
                    poscar_parent_dir,
                    struct_mode,
                    silent,
                    user_cores,
                    user_time,
                    user_nodes,
                )
                input("Press Enter to continue...")
            case "3":
                # run batch convergence threshold check
                print("Batch calculate convergence thresholds")
                parent_dir = get_file_path("Parent dir containing converged calcs")
                # check if user wants to override safe mode
                if get_confirm("Run in safe mode? (y/n): "):
                    safe_mode = True
                else:
                    safe_mode = False
                # check if user wants to change k points conv threshold value
                if get_confirm("Override KPOINTS convergence threshold? (y/n): "):
                    threshold_k = get_float(
                        "Enter a new value for k-points cutoff (kbar): "
                    )
                # check if user wants to change encut conv threshold value
                if get_confirm("Override planewave energy cutoff threshold? (y/n): "):
                    threshold_cut = get_float(
                        "Enter a new value for planewaves cutoff (meV/atom): "
                    )
                workflow.batch_convergence_param_calc(
                    parent_dir, safe_mode, threshold_cut, threshold_k, struct_mode
                )
                input("Press Enter to continue...")
            case "4":
                print("Batch calculate optimisation on converged calculations")
                parent_dir = get_file_path(
                    "Parent dir containing completed convergence tests"
                )
                override = False
                # check if user wants to override kpoints with value
                if get_confirm("Override convergence set with user values? (y/n): "):
                    conv_values[0] = get_int("Enter a new number for kx points: ")
                    conv_values[1] = get_int("Enter a new number for ky points: ")
                    conv_values[2] = get_int("Enter a new number for kz points: ")
                    conv_values[3] = get_float(
                        "Enter a new value for planewave cutoff (eV): "
                    )
                    override = True
                user_cores, user_time, user_nodes = prompt_job_resources()
                workflow.batch_optimise_calc(
                    parent_dir,
                    override,
                    conv_values,
                    struct_mode,
                    silent,
                    user_cores,
                    user_time,
                    user_nodes,
                )

                input("Press Enter to continue...")
            case "5":
                print("Batch reoptimisation on optimised calculations")
                parent_dir = get_file_path(
                    "Parent dir containing completed convergence tests"
                )
                if get_confirm("Change INCAR parameter? (y/n): "):
                    incar_tag_read = input(
                        "Type replacement parameter keys from INCAR (e.g. ISIF or IVDW) separated by commas: "
                    ).upper()
                    incar_tag_change = incar_tag_read.split(",")
                    incar_value_read = input(
                        "Type new values for INCAR parameters (e.g. number or .TRUE.) separated by commas: "
                    )
                    incar_value_change = incar_value_read.split(",")
                else:
                    incar_tag_change = None
                    incar_value_change = None

                user_cores, user_time, user_nodes = prompt_job_resources()
                workflow.batch_reopt_calc(
                    parent_dir,
                    incar_tag_change,
                    incar_value_change,
                    struct_mode,
                    silent,
                    user_cores,
                    user_time,
                    user_nodes,
                )

                input("Press Enter to continue...")
            case "6":
                print("Extract all unique molecules for gas phase calc.")
                cif_path = get_file_path(
                    "CIF to extract molecules or directory containing batch of CIFs"
                )
                # extract confs first
                if validate_file(cif_path, silent):
                    extract_confs(cif_path)
                elif os.path.isdir(cif_path):
                    batch_confs(cif_path)
                else:
                    print("CIF does not exist.")
                override = False
                # ask to run opts
                if get_confirm("Run optimisation on gas structure? (y/n): "):
                    # ask to override conv values
                    if get_confirm(
                        "Override convergence set with user values (applies to files)? (y/n): "
                    ):
                        conv_values[0:3] = [1, 1, 1]
                        conv_values[3] = get_float(
                            "Enter a new value for planewave cutoff (eV): "
                        )
                        override = True
                    user_cores, user_time, user_nodes = prompt_job_resources()
                    print("running gas opt")
                    workflow.batch_gas_optimise_calc(
                        cif_path,
                        override,
                        conv_values,
                        struct_mode,
                        silent,
                        user_cores,
                        user_time,
                        user_nodes,
                    )
                input("Press Enter to continue...")
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in workflow menu.")


def main_menu():
    global struct_mode
    while True:
        clear_screen()
        print("\n=== Main Menu ===")
        print("1. Convergence")
        print("2. Optimisation")
        print("3. Phonopy")
        print("4. Phono3py")
        print("5. Amset")
        print("6. Tools")
        print("7. Workflow")
        print("0. Exit")
        print(f"M. Swap Operation Mode. Currently {struct_mode} mode.")
        choice = input("\nSelect an option by number: ")

        match choice:
            case "1":
                convergence_menu()
            case "2":
                optimisation_menu()
            case "3":
                phonopy_menu()
            case "4":
                phono3py_menu()
            case "5":
                amset_menu()
            case "6":
                tools_menu()
            case "7":
                workflow_menu()
            case "M" | "m":
                if struct_mode == "mol":
                    struct_mode = "mat"
                    print(
                        "Swapped from molecular to materials mode. Default INCAR values have changed."
                    )
                elif struct_mode == "mat":
                    struct_mode = "mol"
                    print(
                        "Swapped from materials to molecular mode. Default INCAR values have changed."
                    )
                input("Press Enter to continue...")
            case "0":
                print("Exiting program.")
                break
            case _:
                print("ERROR: Invalid selection in main menu.")


# Run the full menu system
def main():
    main_menu()
