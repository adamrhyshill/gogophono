import os
## internal functions
from phonopy_workflow.tools.vasp_parse import check_incar, check_poscar
from phonopy_workflow.tools.common_file_conversion import conversion
from phonopy_workflow.io_menu.file_validation import get_file_path, validate_file
from phonopy_workflow.convergence.conv_process import conv_setup, process_conv

silent = True
# clear the screen to tidy menu
def clear_screen():
    # Windows
    if os.name == 'nt':
        os.system('cls')
    # macOS and Linux
    else:
        os.system('clear')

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

# convergence menu function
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
        print(f"Planewave cutoff = {threshold_cut} eV per atom\n")
        choice = input("\nChoose a convergence option: ")

        match choice:
            case "1":
                print("Set up convergence calculation: ")
                poscar_path = get_file_path("POSCAR for convergence calc")
                if validate_file(poscar_path, silent):
                    conv_setup(poscar_path)
                else:
                    print("POSCAR does not exist.")
                input("Press Enter to continue...")

                # Convergence sub menu - pass files and parameters for queue
                # load template jobscript?
            case "2":
                poscar_path = get_file_path("POSCAR for convergence calc")
                if validate_file(poscar_path, silent):
                    conv_csv_path = get_file_path("csv containing convergence data")
                    if validate_file(conv_csv_path, silent):
                        process_conv(poscar_path, conv_csv_path, threshold_k, threshold_cut, safe_mode)
                    else:
                        print("csv path does not exist.")
                else:
                    print("POSCAR does not exist.")
            case "3":
                if safe_mode:
                    safe_mode = False
                    print("Safe mode disabled. First converged value will be used.")
                else:
                    safe_mode = True
                    print("Safe mode enabled. All subsequent values must be converged for parameters to be chosen.")
            case "4":
                threshold_k = get_float("Enter a new value for k-points cutoff (kbar): ")
            case "5":
                threshold_cut = get_float("Enter a new value for planewaves cutoff (eV/atom): ")
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in convergence menu.")


def optimisation_menu():
    # defaults for now
    kx = 1 
    ky = 1 
    kz = 1
    planewave_val = 500
    while True:
        clear_screen()
        print("\n--- Optimisation Menu ---")
        print("1. Set up optimisation calculation")
        print("2. Check optimisation calculation results")
        print("3. Override k-points choice")
        print("4. Override planewave cutoff")
        print("0. Return to main menu \n")
        # print values for cutoffs for reference
        print(f"Current k_points = {kx}, {ky}, {kz}")
        print(f"Current planewave cutoff {planewave_val}\n")
        choice = input("\nChoose an optimisation option: ")

        match choice:
            case "1":
                print("Set up optimisation calculation: ")
                # functions to set up optimisation
                # pull converged INCAR etc from other folder
                # set up folder for opt calc
                # parameters for opt calc
                # job script for opt calc
            case "2":
                print("Path for converged calculation: ")
                # Export data from optimised calc
            case "3":
                kx = get_int("Enter a new number for kx points: ")
                ky = get_int("Enter a new number for ky points: ")
                kz = get_int("Enter a new number for kz points: ")
                ## function to edit kpoints file
            case "4":
                planewave_val = get_float("Enter a new value for planewave cutoff (eV): ")
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in optimisation menu.")


def phonopy_menu():
    while True:
        clear_screen()
        print("\n--- Phonopy Menu ---")
        print("1. Create displaced supercells.")
        print("2. Create force sets.")
        print("3. Generate BORN file.")
        print("4. Create primitive cell.")
        print("5. Generate band plot.")
        print("0. Return to main menu")
        choice = input("\nChoose phonopy option: ")

        match choice:
            case "1":
                print("Create displaced supercells: ")
                # read displacement size
                # phonopy produce displaced files
                # parameters for displaced cells
                # call job script
            case "2":
                print("Extract 1st derivative force sets data: ")
                # Show drifts values to help with symmetry
                # parameters for force sets calcs - what params to change?
                # Run force sets calc command
            case "3":
                print("Generating BORN file.")
                # Check for quad_data.json file - WHERE DOES THIS COME FROM?
                # If present, copy here and run calc
                # Call job for BORN calc
            case "4":
                print("Reducing cell to primitive.")
                # Phonopy command for producing primitive unit cell.
            case "5":
                print("Generating band plot.")
                # Phonopy command for plotting phonon bands.
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in phonopy menu.")


def phono3py_menu():
    while True:
        clear_screen()
        print("\n--- Phono3py Menu ---")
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
                path = get_file_path("POSCAR for error checking")
                # if file exists, try reading POSCAR
                if validate_file(path, silent):
                    check_poscar(path)
                else:
                    print("POSCAR does not exist.")
                input("Press Enter to continue...")
            case "5":
                print("Checking INCAR... ")
                # check for INCAR file path with autocompleter
                path = get_file_path("INCAR for error checking")
                # if file exists, try reading INCAR
                if validate_file(path, silent):
                    check_incar(path)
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


def workflow_menu():
    while True:
        clear_screen()
        print("\n--- Workflow Menu ---")
        print("1. Check status.")
        print("2. Construct workflow.")
        print("0. Return to main menu")
        choice = input("\nChoose a workflow menu option: ")

        match choice:
            case "1":
                print("Check status. ")
                # go through calculations and see what stage has been reached
                # look for output files of convergence, optimisation, phonons etc.
            case "2":
                print("Construct workflow. ")
                # some intuitive way of building a workflow of multiple stages
                # somehow allow it to construct dependant jobs etc.
            case "0":
                break
            case _:
                print("\nERROR: Invalid choice in workflow menu.")


def main_menu():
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
            case "0":
                print("Exiting program.")
                break
            case _:
                print("ERROR: Invalid selection in main menu.")


# Run the full menu system
def main():
    main_menu()
