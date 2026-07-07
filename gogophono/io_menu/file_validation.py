## packages
import os
import re
import string
from pathlib import Path
from prompt_toolkit import prompt
from prompt_toolkit.completion import PathCompleter
from gogophono.io_menu.output import say


# completer to find file path
def get_file_path(prompt_str):
    print(f"File path for {prompt_str} : \n")
    completer = PathCompleter()
    path = prompt("Enter file path: ", completer=completer)
    return Path(path).absolute()


# check if converged directory contains files
def validate_conv_dir(path, silent=True):
    # does dir exist
    if not os.path.exists(path):
        say("Path does not exist.", silent=silent)
        return False
    # is it a directory
    if not os.path.isdir(path):
        say("Path is not a directory.", silent=silent)
        return False
    # paths for converged inputs
    incar_conv = Path(path / "INCAR_CONV")
    kpoints_conv = Path(path / "KPOINTS_CONV")
    # is INCAR a file
    if not os.path.isfile(incar_conv):
        say("Converged INCAR does not exist.", silent=silent)
        return False
    # does it contain data
    if os.path.getsize(incar_conv) == 0:
        say("Converged INCAR is empty.", silent=silent)
        return False
    # is KPOINTS a file
    if not os.path.isfile(kpoints_conv):
        say("Converged KPOINTS does not exist.", silent=silent)
        return False
    # does it contain data
    if os.path.getsize(kpoints_conv) == 0:
        say("Converged KPOINTS is empty.", silent=silent)
        return False
    # return true if all tests passed
    say(" Converged file is valid.", silent=silent)
    return True


# check if converged directory contains files
def validate_opt_dir(path, silent=True):
    # does dir exist
    if not os.path.exists(path):
        say("Path does not exist.", silent=silent)
        return False
    # is it a directory
    if not os.path.isdir(path):
        say("Path is not a directory.", silent=silent)
        return False
    # paths for converged inputs
    opt_poscar = Path(path / "POSCAR.Opt")
    # is INCAR a file
    if not os.path.isfile(opt_poscar):
        say("Optimised POSCAR does not exist.", silent=silent)
        return False
    # does it contain data
    if os.path.getsize(opt_poscar) == 0:
        say("Optimised POSCAR is empty.", silent=silent)
        return False
    # return true if all tests passed
    say(" Optimised file is valid.", silent=silent)
    return True


# function to check if file exists
def validate_file(path, silent=True):
    if not os.path.exists(path):
        say("Path does not exist.", silent=silent)
        return False
    if not os.path.isfile(path):
        say("Path is not a file.", silent=silent)
        return False
    if not os.access(path, os.R_OK):
        say("No read permission.", silent=silent)
        return False
    if os.path.getsize(path) == 0:
        say("File is empty.", silent=silent)
        return False
    say(" File is valid.", silent=silent)
    return True


def increment_label(label):
    # Separate number and letter
    num = "".join(filter(str.isdigit, label))
    letter = "".join(filter(str.isalpha, label))

    # If there's no letter yet, start with 'A'
    if not letter:
        return f"{num}A"

    # Move to the next letter
    alphabet = string.ascii_uppercase
    idx = alphabet.index(letter)
    next_letter = alphabet[(idx + 1) % len(alphabet)]

    return f"{num}{next_letter}"


def parse_label(label):
    num = int("".join(filter(str.isdigit, label)))
    letter = "".join(filter(str.isalpha, label))
    return num, letter


def max_label(labels):
    # Convert each label into a sortable tuple
    parsed = [(parse_label(lbl), lbl) for lbl in labels]
    # Max uses tuple ordering: (number, letter)
    return max(parsed)[1]


def find_opt_dirs(parent_folder):
    # search folder for all folders with optimisation in the name
    opt_dirs_list = [
        opt_dir
        for opt_dir in parent_folder.iterdir()
        if opt_dir.is_dir() and "optimisation" in opt_dir.name.lower()
    ]
    return opt_dirs_list


def extract_label(dir_path):
    # Match: digits + optional letters, followed by "_optimisation"
    folder_name = Path(dir_path).name
    # print(folder_name)
    match = re.match(r"^(\d+[A-Za-z]?)_", folder_name)
    # print(match)
    return match.group(1) if match else None


def find_opt_final(parent_folder, silent=True):
    opt_dirs_list = find_opt_dirs(parent_folder)

    say(opt_dirs_list, silent=silent)

    # find labels from folder names
    labels = [extract_label(opt_dir) for opt_dir in opt_dirs_list]

    say(labels, silent=silent)
    # parse label to find max one
    max_label_folder = max_label(labels)
    max_path = Path(parent_folder / f"{max_label_folder}_structure_optimisation")

    return max_path
