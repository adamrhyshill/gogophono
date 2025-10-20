## packages
import os
from pathlib import Path
from prompt_toolkit import prompt
from prompt_toolkit.completion import PathCompleter


# completer to find file path
def get_file_path(prompt_str):
    print(f"File path for {prompt_str} : \n")
    completer = PathCompleter()
    path = prompt("Enter file path: ", completer=completer)
    return Path(path).absolute()


# function to check if file exists
def validate_file(path, silent=True):
    if not os.path.exists(path):
        if not silent:
            print("Path does not exist.")
        return False
    if not os.path.isfile(path):
        if not silent:
            print("Path is not a file.")
        return False
    if not os.access(path, os.R_OK):
        if not silent:
            print("No read permission.")
        return False
    if os.path.getsize(path) == 0:
        if not silent:
            print("File is empty.")
        return False
    if not silent:
        print(" File is valid.")
    return True
