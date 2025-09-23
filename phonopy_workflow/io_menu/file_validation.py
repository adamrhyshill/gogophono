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
def validate_file(path):
    if not os.path.exists(path):
        print("Path does not exist.")
        return False
    if not os.path.isfile(path):
        print("Path is not a file.")
        return False
    if not os.access(path, os.R_OK):
        print("No read permission.")
        return False
    if os.path.getsize(path) == 0:
        print("File is empty.")
        return False
    print(" File is valid.")
    return True
