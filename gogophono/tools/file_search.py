import pathlib

from gogophono.io_menu.output import say


def find_files(dir_read, string_search):
    dir_path = pathlib.Path(dir_read)
    # if handed a file, search the directory that contains it
    if dir_path.is_file():
        dir_path = dir_path.parent

    if string_search == "cif":
        file_list = list(dir_path.rglob("*.cif"))
        if not file_list:
            say("NO CIFS FOUND")
        return file_list
    elif string_search == "poscar":
        say("SEARCHING FOR POSCARS")
        # match solid VASP POSCAR files (POSCAR, POSCAR_1, ...) but exclude the
        # gas ".poscar" files, which are kept separate on purpose. A single glob
        # also avoids duplicate hits on case-insensitive filesystems (Windows).
        file_list = [
            p for p in dir_path.rglob("*POSCAR*") if p.suffix.lower() != ".poscar"
        ]
        if not file_list:
            say("NO POSCARS FOUND")
        return file_list
    elif string_search == "converge":
        say("SEARCHING FOR CONVERGENCE TESTS")
        file_list = list(dir_path.rglob("convergence_test.csv"))
        if not file_list:
            say("NO CONVERGENCE TESTS FOUND")
        return file_list
    elif string_search == "converge_full":
        say("SEARCHING FOR CONVERGENCE TESTS")
        file_list = list(dir_path.rglob("full_convergence_data.csv"))
        if not file_list:
            say("NO COMPLETED CONVERGENCE TESTS FOUND")
        return file_list
    elif string_search == "opt":
        file_list = list(dir_path.rglob("POSCAR.Opt"))
        if not file_list:
            say("NO COMPLETE OPTIMISATIONS FOUND")
        return file_list
    elif string_search == "gas":
        file_list = list(dir_path.rglob("*.poscar"))
        if not file_list:
            say("NO GAS POSCARS FOUND")
        return file_list
    else:
        say(f"UNKNOWN SEARCH TYPE: {string_search}")
        return []
