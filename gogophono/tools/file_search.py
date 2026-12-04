import pathlib

from gogophono.io_menu.output import say


def find_files(dir_read, string_search):
    dir_path = pathlib.Path(dir_read)
    # if handed a file, search the directory that contains it
    if dir_path.is_file():
        dir_path = dir_path.parent

    if string_search == "cif":
        # CIFs and magnetic CIFs (.mcif, e.g. from MAGNDATA), which carry the
        # magnetic order
        file_list = [
            p for p in dir_path.rglob("*.*cif")
            if p.is_file() and p.suffix.lower() in (".cif", ".mcif")
        ]
        if not file_list:
            say("NO CIFS FOUND")
        return file_list
    elif string_search == "vasp":
        # structure files named <name>.vasp (any case); ones with POSCAR in the
        # name are already picked up as POSCARs by the "poscar" search
        file_list = [
            p for p in dir_path.rglob("*.[vV][aA][sS][pP]")
            if p.is_file() and "POSCAR" not in p.name
        ]
        if not file_list:
            say("NO .VASP FILES FOUND")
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
    elif string_search == "converge_ready":
        # convergence ready for optimisation: processed tests, plus structures
        # that inherited their parent's settings (convergence/inherit.py) and
        # so have no convergence data of their own. Returns a file inside each
        # 0_convergence_test either way, so .parent is the folder.
        say("SEARCHING FOR CONVERGENCE TESTS")
        found = list(dir_path.rglob("full_convergence_data.csv"))
        found += [
            p for p in dir_path.rglob("convergence_inherited.json")
            if not (p.parent / "full_convergence_data.csv").exists()
        ]
        file_list = sorted(found)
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
