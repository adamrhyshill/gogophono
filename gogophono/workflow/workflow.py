from dataclasses import dataclass, field
from pathlib import Path
from gogophono.tools import common_file_conversion
from gogophono.tools.file_search import find_files
from gogophono.convergence import conv_process
from gogophono.convergence import magnetic_screen
from gogophono.optimisation import opt_process
from gogophono.phonopy_calcs import phonopy_process
from gogophono.phono3py_calcs import phono3py_process
from gogophono.tensors import electrical
from gogophono.transport import amset_runs
from gogophono.io_menu.file_validation import (
    validate_conv_dir,
    validate_opt_dir,
    find_opt_final,
)
from gogophono.io_menu.output import say, progress, wrap
import gogophono.io_menu.hpc_scripts as hpc
from gogophono.tools import housekeeping
from gogophono.tools import submission
from gogophono.tools import supersede
from gogophono.tools import symmetry
import gogophono.tools.vasp_parse as vp
import csv
import json
import re
import os
import shutil

# structure folders produced for gas-phase reference molecules; these only ever
# run an optimisation to provide a baseline energy, so the phonon batch skips
# them (they carry a POSCAR.Opt but phonons of an isolated molecule are not the
# high-throughput target).
GAS_DIR_NAME = "Gas_mols"

# the phonopy calculation folder that sits alongside each optimisation folder
PHON_DIR_NAME = "2_phonopy_calcs"
# the phono3py folder, alongside it
PHON3PY_DIR_NAME = phonopy_process.PHON3PY_DIR_NAME

CONV_DIR_NAME = "0_convergence_test"
# folders gogophono creates inside a structure folder. POSCARs below them are
# a stage's inputs or outputs (POSCAR.Opt, SPOSCAR, POSCAR-001, ...), never a
# new structure to converge.
_STAGE_DIR_NAMES = {
    CONV_DIR_NAME,
    magnetic_screen.MAG_DIR_NAME,
    phonopy_process.OPT_DIR_NAME,
    PHON_DIR_NAME,
    PHON3PY_DIR_NAME,
    phonopy_process.ELEC_DIR_NAME,
    phonopy_process.AMSET_DIR_NAME,
    phonopy_process.QHA_DIR_NAME,
    phonopy_process.LEGACY_QHA_DIR_NAME,
    phonopy_process.ANALYSIS_DIR_NAME,
    GAS_DIR_NAME,
}
# reoptimisation folders: 1A_..., 1B_...
_REOPT_DIR = re.compile(r"^1[A-Z]+_")


def _is_stage_dir(name):
    return name in _STAGE_DIR_NAMES or bool(_REOPT_DIR.match(name))


def _search_root(parent_dir):
    root = Path(parent_dir)
    return root.parent if root.is_file() else root


def _in_stage_folder(path, root):
    """True if ``path`` sits inside a gogophono stage folder below ``root``."""
    return any(_is_stage_dir(name) for name in path.relative_to(root).parts[:-1])


def _is_solid_poscar(path):
    # the same rule find_files(..., "poscar") uses: POSCAR, POSCAR_1, ... but
    # not the gas-phase ".poscar" files
    return (
        path.is_file()
        and "POSCAR" in path.name
        and path.suffix.lower() != ".poscar"
    )


def _is_structure_source(path):
    """A CIF, ``.mcif`` or ``<name>.vasp`` that conversion turns into a structure folder."""
    suffix = path.suffix.lower()
    return path.is_file() and (
        suffix in (".cif", ".mcif") or (suffix == ".vasp" and "POSCAR" not in path.name)
    )


def _sources_beside(folder):
    """CIF/.vasp files in ``folder`` that each get (or got) a folder of their own.

    A source named after the folder (``MgO/MgO.cif``) is converted in place, so
    it belongs with that folder's POSCAR and is not counted.
    """
    folder = Path(folder)
    return sorted(
        p.name for p in folder.iterdir()
        if _is_structure_source(p) and p.stem != folder.name
    )


def _shown(path, root):
    """``path`` relative to ``root`` where possible, for warnings."""
    try:
        return str(Path(path).relative_to(root)) or "."
    except ValueError:
        return str(path)


def warn_duplicate_names(struct_dirs, root=None):
    """Warn about structures that share a folder name; return those names.

    A structure is named after its folder, and progress lines, status tables
    and the supercell/mesh override CSVs identify structures by that name. Two
    ``pnma`` folders under different compounds run correctly - each keeps its
    own files - but cannot be told apart, and an override meant for one
    applies to both.
    """
    by_name = {}
    for struct_dir in struct_dirs:
        by_name.setdefault(Path(struct_dir).name, set()).add(Path(struct_dir))
    duplicates = {name: sorted(dirs) for name, dirs in by_name.items() if len(dirs) > 1}
    for name, dirs in sorted(duplicates.items()):
        where = ", ".join(_shown(d, root) for d in dirs) if root else ", ".join(map(str, dirs))
        print(
            f"WARNING: {len(dirs)} structures are called '{name}' ({where}). "
            "They run independently, but progress lines and status tables "
            f"cannot tell them apart, and a supercell or mesh override for "
            f"'{name}' applies to all of them. Rename the folders to unique "
            "names (e.g. SnSe_pnma, GeSe_pnma) - ideally before any jobs are "
            "submitted, as running jobs keep the old paths."
        )
    return sorted(duplicates)


# --- input layout check and fixes -------------------------------------------


@dataclass
class StructureEntry:
    """A structure folder the convergence setup would use (or already has)."""

    struct_dir: Path
    set_up: bool = False  # has a 0_convergence_test: never renamed
    sources: list = field(default_factory=list)  # CIF/.vasp files it comes from


@dataclass
class LayoutIssues:
    """Problems in an input folder that the convergence setup would warn about."""

    root: Path
    # (stray POSCAR, names of the CIF/.vasp files beside it)
    strays: list = field(default_factory=list)
    # structure name -> the entries sharing it
    duplicates: dict = field(default_factory=dict)
    # every structure name found, clashing or not
    names: set = field(default_factory=set)

    def __bool__(self):
        return bool(self.strays or self.duplicates)


def input_layout_issues(parent_dir):
    """Find stray POSCARs and clashing structure names under ``parent_dir``.

    Looks at the input files as they are, before any conversion: each CIF or
    ``.vasp`` counts as the structure folder it will become, each folder with
    one POSCAR as a structure, and each folder already set up as one. Stage
    folders are not entered. A stray POSCAR's folder is left out of the name
    check, since nothing in it is set up until the stray is dealt with.
    """
    root = _search_root(parent_dir)
    issues = LayoutIssues(root=root)
    entries = {}

    def entry(struct_dir, set_up):
        found = entries.setdefault(struct_dir, StructureEntry(struct_dir))
        found.set_up = found.set_up or set_up
        return found

    for dirpath, dirnames, filenames in os.walk(root):
        folder = Path(dirpath)
        set_up = CONV_DIR_NAME in dirnames
        # never look inside stage folders (or Gas_mols)
        dirnames[:] = [d for d in dirnames if not _is_stage_dir(d)]
        files = [folder / name for name in filenames]
        poscars = [p for p in files if _is_solid_poscar(p)]
        sources = [p for p in files if _is_structure_source(p)]
        nested = [p for p in sources if p.stem != folder.name]

        if set_up:
            entry(folder, True)
        elif len(poscars) == 1 and nested:
            issues.strays.append((poscars[0], sorted(p.name for p in nested)))
            continue
        elif len(poscars) == 1:
            entry(folder, False)
        for src in sources:
            target = folder if src.stem == folder.name else folder / src.stem
            entry(target, (target / CONV_DIR_NAME).is_dir()).sources.append(src)

    by_name = {}
    for found in entries.values():
        by_name.setdefault(found.struct_dir.name, []).append(found)
    issues.names = set(by_name)
    issues.duplicates = {
        name: sorted(group, key=lambda e: e.struct_dir)
        for name, group in sorted(by_name.items()) if len(group) > 1
    }
    issues.strays.sort()
    return issues


def plan_prefix_renames(issues):
    """Renames that give clashing structures ``<parent folder>_<name>``.

    Returns ``(renames, unresolved)``: ``renames`` is a list of ``(old, new)``
    paths - each source file, and the structure folder if it exists - for
    every clashing structure not yet set up; ``unresolved`` lists messages
    for clashes this cannot fix (set-up structures keep their names, and a new
    name must be free and unique).
    """
    renames, unresolved = [], []
    # a new name must not match any structure that keeps its name
    taken = set(issues.names)
    plans = []
    for name, group in issues.duplicates.items():
        movable = [e for e in group if not e.set_up]
        fixed = [e for e in group if e.set_up]
        if not movable:
            unresolved.append(
                f"'{name}': " + ", ".join(_shown(e.struct_dir, issues.root) for e in fixed)
                + " are already set up, so they keep their names."
            )
            continue
        for found in movable:
            plans.append((name, found, f"{found.struct_dir.parent.name}_{name}"))

    new_names = [new for _, _, new in plans]
    for name, found, new_name in plans:
        new_dir = found.struct_dir.with_name(new_name)
        clash = (
            new_names.count(new_name) > 1
            or new_name in taken
            or new_dir.exists()
            or any(src.with_name(new_name + src.suffix).exists() for src in found.sources)
        )
        if clash:
            unresolved.append(
                f"'{name}': {_shown(found.struct_dir, issues.root)} cannot become "
                f"'{new_name}' (that name is already used) - rename it by hand."
            )
            continue
        for src in found.sources:
            renames.append((src, src.with_name(new_name + src.suffix)))
        if found.struct_dir.is_dir():
            renames.append((found.struct_dir, new_dir))
    return renames, unresolved


def apply_renames(renames):
    """Carry out ``(old, new)`` renames: files first, then folders.

    A file converted in place (``pnma/pnma.vasp``) is inside the folder being
    renamed, so it is renamed before its folder moves.
    """
    files = [(old, new) for old, new in renames if not Path(old).is_dir()]
    folders = [(old, new) for old, new in renames if Path(old).is_dir()]
    for old, new in files + folders:
        Path(old).rename(new)


def move_stray_poscar(poscar, folder_name):
    """Move a stray POSCAR into ``<its folder>/<folder_name>/POSCAR``."""
    poscar = Path(poscar)
    name = folder_name.strip()
    if not name or any(c in name for c in '/\\:') or name in (".", ".."):
        raise ValueError(f"'{folder_name}' is not a usable folder name")
    if "POSCAR" in name:
        # the POSCAR search matches names containing POSCAR, folders included
        raise ValueError("the folder name must not contain 'POSCAR'")
    if _is_stage_dir(name):
        raise ValueError(f"'{name}' is a gogophono stage folder name")
    target = poscar.parent / name
    if target.exists():
        raise ValueError(f"{target} already exists")
    target.mkdir()
    return poscar.rename(target / "POSCAR")


def _set_up_structures(root):
    """Structure folders under ``root`` that already have a convergence test."""
    root = Path(root)
    # a 0_convergence_test inside another stage folder (or Gas_mols) is not a
    # structure of this batch
    return [
        conv.parent for conv in root.rglob(CONV_DIR_NAME)
        if conv.is_dir() and not _in_stage_folder(conv, root)
    ]


def starting_poscars(parent_dir, warn=False):
    """POSCARs under ``parent_dir`` that still need a convergence test.

    Leaves out every POSCAR inside a stage folder, and structures whose folder
    already has a ``0_convergence_test`` (set up on an earlier pass), so a
    folder can be re-scanned at any point in the workflow without resubmitting
    anything.

    A folder holding more than one POSCAR is left out too: the convergence
    test goes in ``<folder>/0_convergence_test``, so a second structure would
    overwrite the first. So is a POSCAR sitting beside CIF/.vasp files that get
    folders of their own (a compound folder such as ``SnSe/`` holding
    ``SnSe_pnma.vasp``): setting it up would make the compound folder a
    structure with the phases nested inside it, and it is unclear which is
    wanted. With ``warn`` each such folder is reported, and so are structures
    that would share a name (see :func:`warn_duplicate_names`).
    """
    root = _search_root(parent_dir)
    by_folder = {}
    for poscar in find_files(root, "poscar"):
        if _in_stage_folder(poscar, root):
            continue
        if (poscar.parent / CONV_DIR_NAME).exists():
            continue
        by_folder.setdefault(poscar.parent, []).append(poscar)

    starting = []
    for folder, poscars in sorted(by_folder.items()):
        if len(poscars) > 1:
            if warn:
                names = ", ".join(sorted(p.name for p in poscars))
                print(
                    f"WARNING: {folder} holds {len(poscars)} POSCARs ({names}). "
                    "They would share one 0_convergence_test and overwrite each "
                    "other, so none of them is set up. Give each structure its "
                    "own folder."
                )
            continue
        sources = _sources_beside(folder)
        if sources:
            if warn:
                print(
                    f"WARNING: {poscars[0]} sits beside structure files that "
                    f"get folders of their own ({', '.join(sources)}). Setting "
                    "it up would make this folder a structure with those "
                    "nested inside it, so neither the POSCAR nor those files "
                    "are set up. If the POSCAR is a stray copy, delete it; if "
                    "it is a structure you want, move it into a folder of its "
                    "own. Then run this again."
                )
            continue
        starting.extend(poscars)

    if warn:
        warn_duplicate_names(
            {p.parent for p in starting} | set(_set_up_structures(root)), root
        )
    return sorted(starting)

# find_files is re-exported here so existing ``workflow.find_files`` references
# keep working; it lives in tools.file_search to avoid a circular import with
# common_file_conversion.
__all__ = ["find_files"]


def _describe_exc(exc):
    """``Type: message`` for a batch ERROR line, never blank.

    ``str(exc)`` alone is empty for message-less exceptions (a bare
    StopIteration from ase.io.read, an AssertionError) and only the key for a
    KeyError, which left the per-structure ERROR lines unreadable.
    """
    message = str(exc)
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


def cif_convert_batch(CIF_dir):
    """Convert every new CIF under ``CIF_dir`` into a structure folder + POSCAR.

    Returns what this call created - each new structure folder, or the POSCAR
    written into an existing one - so the menu can remove them again if the
    user cancels before anything is submitted.
    """
    # search for cifs
    say("scanning all CIFs")
    root = _search_root(CIF_dir)
    file_list = find_files(root, "cif")
    created = []
    if not file_list:
        return created

    success = already = 0
    skipped = []
    for src in progress(sorted(file_list)):
        # a CIF a stage wrote or the user dropped into a stage folder is not a
        # new structure; and one removed earlier in this pass (a stale copy
        # cleared below) is gone
        if _in_stage_folder(src, root) or not src.exists():
            continue
        # a CIF already in a folder named after it (MgO/MgO.cif) is converted
        # in place; any other CIF gets its own folder beside it, so CIFs with
        # the same name in different subfolders don't collide
        in_place = src.parent.name == src.stem
        if in_place and (src.parent.parent / src.name).exists():
            # a copy an older version left behind beside the original, which
            # sits one level up and is handled there
            continue
        dir_path = src.parent if in_place else src.parent / src.stem
        # converted on an earlier pass: leave its POSCAR (and any runs built
        # on it) alone, so the folder can be re-scanned at any stage
        if (dir_path / "POSCAR").exists():
            already += 1
            continue
        if not in_place and any(_is_solid_poscar(p) for p in src.parent.iterdir()):
            # a CIF beside a POSCAR is ambiguous: converting it would nest a
            # structure inside the POSCAR's folder. Neither is set up;
            # starting_poscars reports the folder once, with what to do
            continue
        say(f"Running path {src}")
        # path to copy cif into its own folder
        dest_name = dir_path / src.name
        new_dir = not dir_path.exists()
        try:
            os.makedirs(dir_path, exist_ok=True)
            # copy the cif that was actually found (not a reconstructed path)
            if not in_place:
                shutil.copy(src, dest_name)
            # files already there are not this pass's to remove on a cancel
            existing = {
                dir_path / name
                for name in (symmetry.INPUT_CELL_NAME, symmetry.RECORD_NAME)
                if (dir_path / name).exists()
            }
            # standardised straight away, while the moments a magnetic CIF
            # carries are still at hand
            common_file_conversion.conversion(
                batch=True, file_path=dest_name, fmt_in="cif", fmt_out="vasp",
                standardise=True,
            )
            # cif_convert reports an unreadable cif and returns without a
            # POSCAR rather than raising, so check for the output itself
            if not (dir_path / "POSCAR").exists():
                raise ValueError("no POSCAR was produced from the CIF")
            success += 1
            if new_dir:
                created.append(dir_path)
            else:
                created += [
                    p for p in (
                        dir_path / "POSCAR",
                        dir_path / symmetry.INPUT_CELL_NAME,
                        dir_path / symmetry.RECORD_NAME,
                    ) if p.exists() and p not in existing
                ]
        except Exception as exc:
            skipped.append(src.name)
            print(f"ERROR processing {src}: {_describe_exc(exc)}")
            print(
                f"  Skipped {src.name}: no POSCAR made, so the later batch "
                "steps will not pick it up."
            )
        finally:
            # remove the copied cif either way, so a rerun doesn't find a
            # stray cif in the subfolder (the original is untouched); then
            # drop the folder if that leaves it empty - a cif that failed to
            # convert gets no folder, and a stale one from an older run that
            # kept the failed copy is cleared. A folder that holds anything
            # else (a POSCAR, earlier calculations) is never removed. A cif
            # converted in place is the user's own file and is kept.
            if not in_place:
                dest_name.unlink(missing_ok=True)
                if dir_path.is_dir() and not any(dir_path.iterdir()):
                    dir_path.rmdir()
    say(
        f"CIF conversion complete: {success} converted, {already} already "
        f"converted, {len(skipped)} failed."
    )
    if skipped:
        print(
            f"Skipped (unreadable, left out of later steps): {', '.join(skipped)}"
        )
    return created


def vasp_convert_batch(vasp_dir):
    """Give every new ``<name>.vasp`` under ``vasp_dir`` its own structure folder.

    ``SnSe/pnma.vasp`` becomes ``SnSe/pnma/POSCAR`` - the same layout CIF
    conversion makes - so several phases can sit side by side in one compound
    folder. The file is read with ASE and written as a VASP 5 POSCAR (element
    line included, fractional coordinates, atom order kept), so an unreadable
    file is caught here rather than at the convergence stage. The ``.vasp``
    file itself is never changed or removed.

    Follows :func:`cif_convert_batch`: files inside stage folders are ignored,
    one already in a folder named after it (``pnma/pnma.vasp``) is converted in
    place, a folder that already has a POSCAR is left alone, and a ``.vasp``
    sitting beside a POSCAR is reported rather than converted. Files with
    ``POSCAR`` in their name are left to the POSCAR search.

    Returns what this call created (new folders, or POSCARs written into
    existing ones) so the menu can remove them if the user cancels.
    """
    from ase.io import read as ase_read, write as ase_write

    say("scanning all .vasp files")
    root = _search_root(vasp_dir)
    created = []
    success = already = 0
    skipped = []
    for src in progress(sorted(find_files(root, "vasp"))):
        if _in_stage_folder(src, root):
            continue
        in_place = src.parent.name == src.stem
        dir_path = src.parent if in_place else src.parent / src.stem
        if (dir_path / "POSCAR").exists():
            already += 1
            continue
        if not in_place and any(_is_solid_poscar(p) for p in src.parent.iterdir()):
            # a POSCAR beside it: ambiguous which is wanted, so neither is set
            # up - starting_poscars reports the folder once, with what to do
            continue
        say(f"Running path {src}")
        new_dir = not dir_path.exists()
        try:
            atoms = ase_read(str(src), format="vasp")
            if len(atoms) == 0:
                raise ValueError("no atoms in the file")
            os.makedirs(dir_path, exist_ok=True)
            ase_write(
                str(dir_path / "POSCAR"), atoms, format="vasp", direct=True, sort=False
            )
            success += 1
            created.append(dir_path if new_dir else dir_path / "POSCAR")
        except Exception as exc:
            skipped.append(src.name)
            print(f"ERROR processing {src}: {_describe_exc(exc)}")
            print(
                f"  Skipped {src.name}: no POSCAR made, so the later batch "
                "steps will not pick it up."
            )
            (dir_path / "POSCAR").unlink(missing_ok=True)
            if new_dir and dir_path.is_dir() and not any(dir_path.iterdir()):
                dir_path.rmdir()
    say(
        f".vasp conversion complete: {success} converted, {already} already "
        f"converted, {len(skipped)} failed."
    )
    if skipped:
        print(
            f"Skipped (unreadable, left out of later steps): {', '.join(skipped)}"
        )
    return created


def _snapshot(folder, names):
    """A function that puts the files ``names`` in ``folder`` back as they are now."""
    saved = {
        name: (folder / name).read_bytes() if (folder / name).is_file() else None
        for name in names
    }

    def restore():
        for name, content in saved.items():
            if content is None:
                (folder / name).unlink(missing_ok=True)
            else:
                (folder / name).write_bytes(content)

    return restore


# magnetic elements (vasp_parse.magnetic_elements) that are usually d0 or d10
# in compounds, so their spin-polarised start normally relaxes to no moment
USUALLY_NONMAGNETIC = ("Sc", "Ti", "Cu")


def standardise_structures(poscars):
    """Symmetrise each structure before its convergence test is set up.

    Each POSCAR is standardised under its structure.yaml settings (see
    :func:`gogophono.tools.symmetry.prepare_structure`); one already done with
    the same settings is left as it is. Returns ``(ready, undo)``: the POSCARs
    that can be set up (a structure that cannot be standardised is reported
    and left out) and, for the menu to register, a function per changed
    structure that restores its files should the option be cancelled.
    """
    ready, undo, failed, unordered, usually_not = [], [], [], [], []
    names = ("POSCAR", symmetry.INPUT_CELL_NAME, symmetry.RECORD_NAME)
    for poscar in progress(poscars):
        poscar = Path(poscar)
        restore = _snapshot(poscar.parent, (poscar.name, *names[1:]))
        try:
            record, changed = symmetry.prepare_structure(poscar)
        except symmetry.SymmetryError as exc:
            failed.append(poscar.parent.name)
            print(f"ERROR standardising {poscar}: {exc}")
            continue
        if changed:
            undo.append((restore, poscar.parent))
        if symmetry.needs_magnetic_order(record):
            unordered.append(poscar.parent.name)
            if set(record.get("magnetic_elements") or ()) <= set(USUALLY_NONMAGNETIC):
                usually_not.append(poscar.parent.name)
        ready.append(poscar)
    if failed:
        print(
            f"Not set up (could not be standardised): {', '.join(failed)}. Fix "
            "them, or give them a different symprec in structure.yaml, and run "
            "this again."
        )
    if unordered:
        shown = ", ".join(unordered[:8]) + (" ..." if len(unordered) > 8 else "")
        print(
            f"NOTE: {len(unordered)} structure(s) contain magnetic elements but no "
            f"magnetic order is given ({shown}). The convergence test starts them "
            "ferromagnetic; after it, Batch convergence -> 'Magnetic order screen' "
            "finds each ground state (extended materials) before optimisation. To "
            "set an order yourself instead: Tools -> 'Write a structure.yaml "
            "template'."
        )
    if usually_not:
        shown = ", ".join(usually_not[:8]) + (" ..." if len(usually_not) > 8 else "")
        print(
            f"  Of these, {shown} only contain {'/'.join(USUALLY_NONMAGNETIC)}, which "
            "are usually non-magnetic in compounds (Ti4+ in SrTiO3, Cu+ in Cu2Se): "
            "if the convergence test's moments vanish, they are recorded as "
            "non-magnetic and the rest runs without spin polarisation."
        )
    return ready, undo


_TEMPLATE_HEADER = """\
# gogophono structure settings
#
# Every structure is symmetrised (spglib, as phonopy uses) before its first
# calculation. Settings at the top of this file apply to every structure in
# this folder and below; entries under 'structures:' apply to the structure
# folder of that name (shell patterns such as 'Fe*' are allowed). A
# structure.yaml inside a structure's own folder overrides this one.
#
#   cell:    conventional | primitive | input   (default: {cell})
#            A magnetic order is always kept, so the cell is never smaller
#            than the magnetic cell.
#   setting: standard | input   (default: standard)
#            standard: the International Tables setting (Pbnm -> Pnma),
#            oriented a along x, b in the xy plane.
#            input: keep the input's setting, axis labels, origin and
#            orientation (Pbnm stays Pbnm), symmetrised in place; the same
#            as cell: input. Exported tensors come in both frames anyway.
#   symprec: symmetry tolerance in Angstrom    (default: {symprec:g})
#   magmom:  {{Fe: 5.0}}   starting moments per element (ferromagnetic)
#            [5, -5, ...] one per site, in the order of the input file
#            off           non-magnetic, whatever the composition
#   k:       [0.5, 0.5, 0.5]   antiferromagnetic propagation vector, in the
#            reciprocal basis of the conventional cell: each magnetic site
#            gets +- its element's magmom, the sign of cos(2 pi k.(r - r0))
#            from the first magnetic site r0. Needs magmom per element.
#            Perovskites: [0, 0, 0.5] = A-type, [0, 0.5, 0.5] = C-type,
#            [0.5, 0.5, 0.5] = G-type; rock salt: [0.5, 0.5, 0.5] = AFM-II.
#   u:       auto (Materials Project U for oxides/fluorides, default) | off |
#            {{Fe: 4.0}} values in eV on the d states
#
# Without a magmom, magnetic extended materials go through the magnetic order
# screen after their convergence test (Batch convergence -> Magnetic order
# screen), which computes FM, ferrimagnetic and antiferromagnetic candidates
# and keeps the lowest in energy. Giving magmom here skips the screen. A
# magnetic CIF (.mcif, e.g. from MAGNDATA) brings its own moments; a magmom
# given here takes precedence. Changes apply to structures that have no
# convergence test yet.

# cell: {cell}
# symprec: {symprec:g}
"""


def write_structure_settings_template(parent_dir):
    """Write a ``structure.yaml`` in ``parent_dir`` listing the magnetic structures.

    Every structure found under it (CIF, .mcif, .vasp or a POSCAR folder) that
    contains an element that usually carries a moment gets an entry with the
    composition's default moments and a commented-out antiferromagnetic line,
    so the batch's magnetic orders can be set from one file. Returns the path
    written, or None when a structure.yaml is already there (it is never
    overwritten).
    """
    root = _search_root(parent_dir)
    target = root / symmetry.SETTINGS_NAME
    if target.exists():
        print(f"{target} already exists; not overwritten.")
        return None

    elements = {}
    for path in sorted(find_files(root, "cif") + find_files(root, "vasp")):
        if _in_stage_folder(path, root):
            continue
        try:
            from pymatgen.core import Structure

            found = Structure.from_file(str(path)).composition.elements
            elements[path.stem] = sorted({str(e.symbol) for e in found})
        except Exception:
            continue
    for poscar in sorted(find_files(root, "poscar")):
        if _in_stage_folder(poscar, root) or not _is_solid_poscar(poscar):
            continue
        species = symmetry._poscar_species(poscar)
        if species:
            elements.setdefault(poscar.parent.name, sorted(set(species)))

    lines = [
        _TEMPLATE_HEADER.format(cell=symmetry.get_cell(), symprec=symmetry.get_symprec())
    ]
    magnetic = {
        name: [e for e in found if e in vp.magnetic_elements]
        for name, found in sorted(elements.items())
    }
    magnetic = {name: found for name, found in magnetic.items() if found}
    if magnetic:
        lines.append("structures:")
        for name, found in magnetic.items():
            moments = ", ".join(f"{e}: {vp.magnetic_elements[e]:g}" for e in found)
            lines += [
                f"  {_yaml_key(name)}:",
                f"    magmom: {{{moments}}}",
                "    # k: [0.5, 0.5, 0.5]   # uncomment for G-type antiferromagnetic order",
                "    # magmom: off          # or: not magnetic",
            ]
    else:
        lines.append("# No structure here contains an element that usually carries a moment.")
        lines.append("structures: {}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Wrote {target}: {len(magnetic)} of {len(elements)} structure(s) listed "
        "as potentially magnetic. Edit it, then set up the convergence tests."
    )
    return target


def _yaml_key(name):
    """``name`` quoted when YAML would not read it back as the same string."""
    loaded = None
    try:
        import yaml

        loaded = yaml.safe_load(f"{name}: 1")
    except Exception:
        pass
    if isinstance(loaded, dict) and list(loaded) == [name]:
        return name
    return "'" + name.replace("'", "''") + "'"


def POSCAR_convert_batch(POSCAR_dir, resources, poscars=None):
    """Set up and submit a convergence test for each new structure.

    ``poscars`` is a list already found by :func:`starting_poscars` (so a
    caller that scanned first doesn't scan, and warn, twice); otherwise the
    folder is scanned here.
    """
    say("Scanning for POSCARs")
    # only structures not yet set up - never POSCARs inside stage folders
    file_list = (
        poscars if poscars is not None else starting_poscars(POSCAR_dir, warn=True)
    )
    if not file_list:
        return
    say("Setting up convergence folders")
    success, failed = 0, 0
    for poscar_path in progress(file_list):
        say(f"Running path {poscar_path}")
        try:
            conv_process.conv_setup(poscar_path, resources)
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {poscar_path}: {_describe_exc(exc)}")
    print(f"Convergence setup complete: {success} succeeded, {failed} failed.")


# ---------------------------------------------------------------------------
# Collecting from unfinished runs
#
# Every collect step (convergence thresholds, the kappa mesh choice, the AMSET
# factor comparison and the AMSET transport results) can work from whichever
# runs have finished, but what it writes is then judged on part of the data -
# and the next stage takes it as final. So in a batch, a structure whose runs
# have not all finished is held back unless ``allow_partial``; the menus ask
# first (see :func:`unfinished_collects`), and the progress report asks for the
# step again once more runs finish.

COLLECT_STEPS = ("convergence", "kappa", "amset_convergence", "amset_production")


def _unfinished_convergence(conv_dir):
    """What is unfinished in a convergence test that has some results, or
    None (finished, nothing finished yet, or total unknown)."""
    from gogophono.workflow import status_report as sr

    _, done, total = sr.convergence_status(conv_dir)
    if total is not None and 0 < done < total:
        return f"{done} of {total} convergence points finished"
    return None


def _unfinished_kappa(struct_dir, mode="rta"):
    """The submitted meshes still without a result, for a structure with at
    least one result, as text - or None."""
    phon3 = Path(struct_dir) / PHON3PY_DIR_NAME
    if not phono3py_process._kappa_files(phon3, mode):
        return None
    queued = phono3py_process._queued_kappa_meshes(phon3, mode)
    if not queued:
        return None
    meshes = ", ".join("x".join(str(n) for n in m) for m in queued)
    return f"{len(queued)} submitted mesh(es) without a result ({meshes})"


def _unfinished_amset(struct_dir, stage):
    """``finished of total`` for an AMSET stage with some but not all runs
    finished, or None."""
    finished, total = amset_runs.run_counts(
        Path(struct_dir) / amset_runs.AMSET_DIR_NAME / stage
    )
    if 0 < finished < total:
        return f"{finished} of {total} AMSET {amset_runs.STAGE_NAMES[stage]} runs finished"
    return None


def _unfinished(struct_or_conv_dir, step, mode="rta"):
    if step == "convergence":
        return _unfinished_convergence(struct_or_conv_dir)
    if step == "kappa":
        return _unfinished_kappa(struct_or_conv_dir, mode)
    if step in ("amset_convergence", "amset_production"):
        return _unfinished_amset(struct_or_conv_dir, step.split("_", 1)[1])
    raise ValueError(f"step must be one of {COLLECT_STEPS}, not {step!r}")


def unfinished_collects(parent_dir, step, mode="rta"):
    """``[(structure, what is unfinished)]`` for the structures that collect
    ``step`` (one of :data:`COLLECT_STEPS`) would hold back: some of their
    runs have finished, but not all. Quiet - for a menu to ask about first."""
    root = _search_root(parent_dir)
    if step == "convergence":
        conv_dirs = sorted(p.parent for p in root.rglob("convergence_test.csv"))
        items = [(d.parent.name, d) for d in conv_dirs]
    else:
        # the structures _optimised_structure_dirs gives the batch, without
        # its note about superseded ones
        items = [
            (d.name, d)
            for d in sorted({p.parent.parent for p in root.rglob("POSCAR.Opt")})
            if d.name != GAS_DIR_NAME and not supersede.superseded_by(d)
        ]
    found = []
    for name, folder in items:
        try:
            detail = _unfinished(folder, step, mode)
        except Exception:
            detail = None  # the collect step itself reports what is wrong
        if detail:
            found.append((name, detail))
    return found


def _report_held_back(held):
    """Name the structures a collect step held back because runs are still
    unfinished."""
    if not held:
        return
    print(
        "\nHeld back - not every run has finished (queued, running, or stopped "
        "part way). Collect them once the rest finish, or choose to include "
        "unfinished ones when this step asks:"
    )
    for name, detail in held:
        print(f"  {name}: {detail}")


def batch_convergence_param_calc(
    parent_dir, safe_mode, threshold_cut, threshold_k, allow_partial=False
):
    """Compute the convergence thresholds (INCAR_CONV / KPOINTS_CONV) of every
    convergence test under ``parent_dir``.

    A test whose points have not all finished is held back unless
    ``allow_partial``: its thresholds would be judged against the finest point
    that ran, not the reference."""
    say("Convergence calculation batch")
    conv_file_list = find_files(parent_dir, "converge")
    if not conv_file_list:
        return
    say("Processing converged simulations")
    success, failed = 0, 0
    held = []
    for conv_file_path in progress(conv_file_list):
        say(f"Running path {conv_file_path}")
        if not allow_partial:
            detail = _unfinished_convergence(conv_file_path.parent)
            if detail:
                held.append((conv_file_path.parent.parent.name, detail))
                continue
        try:
            poscar_file_path = conv_file_path.with_name("POSCAR")
            conv_process.process_conv(
                poscar_file_path,
                conv_file_path,
                threshold_k,
                threshold_cut,
                safe_mode,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {conv_file_path}: {_describe_exc(exc)}")
    print(
        f"Convergence processing complete: {success} succeeded, {failed} failed"
        + (f", {len(held)} held back." if held else ".")
    )
    _report_held_back(held)


def _last_change_age(folder):
    """Seconds since any file in ``folder`` or its direct subfolders last
    changed, or None when it holds no files."""
    import time

    folder = Path(folder)
    stamps = []
    for path in [folder, *(p for p in folder.iterdir() if p.is_dir())]:
        stamps += [p.stat().st_mtime for p in path.iterdir() if p.is_file()]
    if not stamps:
        return None
    return time.time() - max(stamps)


def unfinished_convergence_tests(parent_dir, queue=None):
    """The convergence tests under ``parent_dir`` that could be (re)submitted.

    Every structure folder with a ``0_convergence_test`` whose sweep has not
    finished and has not been processed: failed ones, ones stopped part way,
    ones that never started, and ones whose setup stopped before the job
    script was written.

    ``queue`` is :func:`hpc.queued_jobs`'s answer. A test with a job in it is
    still returned, with its job ids in ``in_queue``, so the caller can say why
    it is left alone; the others are then known to have stopped. With the queue
    unknown (None) that cannot be told from the files, so each row carries the
    status the progress report gives it and how long ago its output last
    changed.

    Returns a list of dicts: ``name``, ``conv_dir``, ``status``, ``idle`` (text,
    or "" when unknown), ``needs_setup`` (no job script yet) and ``in_queue``
    (job ids, [] when none or unknown).
    """
    from gogophono.workflow import status_report as sr

    known = queue is not None

    root = _search_root(parent_dir)
    rows = []
    for struct_dir in sorted(_set_up_structures(root)):
        conv = struct_dir / CONV_DIR_NAME
        text, done, total = sr.convergence_status(conv)
        if (total is not None and done >= total) or validate_conv_dir(conv):
            continue  # finished, inherited or already processed
        script = conv / conv_process.CONV_SCRIPT_NAME
        needs_setup = not script.is_file()
        in_queue = hpc.jobs_in(conv, queue)
        no_output = text.startswith(("queued", sr.NOT_SUBMITTED))
        if in_queue:
            status = f"in the queue (job {', '.join(in_queue)})"
        elif needs_setup:
            status = "not submitted (setup stopped before the job script)"
        elif known and no_output:
            state = submission.job_state(conv, conv_process.CONV_SCRIPT_NAME)
            status = (
                "never queued (dry run or refused submission)"
                if state == "prepared"
                else "not in the queue, no output (never ran)"
            )
        elif known and text.startswith("running"):
            status = "stopped" + text[len("running"):]
        elif no_output:
            state = submission.job_state(conv, conv_process.CONV_SCRIPT_NAME)
            status = {
                "prepared": "never queued (dry run or refused submission)",
                "submitted": "submitted, no output yet - may still be queued",
            }.get(state, "no output yet - may still be queued, or never submitted")
        elif text.startswith("running"):
            # the report says "running" for any unfinished sweep without a
            # failure marker; here that is the open question
            status = "unfinished" + text[len("running"):]
        else:
            status = text
        age = _last_change_age(conv)
        rows.append({
            "name": struct_dir.name if struct_dir == root else _shown(struct_dir, root),
            "conv_dir": conv,
            "status": status,
            "idle": "" if age is None else _ago(age),
            "needs_setup": needs_setup,
            "in_queue": in_queue,
        })
    return rows


def print_unfinished_rows(rows):
    """Print the rows of :func:`unfinished_convergence_tests` or
    :func:`unfinished_force_runs` as a numbered table."""
    width = max(len("structure"), *(len(r["name"]) for r in rows))
    print(f"  {'#':>3}  {'structure':<{width}}  {'last output':>11}  status")
    for i, r in enumerate(rows, 1):
        idle = f"{r['idle']} ago" if r["idle"] else "?"
        print(f"  {i:>3}  {r['name']:<{width}}  {idle:>11}  {r['status']}")


def batch_resubmit_convergence(conv_dirs, resources=None, setup_resources=None):
    """Resubmit each convergence test in ``conv_dirs``.

    ``resources`` None keeps each existing job script as it is; otherwise the
    scripts are rewritten for it. ``setup_resources`` is used for a test whose
    setup stopped before its job script was written (it is set up again); with
    neither given such a test is skipped. A test with a job still in the SLURM
    queue is skipped. Returns the number queued.
    """
    # asked once for the batch, just before submitting
    queue = hpc.queued_jobs() or {}
    queued, failed = 0, 0
    for conv_dir in progress(conv_dirs):
        needs_setup = not (Path(conv_dir) / conv_process.CONV_SCRIPT_NAME).is_file()
        use = resources or (setup_resources if needs_setup else None)
        try:
            ok = conv_process.resume_convergence(conv_dir, use, queue)
        except Exception as exc:
            print(f"ERROR processing {conv_dir}: {_describe_exc(exc)}")
            ok = False
        if ok:
            queued += 1
        else:
            failed += 1
    print(
        f"\nResubmission complete: {queued} queued, {failed} not queued "
        "(reasons above)."
    )
    return queued


def batch_optimise_calc(parent_dir, override, conv_values, resources):
    say("Running batch optimisation calculation")
    # processed convergence tests, and structures that inherited their parent's
    # converged settings (soft-mode distortions)
    conv_file_list = find_files(parent_dir, "converge_ready")
    if not conv_file_list:
        return
    say("Setting up optimisation simulations")
    success, failed, skipped = 0, 0, 0
    done, queued, screening = [], [], []
    for conv_file_path in progress(conv_file_list):
        conv_file_path = Path(conv_file_path)
        say(f"Running path {conv_file_path}")
        # parent folder
        conv_parent = conv_file_path.parent

        if not validate_conv_dir(conv_parent):
            skipped += 1
            print(f"NO CONVERGENCE DATA FOR {conv_file_path}! SKIPPING FILE")
            continue
        # a re-run of this step (e.g. after new structures were added) must not
        # queue the existing ones again
        if _skip_existing_optimisation(
            conv_parent.parent / "1_structure_optimisation",
            conv_parent.parent.name, done, queued,
        ):
            skipped += 1
            continue
        # a magnetic material waits for its magnetic order (and cell) first
        try:
            if magnetic_screen.blocks_optimisation(conv_parent.parent):
                skipped += 1
                screening.append(conv_parent.parent.name)
                continue
        except Exception as exc:
            failed += 1
            print(f"ERROR checking {conv_parent.parent.name}: {_describe_exc(exc)}")
            continue

        try:
            # use per-file converged values unless the user overrode them,
            # without mutating the shared conv_values passed in
            file_conv_values = conv_values
            if not override:
                file_conv_values = conv_process.get_conv_val(conv_parent)
            opt_process.opt_setup(
                conv_parent,
                file_conv_values,
                override,
                True,
                resources,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {conv_file_path}: {_describe_exc(exc)}")
    print(
        f"Optimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing_optimisations(done, queued)
    if screening:
        shown = ", ".join(screening[:8]) + (" ..." if len(screening) > 8 else "")
        print(
            f"Waiting for their magnetic order screen: {shown}. Run Batch "
            "convergence -> 'Magnetic order screen' (it submits the candidate "
            "orders, then picks the ground state once they finish), then this "
            "step again."
        )


def batch_magnetic_screen(parent_dir, resources, dry_run=False, allow_incomplete=False):
    """Take every converged structure under ``parent_dir`` through the magnetic screen.

    For each structure with a processed convergence test and no optimisation
    yet, see :func:`magnetic_screen.advance`: structures that need no screen
    are passed (non-magnetic ones recorded as such), magnetic materials get
    their candidate orders submitted, and finished screens pick the ground
    state and move the structure into its magnetic cell. Run it again once the
    candidate runs finish. Returns the (structure, status) rows.
    """
    rows = []
    for conv_file in progress(find_files(parent_dir, "converge_ready")):
        conv_dir = Path(conv_file).parent
        struct_dir = conv_dir.parent
        if not validate_conv_dir(conv_dir):
            continue
        if (struct_dir / "1_structure_optimisation").exists():
            rows.append((struct_dir.name, "already optimised"))
            continue
        try:
            status = magnetic_screen.advance(
                struct_dir, resources, dry_run, allow_incomplete
            )
        except Exception as exc:
            status = f"ERROR: {_describe_exc(exc)}"
        rows.append((struct_dir.name, status))
    if not rows:
        print(f"No structures with a processed convergence test under {parent_dir}.")
        return rows
    width = max(len(name) for name, _ in rows)
    print("\nMagnetic order screen:")
    for name, status in sorted(rows):
        print(f"  {name:<{width}}  {status}")
    if any(status.startswith(("submitted", "prepared", "waiting")) for _, status in rows):
        print(
            "Run this step again once the candidate runs have finished, to pick "
            "each ground state; optimisation waits for it."
        )
    return rows


def _skip_existing_optimisation(opt_folder, name, done, queued):
    """True (and noted in ``done`` / ``queued``) when ``opt_folder``'s
    optimisation is finished or already in the queue; see
    :func:`opt_process.optimisation_state`. A folder that was set up but never
    submitted is redone."""
    return _skip_existing(
        opt_process.optimisation_state(opt_folder), name, "optimisation",
        opt_folder, done, queued,
    )


def _skip_existing(state, name, what, folder, done, queued):
    """Whether a batch step should leave a structure alone, given its stage
    ``state`` (see :func:`gogophono.tools.submission.job_state`).

    Finished and submitted ones are skipped (noted in ``done`` / ``queued``, for
    :func:`_report_existing`); a stage that was only prepared - a dry run or a
    refused submission - is redone. Job scripts with no submission record and no
    output (queued before submissions were recorded) are skipped with a note,
    rather than risk queueing the same work twice.
    """
    if state == "complete":
        done.append(name)
        return True
    if state == "submitted":
        queued.append(name)
        return True
    if state == "unknown":
        print(
            f"{name}: a {what} job script exists but there is no record of its "
            "submission and no output yet - it may still be queued. SKIPPING. If "
            f"it was never submitted, delete {folder} and re-run this step."
        )
        queued.append(name)
        return True
    if state == "prepared":
        say(f"{name}: {what} set up but never submitted - redoing")
    return False


def _report_existing(done, queued, done_text="Already finished", stopped=None):
    """Name the structures a batch step left alone, and why. ``stopped`` says
    where a stopped one is carried on, when the stage has such an option."""
    if done:
        print(f"  {done_text} (left alone): {', '.join(sorted(done))}")
    if queued:
        print(
            f"  Already submitted - queued, running or stopped (left alone): "
            f"{', '.join(sorted(queued))}. "
            + (
                stopped or "To redo one, delete its folder for this stage and re-run."
            )
        )


def _report_existing_optimisations(done, queued):
    """Name the structures a batch optimisation left alone, and why."""
    if done:
        print(f"  Already optimised (left alone): {', '.join(sorted(done))}")
    if queued:
        print(
            f"  Already submitted - queued, running or stopped (left alone): "
            f"{', '.join(sorted(queued))}. A stopped one is restarted with Batch "
            "optimisation -> 5. Restart stalled optimisations, not here."
        )


def _phonopy_forces_state(struct_dir):
    """Stage state of a structure's harmonic force calculations."""
    phon = Path(struct_dir) / PHON_DIR_NAME
    return submission.job_state(
        phon,
        "phonopy_forces_VASP*.sub",
        done=(phon / "FORCE_SETS").is_file(),
        has_output=phon.is_dir() and any(d.is_dir() for d in phon.glob("disp-*")),
    )


def _born_state(struct_dir):
    """Stage state of a structure's dielectric / Born-charge calculation."""
    phon = Path(struct_dir) / PHON_DIR_NAME
    born = phon / "born_calc"
    return submission.job_state(
        born,
        "phonopy_born_VASP.sub",
        done=phonopy_process.born_ok(phon / "BORN"),
        has_output=(born / "vasprun.xml").is_file() or (born / "OUTCAR").is_file(),
    )


def _qha_volumes_state(qha_folder):
    """Stage state of a structure's QHA volume calculations."""
    vols = [d for d in Path(qha_folder).glob("vol_*") if d.is_dir()]
    started = any(
        (v / "OUTCAR").is_file() or (v / "vasprun.xml").is_file()
        or any(v.glob("Opt-*"))
        for v in vols
    )
    return submission.job_state(qha_folder, "vol_*/qha_vol_VASP.sub", has_output=started)


def _qha_phonons_state(qha_folder):
    """Stage state of a structure's QHA phonon force calculations."""
    started = any(d.is_dir() for d in Path(qha_folder).glob("vol_*/phonon/disp-*"))
    return submission.job_state(
        qha_folder, "vol_*/phonon/qha_forces_VASP*.sub", has_output=started
    )


def _force_constants_current(struct_dir):
    """True when FORCE_SETS and the force constants are already built from the
    current displacements and forces (nothing newer to read)."""
    phon = Path(struct_dir) / PHON_DIR_NAME
    force_sets = phon / "FORCE_SETS"
    if not (force_sets.is_file() and (phon / "force_constants.hdf5").is_file()):
        return False
    inputs = [phon / "phonopy_disp.yaml", *phon.glob("disp-*/vasprun.xml")]
    newest = max((p.stat().st_mtime for p in inputs if p.is_file()), default=0.0)
    return force_sets.stat().st_mtime >= newest


def _born_current(struct_dir):
    """True when a readable BORN file is already built from the current
    dielectric run (an unreadable one is built again)."""
    phon = Path(struct_dir) / PHON_DIR_NAME
    born, run = phon / "BORN", phon / "born_calc" / "vasprun.xml"
    return phonopy_process.born_ok(born) and born.stat().st_mtime >= run.stat().st_mtime


def batch_reopt_calc(parent_dir, incar_tag_change, incar_value_change, resources):
    say("Running batch reoptimisation calculation")
    say("Finding all completed optimisation simulations")
    opt_file_list = find_files(parent_dir, "opt")
    if not opt_file_list:
        return
    opt_parents = list({Path(f).parent.parent for f in opt_file_list})

    success, failed, skipped = 0, 0, 0
    for opt_parent in progress(opt_parents):
        say(f"Running path {opt_parent}")
        opt_path = opt_parent / "1_structure_optimisation"
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {opt_path}! SKIPPING FILE")
            continue
        try:
            # False: its latest stage has not finished (reopt_setup says so)
            if opt_process.reopt_setup(
                opt_path,
                incar_tag_change,
                incar_value_change,
                resources,
            ) is False:
                skipped += 1
                continue
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {opt_path}: {_describe_exc(exc)}")
    print(
        f"Reoptimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


def batch_gas_reopt_calc(parent_dir, incar_tag_change, incar_value_change, resources):
    """Batch reoptimise the gas-phase reference conformers with new INCAR tags.

    The gas counterpart of :func:`batch_reopt_calc`. When an energy-critical
    INCAR tag (e.g. IVDW, or ENCUT) is changed for the crystals, the gas
    reference molecules must be reoptimised with the same change, otherwise the
    solid and gas energies are no longer comparable and the lattice energies are
    wrong. This reoptimises the latest stage of every gas conformer found under
    ``<parent>/Gas_mols`` (``reopt_setup`` is stem-aware, so each molecule is
    reoptimised independently and keeps its name).
    """
    from gogophono.workflow import status_report as sr

    say("Running batch gas reoptimisation calculation")
    say("Finding all gas-phase reference optimisations")
    gas_opts = sr.find_gas_optimisations(parent_dir)
    if not gas_opts:
        print(
            f"No gas-phase optimisations found under {parent_dir} "
            f"(looked for '{sr.GAS_DIR_NAME}/1_*_optimisation')."
        )
        return

    success, failed, skipped = 0, 0, 0
    for opt_path in progress(gas_opts):
        say(f"Running path {opt_path}")
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {opt_path}! SKIPPING")
            continue
        try:
            # False: its latest stage has not finished (reopt_setup says so)
            if opt_process.reopt_setup(
                opt_path,
                incar_tag_change,
                incar_value_change,
                resources,
            ) is False:
                skipped += 1
                continue
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {opt_path}: {_describe_exc(exc)}")
    print(
        f"Gas reoptimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


def batch_gas_optimise_calc(parent_dir, override, conv_values, resources):
    say("Running batch gas optimisation calculation")
    gas_file_list = find_files(parent_dir, "gas")
    if not gas_file_list:
        return
    say("Setting up gas optimisation simulations")
    success, failed, skipped = 0, 0, 0
    done, queued = [], []
    for gas_file_path in progress(gas_file_list):
        gas_file_path = Path(gas_file_path)
        say(f"Running path {gas_file_path}")
        # "grandparent" folder for structure
        struct_parent = gas_file_path.parent.parent
        # locate the convergence data. The batch layout nests it in the stem
        # folder (<stem>/0_convergence_test); a single-menu convergence run
        # instead leaves it flat, beside the structure folder
        # (<stem>.parent/0_convergence_test). Prefer the nested location so
        # batch runs are unaffected, then fall back to the flat one.
        conv_candidates = [
            struct_parent / "0_convergence_test",
            struct_parent.parent / "0_convergence_test",
        ]
        conv_parent = next(
            (c for c in conv_candidates if validate_conv_dir(c)),
            conv_candidates[0],
        )

        # use per-file converged values unless overridden, without mutating
        # the shared conv_values passed in
        file_conv_values = conv_values
        if validate_conv_dir(conv_parent):
            if not override:
                file_conv_values = conv_process.get_conv_val(conv_parent)
                # note: gas k-points are forced to gamma inside opt_gas_setup,
                # so the inherited k-mesh here is not used for the gas KPOINTS
        else:
            if not override:
                skipped += 1
                print(
                    f"NO CONVERGENCE DATA AVAILABLE FOR {gas_file_path}! SKIPPING FILE"
                )
                continue

        # the folder opt_gas_setup writes; leave finished / queued ones alone
        gas_opt = (
            Path(conv_parent).parent / GAS_DIR_NAME
            / f"1_{gas_file_path.stem}_optimisation"
        )
        if _skip_existing_optimisation(gas_opt, gas_file_path.stem, done, queued):
            skipped += 1
            continue

        try:
            opt_process.opt_gas_setup(
                gas_file_path,
                conv_parent,
                file_conv_values,
                resources,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {gas_file_path}: {_describe_exc(exc)}")
    print(
        f"Gas optimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing_optimisations(done, queued)


# ---------------------------------------------------------------------------
# Batch recovery and diagnostics of optimisations
# ---------------------------------------------------------------------------

# "<label>_<stem>_optimisation": stem "structure" for a crystal, the molecule
# name for a gas-phase conformer (Gas_mols/1_<mol>_optimisation)
_OPT_FOLDER = re.compile(r"^(\d+[A-Za-z]?)_(.+)_optimisation$")


def latest_optimisations(parent_dir):
    """The newest optimisation folder of every structure and gas molecule.

    Optimisation folders are grouped by the folder holding them and their stem,
    and the highest label of each group is kept - the stage a reoptimisation or
    a restart would build on next. Folders inside other stage folders (phonopy,
    QHA, ...) are not structures' optimisations and are left out.
    """
    root = _search_root(parent_dir)
    groups = {}
    for opt_dir in root.rglob("*_optimisation"):
        match = _OPT_FOLDER.match(opt_dir.name)
        if not match or not opt_dir.is_dir():
            continue
        above = opt_dir.relative_to(root).parts[:-1]
        if any(_is_stage_dir(p) and p != GAS_DIR_NAME for p in above):
            continue
        groups.setdefault((opt_dir.parent, match.group(2)), []).append(
            (match.group(1), opt_dir)
        )
    from gogophono.io_menu.file_validation import max_label

    latest = []
    for members in groups.values():
        top = max_label([label for label, _ in members])
        latest.extend(d for label, d in members if label == top)
    return sorted(latest)


def opt_display_name(opt_dir):
    """A short name for an optimisation folder: the structure, or "<parent> gas: <mol>"."""
    opt_dir = Path(opt_dir)
    if opt_dir.parent.name == GAS_DIR_NAME:
        match = _OPT_FOLDER.match(opt_dir.name)
        mol = match.group(2) if match else opt_dir.name
        return f"{opt_dir.parent.parent.name} gas: {mol}"
    return opt_dir.parent.name


def _ago(seconds):
    """'40 min', '5 h', '3 d' - how long ago, roughly."""
    minutes = seconds / 60
    if minutes < 90:
        return f"{max(minutes, 0):.0f} min"
    if minutes < 48 * 60:
        return f"{minutes / 60:.0f} h"
    return f"{minutes / 1440:.0f} d"


def _last_output_age(opt_dir):
    """Seconds since anything in the optimisation's newest cycle last changed."""
    import time

    cycles = sorted(Path(opt_dir).glob("Opt-*"))
    folder = cycles[-1] if cycles else Path(opt_dir)
    stamps = [p.stat().st_mtime for p in folder.iterdir() if p.is_file()]
    if not stamps:
        return None
    return time.time() - max(stamps)


def unfinished_optimisations(parent_dir):
    """The optimisations a restart could continue, newest stage per structure.

    Each is the newest optimisation of a structure or gas molecule (see
    :func:`latest_optimisations`) that has no POSCAR.Opt but has written a
    geometry (a CONTCAR) to continue from. Whether its job has stopped or is
    still queued or running cannot be told from the files, so each row also
    carries the status the progress report gives it and how long ago its output
    last changed - a long-silent one has almost certainly stopped.

    Returns a list of dicts: ``name``, ``opt_dir``, ``status``, ``idle`` (text,
    e.g. "3 d", or "" when unknown).
    """
    from gogophono.workflow import status_report as sr

    rows = []
    for opt_dir in latest_optimisations(parent_dir):
        if validate_opt_dir(opt_dir) or opt_process.latest_contcar(opt_dir) is None:
            continue
        age = _last_output_age(opt_dir)
        status = sr.opt_dir_status(opt_dir)
        # the report says "running" for any unfinished cycle; here that is the
        # open question, so do not prejudge it
        if status.startswith("running"):
            status = "unfinished" + status[len("running"):]
        rows.append({
            "name": opt_display_name(opt_dir),
            "opt_dir": opt_dir,
            "status": status,
            "idle": "" if age is None else _ago(age),
        })
    return rows


def print_unfinished_optimisations(rows):
    """Print the rows of :func:`unfinished_optimisations` as a numbered table."""
    width = max(len("structure"), *(len(r["name"]) for r in rows))
    folder_w = max(len("folder"), *(len(r["opt_dir"].name) for r in rows))
    print(
        f"  {'#':>3}  {'structure':<{width}}  {'folder':<{folder_w}}  "
        f"{'last output':>11}  status"
    )
    for i, r in enumerate(rows, 1):
        idle = f"{r['idle']} ago" if r["idle"] else "?"
        print(
            f"  {i:>3}  {r['name']:<{width}}  {r['opt_dir'].name:<{folder_w}}  "
            f"{idle:>11}  {r['status']}"
        )


def batch_restart_optimisations(opt_dirs, resources):
    """Continue each optimisation in ``opt_dirs`` from its latest CONTCAR.

    One :func:`opt_process.restart_optimisation` per folder: a new, higher
    labelled folder seeded with the latest geometry, submitted with
    ``resources``. Returns the new folders.
    """
    made = []
    failed = 0
    for opt_dir in progress(opt_dirs):
        say(f"Restarting {opt_dir}")
        try:
            new_dir = opt_process.restart_optimisation(opt_dir, resources)
        except Exception as exc:
            print(f"ERROR processing {opt_dir}: {_describe_exc(exc)}")
            new_dir = None
        if new_dir is None:
            failed += 1
        else:
            made.append(new_dir)
    print(
        f"\nRestart complete: {len(made)} restarted, {failed} could not be "
        "restarted (reasons above)."
    )
    return made


RELAXATION_CSV_NAME = "batch_relaxation_check.csv"


def _fmt(value, spec):
    return "" if value is None else format(value, spec)


def batch_relaxation_check(parent_dir):
    """The relaxation sanity check of every optimised structure, as one table.

    For each structure's optimisation (the one later stages use - see
    :func:`find_opt_final`), the numbers of
    :func:`opt_process.relaxation_metrics`: residual force against the EDIFFG
    criterion, net drift, and the volume change POSCAR -> POSCAR.Opt. Problems
    are flagged in the last column. Runs locally; written to
    ``batch_relaxation_check.csv``. Returns the rows, or None when no optimised
    structures were found.
    """
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        print(f"No completed optimisations found under {parent_dir}.")
        return None

    rows, any_symmetrised = [], False
    for struct_dir in progress(struct_dirs):
        opt_dir = find_opt_final(struct_dir)
        row = {
            "structure": struct_dir.name, "folder": opt_dir.name,
            "max_force": "", "ediffg": "", "forces": "", "drift": "",
            "drift_type": "", "volume_change_pct": "", "flags": "",
        }
        try:
            m = opt_process.relaxation_metrics(opt_dir)
        except Exception as exc:
            print(f"ERROR processing {opt_dir}: {_describe_exc(exc)}")
            row["flags"] = "could not read"
            rows.append(row)
            continue
        if m is None:
            row["flags"] = "no OUTCAR"
            rows.append(row)
            continue
        flags = []
        if m["n_steps"] == -1:
            flags.append("final cycle unfinished")
        if m["force_converged"] is False:
            flags.append("forces NOT CONVERGED")
        cell = m["cell"]
        if cell is not None and abs(cell["dv"]) > opt_process.LARGE_VOLUME_CHANGE:
            flags.append("large volume change")
        any_symmetrised |= m["drift"] is not None and m["symmetrised"]
        row.update({
            "max_force": _fmt(m["max_force"], ".4f"),
            "ediffg": _fmt(m["ediffg"], ".4f"),
            "forces": (
                "" if m["force_converged"] is None
                else "OK" if m["force_converged"] else "NOT CONV."
            ),
            "drift": _fmt(m["drift"], ".4f"),
            "drift_type": "" if m["drift"] is None else (
                "sym" if m["symmetrised"] else "raw"
            ),
            "volume_change_pct": "" if cell is None else f"{cell['dv']:+.1f}",
            "flags": ", ".join(flags),
        })
        rows.append(row)

    csv_path = Path(parent_dir) / RELAXATION_CSV_NAME
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    columns = [
        ("structure", "structure", "<"), ("folder", "folder", "<"),
        ("max_force", "max force", ">"), ("ediffg", "|EDIFFG|", ">"),
        ("forces", "forces", "<"), ("drift", "drift", ">"),
        ("drift_type", "", "<"), ("volume_change_pct", "dV %", ">"),
        ("flags", "flags", "<"),
    ]
    _print_table(rows, columns)
    print("\n(forces in eV/A at the final ionic step; dV: POSCAR -> POSCAR.Opt)")
    flagged = [r for r in rows if r["flags"]]
    print(
        f"\n{len(rows) - len(flagged)} of {len(rows)} look healthy"
        + (f"; {len(flagged)} flagged." if flagged else ".")
    )
    if any(r["forces"] == "NOT CONV." for r in rows):
        print()
        print(wrap(
            "forces NOT CONVERGED: the residual force is above the INCAR's "
            "EDIFFG criterion, so the geometry is not actually relaxed - "
            "reoptimise it (option 2) before the phonon stages.",
        ))
    if any("large volume change" in r["flags"] for r in rows):
        print()
        print(wrap(
            f"large volume change (>{opt_process.LARGE_VOLUME_CHANGE:g}%): for a "
            "molecular crystal check the dispersion correction (IVDW) and that the "
            "cell has not collapsed or expanded unphysically.",
        ))
    if any_symmetrised:
        print()
        print(wrap(
            "sym: VASP symmetrised these forces (ISYM unset or > 0), which can "
            "make the drift look artificially small. Option 7 (unsymmetrised "
            "drift check) gives the raw drift.",
        ))
    print(f"\nFull detail for one structure: Optimisation -> Diagnostics. "
          f"Written to {csv_path}.")
    return rows


def _print_table(rows, columns):
    """Print ``rows`` (dicts) as an aligned table; ``columns`` are
    ``(key, heading, "<" or ">")``."""
    widths = [
        max(len(heading), *(len(str(r[key])) for r in rows))
        for key, heading, _ in columns
    ]

    def line(values):
        return "  " + "  ".join(
            f"{str(v):{align}{w}}"
            for v, (_, _, align), w in zip(values, columns, widths)
        ).rstrip()

    print("\n" + line([heading for _, heading, _ in columns]))
    for r in rows:
        print(line([r[key] for key, _, _ in columns]))


def unsym_overview(parent_dir):
    """Where the ISYM=0 drift check stands for every optimised structure.

    Returns ``{state: [optimisation folder, ...]}`` with the states of
    :func:`opt_process.unsym_check_state` ("done", "running", "ready",
    "unavailable"), for the optimisation each structure carries forward; None
    when no optimised structures were found. Reads files only.
    """
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        print(f"No completed optimisations found under {parent_dir}.")
        return None
    overview = {"done": [], "running": [], "ready": [], "unavailable": []}
    for struct_dir in struct_dirs:
        opt_dir = find_opt_final(struct_dir)
        overview[opt_process.unsym_check_state(opt_dir)].append(opt_dir)
    return overview


UNSYM_CSV_NAME = "batch_unsym_drift.csv"


def batch_unsym_check(parent_dir, overview, resources=None):
    """Submit the missing ISYM=0 drift checks and tabulate the finished ones.

    ``overview`` comes from :func:`unsym_overview`. With ``resources``, the
    "ready" structures' checks are set up and submitted
    (:func:`opt_process.submit_unsym_check`); without, they are left alone. The
    finished checks are printed as a table of raw against symmetrised drift and
    written to ``batch_unsym_drift.csv``. Returns the table rows.
    """
    if resources is not None and overview["ready"]:
        submitted = 0
        for opt_dir in progress(overview["ready"]):
            say(f"Setting up the unsymmetrised check of {opt_dir}")
            try:
                submitted += opt_process.submit_unsym_check(opt_dir, resources)
            except Exception as exc:
                print(f"ERROR processing {opt_dir}: {_describe_exc(exc)}")
        print(
            f"\nSubmitted {submitted} of {len(overview['ready'])} unsymmetrised "
            "checks. Run this option again once they finish to read them."
        )

    rows = []
    for opt_dir in overview["done"]:
        res = opt_process.unsym_results(opt_dir) or {}
        raw, sym = res.get("drift"), res.get("sym_drift")
        rows.append({
            "structure": opt_dir.parent.name,
            "max_force_raw": _fmt(res.get("max_force"), ".4f"),
            "drift_raw": _fmt(raw, ".4f"),
            "drift_sym": _fmt(sym, ".4f"),
            "raw_over_sym": (
                f"{raw / sym:.1f}" if raw is not None and sym else ""
            ),
        })
    if rows:
        _print_table(rows, [
            ("structure", "structure", "<"),
            ("max_force_raw", "max force (raw)", ">"),
            ("drift_raw", "drift (raw)", ">"),
            ("drift_sym", "drift (sym)", ">"),
            ("raw_over_sym", "raw/sym", ">"),
        ])
        print("\n(eV/A; raw: the ISYM=0 static check, sym: the optimisation itself)")
        print()
        print(wrap(
            "A raw drift much larger than the symmetrised one indicates FFT-grid "
            "/ precision noise - raise PREC/ENCUT or set ADDGRID = .TRUE.",
        ))
        csv_path = Path(parent_dir) / UNSYM_CSV_NAME
        with open(csv_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWritten to {csv_path}.")
    elif not overview["running"]:
        print("\nNo finished unsymmetrised checks to read yet.")
    if overview["running"]:
        print(
            f"\nStill queued or running: "
            f"{', '.join(d.parent.name for d in overview['running'])}."
        )
    if overview["unavailable"]:
        print(
            "\nCannot be checked (inputs missing - see Optimisation -> "
            f"Diagnostics): {', '.join(d.parent.name for d in overview['unavailable'])}."
        )
    return rows


def batch_plot_trajectories(parent_dir):
    """Plot the ionic energy trajectory of every structure's newest optimisation.

    Covers crystals and gas molecules, finished or not (an unfinished one is
    where a trajectory helps most: stalled, or oscillating). Each plot and its
    CSV go into the optimisation folder (:func:`opt_process.plot_ionic_trajectory`).
    Returns ``[(optimisation folder, pdf path or None)]``.
    """
    import contextlib
    import io

    opt_dirs = latest_optimisations(parent_dir)
    if not opt_dirs:
        print(f"No optimisation folders found under {parent_dir}.")
        return []
    results = []
    for opt_dir in progress(opt_dirs):
        say(f"Plotting {opt_dir}")
        # the per-folder report is replaced by the summary below
        quiet = io.StringIO()
        try:
            with contextlib.redirect_stdout(quiet):
                pdf = opt_process.plot_ionic_trajectory(opt_dir)
        except Exception as exc:
            print(f"ERROR processing {opt_dir}: {_describe_exc(exc)}")
            pdf = None
        results.append((opt_dir, pdf))

    plotted = [(d, pdf) for d, pdf in results if pdf is not None]
    print(f"\nPlotted {len(plotted)} of {len(results)} optimisations:")
    for opt_dir, pdf in results:
        where = pdf if pdf is not None else "no ionic steps to plot yet"
        print(f"  {opt_display_name(opt_dir)}: {where}")
    return results


def _optimised_structure_dirs(parent_dir, include_superseded=False):
    """Structure folders under ``parent_dir`` that hold a completed optimisation.

    ``POSCAR.Opt`` lives at ``<struct>/<label>_structure_optimisation/POSCAR.Opt``,
    so its grandparent is the structure folder. Deduplicated (a structure may
    carry reoptimisation folders 1A, 1B, ... all pointing at the same structure)
    and sorted for a stable batch order. Gas-phase reference molecules
    (``Gas_mols``) are excluded - phonons of an isolated molecule are not the
    high-throughput target and they are reported separately elsewhere.

    Superseded structures (replaced by their soft-mode distortion - see
    :mod:`gogophono.tools.supersede`) are left out too, with a note naming them,
    unless ``include_superseded``. Every batch stage after optimisation finds its
    structures here, so this is the one place that excludes them.
    """
    opt_file_list = find_files(parent_dir, "opt")
    struct_dirs = sorted(
        d
        for d in {Path(f).parent.parent for f in opt_file_list}
        if d.name != GAS_DIR_NAME
    )
    if include_superseded:
        return struct_dirs
    kept, skipped = [], []
    for d in struct_dirs:
        record = supersede.superseded_by(d)
        if record is None:
            kept.append(d)
        else:
            skipped.append((d, record.get("superseded_by", "?")))
    if skipped:
        print(
            f"Skipping {len(skipped)} superseded structure(s), replaced by their "
            "soft-mode distortion: "
            + ", ".join(f"{d.name} -> {new}" for d, new in skipped)
            + ". (Batch phonons -> Superseded structures to restore.)"
        )
    if skipped and not kept:
        _print_all_superseded_note(parent_dir, skipped)
    warn_duplicate_names(kept, _search_root(parent_dir))
    return kept


def _print_all_superseded_note(parent_dir, skipped):
    """Explain an empty batch where every structure has been superseded.

    Without this the step's own "no completed optimisations" line reads as if
    nothing had ever been optimised. Says where each replacement stands - not
    optimised yet, or outside the folder the step was pointed at (the usual case
    when a single structure's own folder was given, as its replacement is written
    beside it) - and what to do about it.
    """
    root = _search_root(parent_dir).resolve()
    not_optimised, outside = [], []
    lines = []
    for struct_dir, new_name in skipped:
        new_dir = struct_dir.parent / new_name
        if not new_dir.is_dir():
            state = "folder not found"
        else:
            is_outside = root != new_dir.resolve() and root not in new_dir.resolve().parents
            optimised = any(new_dir.rglob("POSCAR.Opt"))
            states = []
            if is_outside:
                outside.append(new_dir)
                states.append(f"outside {root}")
            if not optimised:
                not_optimised.append(new_dir)
                states.append("not optimised yet")
            state = ", ".join(states) if states else "optimised"
        lines.append(f"  {struct_dir.name} -> {new_name} ({state})")

    print(
        "NOTE: every optimised structure here has been superseded by its "
        "soft-mode distortion, so this step has nothing of its own to run on."
    )
    for line in lines:
        print(line)
    if outside:
        parents = sorted({str(d.parent) for d in outside})
        print(
            "  The replacements sit beside the originals, outside the folder given. "
            f"Point the batch steps at {' or '.join(parents)} to include them."
        )
    if not_optimised:
        print(
            "  Replacements that are not optimised yet need Workflow -> 2. Batch "
            "optimisation before the phonon stages (and 1. Batch convergence "
            "first, unless they inherited their original's convergence)."
        )
    print(
        "  To work on the originals instead, restore them with Batch phonons -> "
        "5. Superseded structures (or delete their SUPERSEDED.json)."
    )


def _load_triplet_overrides(csv_path):
    """Parse a ``name,i,j,k`` override CSV into ``{name: [i, j, k]}``.

    Shared by the supercell and q-mesh override files, which use the same
    layout: one row per structure with an optional header. Blank lines, a
    ``structure``/``name`` header row and any row without three integers are
    skipped so a hand-written file with a stray line still loads.
    """
    overrides = {}
    with open(csv_path, newline="") as handle:
        for row in csv.reader(handle):
            if not row or len(row) < 4:
                continue
            name = row[0].strip()
            # skip a blank key or a header row
            if not name or name.lower() in ("structure", "name"):
                continue
            try:
                i, j, k = int(row[1]), int(row[2]), int(row[3])
            except ValueError:
                continue
            overrides[name] = [i, j, k]
    return overrides


def load_supercell_overrides(csv_path):
    """Load per-structure supercell overrides from a CSV.

    The file maps a structure folder name to an explicit supercell, one row per
    structure, with an optional header::

        structure,na,nb,nc
        MOF-5,1,1,1
        quartz,3,3,2

    Returns ``{name: [na, nb, nc]}``. The name is matched against each
    structure folder's name in :func:`batch_phonopy_setup`; structures not
    listed are auto-sized from the target length instead.
    """
    return _load_triplet_overrides(csv_path)


def load_mesh_overrides(csv_path):
    """Load per-structure q-mesh overrides from a CSV.

    Same layout as the supercell override file, but the three integers are the
    explicit sampling mesh for that structure::

        structure,qa,qb,qc
        tricky_phase,30,30,15

    Returns ``{name: [qa, qb, qc]}``. The name is matched against each
    structure folder's name in :func:`batch_phonopy_analysis`; structures not
    listed use the shared mesh / density length instead.
    """
    return _load_triplet_overrides(csv_path)


def batch_phonopy_setup(
    parent_dir, target_length, resources, dry_run=False, override_map=None
):
    """Batch phonopy stage 1: displaced supercells + force-calc submission.

    For every optimised structure under ``parent_dir`` this builds the
    ``2_phonopy_calcs`` folder, creates the displaced supercells and submits the
    per-displacement force calculations (as a job array). The supercell is chosen
    per structure: by default each axis is sized from the structure's own
    optimised lattice so it reaches ``target_length`` (A) (see
    :func:`gogophono.phonopy_calcs.phonopy_process.supercell_for_target_length`),
    but a structure whose folder name appears in ``override_map`` uses that
    explicit ``[na, nb, nc]`` instead. The forces are turned into FORCE_SETS /
    FORCE_CONSTANTS by :func:`batch_force_constants` once the jobs finish. In
    dry-run mode the inputs are prepared but nothing is submitted.
    """
    override_map = override_map or {}
    say("Running batch phonopy setup + force submission")
    say("Finding all completed optimisation simulations")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    done, queued, outdated = [], [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        # pick the latest optimisation folder exactly as the phonopy menu does,
        # so reoptimisations (1A, 1B, ...) are carried forward correctly
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        # a re-run (e.g. after new structures were added) leaves finished and
        # queued force calculations alone
        if _skip_existing(
            _phonopy_forces_state(struct_dir), struct_dir.name, "phonopy force",
            struct_dir / PHON_DIR_NAME, done, queued,
        ):
            skipped += 1
            if _phonons_from_older_optimisation(struct_dir, opt_path):
                outdated.append((struct_dir.name, opt_path.name))
            continue

        # choose this structure's supercell: an explicit override wins, else
        # auto-size from its optimised lattice to reach the target length
        if struct_dir.name in override_map:
            disp_values = override_map[struct_dir.name]
            say(f"{struct_dir.name}: supercell {disp_values} (override)")
        else:
            disp_values = phonopy_process.supercell_for_target_length(
                opt_path / "POSCAR.Opt", target_length
            )
            if disp_values is None:
                skipped += 1
                print(
                    f"COULD NOT SIZE SUPERCELL FOR {struct_dir}! "
                    "(lattice unreadable) SKIPPING"
                )
                continue
            say(
                f"{struct_dir.name}: supercell {disp_values} "
                f"(auto, target {target_length} A)"
            )

        try:
            # create the displaced supercells (exists=True: inherit the
            # optimised POSCAR/POTCAR/INCAR/KPOINTS), then submit the force calcs.
            # phonopy_forces_submit guards on the displacement files itself, so a
            # setup that produced none is reported there rather than submitting.
            phonopy_process.phonopy_setup(disp_values, opt_path, True)
            phonopy_process.phonopy_forces_submit(opt_path, resources, dry_run)
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Phonopy setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(
        done, queued, "Phonons already computed",
        stopped="A stopped one is carried on with Batch phonons -> 6. Resubmit "
        "unfinished force calcs, which keeps the finished runs.",
    )
    if outdated:
        print(
            "\nNOTE: these structures' phonons were set up from an earlier "
            "optimisation than their latest one (a reoptimisation finished since), "
            "so they describe the old geometry:"
        )
        for name, latest in outdated:
            print(f"  {name}  (latest: {latest})")
        print(
            f"  To redo them on the new geometry, move or delete their "
            f"{PHON_DIR_NAME} folder and re-run this step. Left alone here so "
            "finished results are never overwritten without asking."
        )


def _phonons_from_older_optimisation(struct_dir, opt_path):
    """True when the phonon unit cell differs from the latest optimised cell.

    phonopy_setup copies POSCAR.Opt to 2_phonopy_calcs/POSCAR, so a difference
    means a reoptimisation (e.g. a changed IVDW) finished after the phonons
    were set up.
    """
    phon_poscar = Path(struct_dir) / PHON_DIR_NAME / "POSCAR"
    latest = Path(opt_path) / "POSCAR.Opt"
    try:
        return phon_poscar.read_bytes() != latest.read_bytes()
    except OSError:
        return False


# Analysis tasks the batch plotting stage can run per structure. Each maps a
# task name onto the phonopy post-processing function it drives; the lambdas
# normalise the differing signatures to (opt_path, mesh, projected). All of them
# read phonopy_disp.yaml + FORCE_SETS and return None on failure.
ANALYSIS_TASKS = {
    "band": lambda opt, mesh, projected: phonopy_process.phonopy_band_plot(opt),
    "dos": lambda opt, mesh, projected: phonopy_process.phonopy_dos_plot(opt, mesh),
    "pdos": lambda opt, mesh, projected: phonopy_process.phonopy_pdos_plot(
        opt, mesh
    ),
    "band_dos": lambda opt, mesh, projected: phonopy_process.phonopy_band_dos_plot(
        opt, mesh, projected
    ),
    "thermal": lambda opt, mesh, projected: (
        phonopy_process.phonopy_thermal_properties(opt, mesh)
    ),
    "irreps": lambda opt, mesh, projected: phonopy_process.phonopy_irreps(opt),
    "pop": lambda opt, mesh, projected: phonopy_process.phonopy_pop_frequency(opt),
}

# Inputs a task needs on top of FORCE_SETS, relative to the phonopy folder. The
# POP frequency is built from the Born effective charges, which only exist for
# structures that have been through the DFPT/BORN steps - a batch will usually
# mix polar and non-polar systems, so a structure without BORN is skipped for that
# task rather than counted as a failure.
TASK_REQUIRED_FILES = {"pop": "BORN"}


# the displacement force-run stages a batch resubmission covers: the stage
# folder, the file its forces are collected into, its displacement dataset and
# its job scripts' name stem
_FORCE_STAGES = {
    "phonopy": (
        PHON_DIR_NAME, "FORCE_SETS", "phonopy_disp.yaml",
        phonopy_process.PHON_FORCES_SUB_STEM,
    ),
    "phono3py": (
        PHON3PY_DIR_NAME, "FORCES_FC3", "phono3py_disp.yaml",
        phono3py_process.PHON3_FORCES_SUB_STEM,
    ),
}


def unfinished_force_runs(parent_dir, stage="phonopy", queue=None):
    """The structures under ``parent_dir`` whose displacement force runs for
    ``stage`` ("phonopy" or "phono3py") have not all finished: some failed,
    stopped part way or never started.

    ``queue`` is :func:`hpc.queued_jobs`'s answer. A structure with a job in
    it is still returned, with its job ids in ``in_queue``, so the caller can
    say why it is left alone. Structures whose forces were already collected
    are not looked at.

    Returns a list of dicts: ``name``, ``folder``, ``status``, ``idle`` (text,
    or "" when unknown), ``needs_scripts`` (no job script to resubmit),
    ``timed_out`` and ``in_queue`` (job ids, [] when none or unknown).
    """
    from gogophono.workflow import status_report as sr

    folder_name, collected, disp_yaml, stem = _FORCE_STAGES[stage]
    root = _search_root(parent_dir)
    rows = []
    for struct_dir in _optimised_structure_dirs(parent_dir):
        folder = struct_dir / folder_name
        if not (folder / disp_yaml).is_file():
            continue
        if sr._forces_collected(folder, collected, disp_yaml):
            continue
        report = phonopy_process.force_run_report(folder)
        if not report["missing"]:
            continue  # finished, waiting to be collected
        needs_scripts = not phonopy_process.force_scripts(folder, stem)
        in_queue = hpc.jobs_in(folder, queue)
        if in_queue:
            status = f"in the queue (job {', '.join(in_queue)})"
        else:
            status = phonopy_process.describe_force_runs(report)
            if needs_scripts:
                status += " (no job script)"
            elif len(report["missing"]) == report["n_disp"] and not report["started"]:
                state = submission.job_state(folder, f"{stem}*.sub")
                if state == "prepared":
                    status += " (never queued: dry run or refused submission)"
        age = _last_change_age(folder)
        rows.append({
            "name": struct_dir.name if struct_dir == root else _shown(struct_dir, root),
            "folder": folder,
            "status": status,
            "idle": "" if age is None else _ago(age),
            "needs_scripts": needs_scripts,
            "timed_out": report["timed_out"],
            "in_queue": in_queue,
        })
    return rows


def batch_resubmit_force_runs(folders, stage="phonopy", resources=None, setup_resources=None):
    """Resubmit the unfinished displacement force runs of each folder in
    ``folders`` (see :func:`unfinished_force_runs`).

    ``resources`` None keeps each folder's job scripts as they are; otherwise
    they are rewritten for it. ``setup_resources`` is used for a folder with no
    job script to resubmit; with neither given such a folder is skipped. A
    folder with a job still in the SLURM queue is skipped. Returns the number
    queued.
    """
    resubmit = {
        "phonopy": phonopy_process.phonopy_forces_resubmit,
        "phono3py": phono3py_process.phono3py_forces_resubmit,
    }[stage]
    stem = _FORCE_STAGES[stage][3]
    # asked once for the batch, just before submitting
    queue = hpc.queued_jobs() or {}
    queued, failed = 0, 0
    for folder in progress(folders):
        use = resources
        if use is None and not phonopy_process.force_scripts(folder, stem):
            use = setup_resources
        try:
            ok = resubmit(folder, use, queue=queue)
        except Exception as exc:
            print(f"ERROR processing {folder}: {_describe_exc(exc)}")
            ok = False
        if ok:
            queued += 1
        else:
            failed += 1
    print(
        f"\nResubmission complete: {queued} queued, {failed} not queued "
        "(reasons above)."
    )
    return queued


def batch_phonopy_analysis(
    parent_dir, tasks, mesh=(20, 20, 20), projected=False, mesh_overrides=None
):
    """Batch phonopy post-processing: run the chosen analyses for every structure.

    ``tasks`` is a list of :data:`ANALYSIS_TASKS` names (e.g. ``["band", "dos"]``).
    Every optimised structure under ``parent_dir`` whose phonopy folder holds a
    FORCE_SETS file gets each task run in turn (band/DOS/PDOS plots land in its
    own ``2_phonopy_calcs`` folder, as in the interactive analysis menu).
    ``mesh`` is either an explicit ``(n, n, n)`` mesh applied to every structure,
    or a single density length, which phonopy expands to a per-structure mesh
    from each structure's own reciprocal lattice - the right choice when the
    batch mixes small and large cells. A structure whose folder name appears in
    ``mesh_overrides`` uses that explicit ``[qa, qb, qc]`` instead of the shared
    value (see :func:`load_mesh_overrides`). (The supercell needs no input here
    at all: each structure's phonopy_disp.yaml records the supercell it was set
    up with, and phonopy-load reads it from there.)
    Structures without FORCE_SETS are skipped - run the force-constants stage
    first, and see :data:`TASK_REQUIRED_FILES` for the tasks that need more than
    that. A structure counts as failed if any of its tasks fails; the remaining
    tasks for that structure still run so one bad plot doesn't block the rest.
    """
    unknown = [t for t in tasks if t not in ANALYSIS_TASKS]
    if unknown:
        print(f"ERROR: unknown analysis task(s): {unknown}")
        return
    mesh_overrides = mesh_overrides or {}
    say("Running batch phonopy analysis")
    say("Finding all optimised structures with force sets")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        if not (struct_dir / PHON_DIR_NAME / "FORCE_SETS").is_file():
            skipped += 1
            print(
                f"NO FORCE_SETS FOR {struct_dir}! Run 'Batch force sets + "
                "force constants' first. SKIPPING"
            )
            continue
        # drop the tasks this structure lacks the extra inputs for (e.g. no BORN
        # for the POP frequency); if that leaves nothing to do, it is a skip
        struct_tasks = []
        for task in tasks:
            required = TASK_REQUIRED_FILES.get(task)
            if required and not (struct_dir / PHON_DIR_NAME / required).is_file():
                print(
                    f"NO {required} FOR {struct_dir}! Run the BORN/dielectric "
                    f"steps first. SKIPPING '{task}'"
                )
                continue
            struct_tasks.append(task)
        if not struct_tasks:
            skipped += 1
            continue

        opt_path = find_opt_final(struct_dir)
        # an explicit per-structure mesh wins over the shared mesh/density
        struct_mesh = mesh
        if struct_dir.name in mesh_overrides:
            struct_mesh = tuple(mesh_overrides[struct_dir.name])
            say(f"{struct_dir.name}: mesh {struct_mesh} (override)")
        try:
            results = [
                ANALYSIS_TASKS[task](opt_path, struct_mesh, projected)
                for task in struct_tasks
            ]
            if all(result is not None for result in results):
                success += 1
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Batch analysis complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


def batch_force_constants(parent_dir):
    """Batch phonopy stage 2: FORCE_SETS + FORCE_CONSTANTS for every structure.

    For every optimised structure under ``parent_dir`` that has a phonopy folder,
    collect the completed displacement forces into FORCE_SETS and write the
    real-space force constants (FORCE_CONSTANTS + force_constants.hdf5). This is
    the local post-processing step run after the force-calc job array from
    :func:`batch_phonopy_setup` has finished; structures whose force
    calculations are not yet complete are skipped (phonopy reports why) rather
    than treated as failures.
    """
    say("Running batch force sets + force constants")
    say("Finding all optimised structures with a phonopy folder")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    current = []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        if not (struct_dir / PHON_DIR_NAME).is_dir():
            skipped += 1
            print(
                f"NO PHONOPY FOLDER FOR {struct_dir}! Run 'Batch phonopy setup "
                "+ force calcs' first. SKIPPING"
            )
            continue
        # already built from these forces: rebuilding would only change
        # FORCE_SETS's timestamp (and mark its stability check out of date)
        if _force_constants_current(struct_dir):
            skipped += 1
            current.append(struct_dir.name)
            continue
        opt_path = find_opt_final(struct_dir)
        try:
            # FORCE_SETS returns None when the force runs are absent/incomplete;
            # treat that as "not ready yet" and skip rather than fail.
            if phonopy_process.phonopy_force_sets(opt_path) is None:
                skipped += 1
                continue
            if phonopy_process.phonopy_force_constants(opt_path) is None:
                failed += 1
                continue
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Force constants complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(current, [], "Already up to date")
    # with BORN already there, new force sets complete the POP frequency's inputs
    batch_pop_frequencies(parent_dir, auto=True)


STABILITY_CSV_NAME = "batch_phonon_stability.csv"

# report order: the structures that need attention first
_STABILITY_ORDER = {"unstable": 0, "failed": 1, "stable": 2, "not ready": 3}


def batch_stability_check(parent_dir, mesh=None):
    """Find the dynamically unstable structures across a batch.

    For every optimised structure under ``parent_dir`` with harmonic forces
    (FORCE_SETS), samples the phonons on ``mesh`` and counts the imaginary
    modes (:func:`phonopy_process.harmonic_stability`) - run locally, nothing
    is submitted. ``mesh`` None picks each structure's own mesh from its cell and
    supercell. Prints a table with the unstable structures first, softest first,
    each with an assessment of what its imaginary modes most likely mean
    (:func:`phonopy_process.assess_stability`), and writes it to
    ``batch_phonon_stability.csv`` in ``parent_dir``. Returns the rows (one dict
    per structure), or None when no optimised structures were found.
    """
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        print(f"No completed optimisations found under {parent_dir}.")
        return None

    rows = []
    for struct_dir in progress(struct_dirs):
        phon = struct_dir / PHON_DIR_NAME
        row = {
            "structure": struct_dir.name,
            "status": "not ready",
            "min_freq_THz": "",
            "imaginary_bands": "",
            "zone_imaginary": "",
            "min_qpoint": "",
            "BORN": "yes" if phonopy_process.born_ok(phon / "BORN") else "no",
            "assessment": "",
            "mesh": "",
        }
        if (phon / "FORCE_SETS").is_file():
            say(f"Checking {struct_dir}")
            try:
                result = phonopy_process.harmonic_stability(
                    find_opt_final(struct_dir), mesh
                )
            except Exception as exc:
                print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
                result = None
            if result is None:
                row["status"] = "failed"
            else:
                row.update(
                    {
                        "status": "unstable" if result["n_imaginary"] else "stable",
                        # + 0.0 turns a numerical -0.0 into 0.0
                        "min_freq_THz": round(result["min_freq"], 4) + 0.0,
                        **_imaginary_columns(result),
                        "min_qpoint": " ".join(f"{x:g}" for x in result["min_qpoint"]),
                        "assessment": phonopy_process.assess_stability(result)[0],
                        "mesh": _stability_mesh_label(result),
                    }
                )
        rows.append(row)

    rows.sort(
        key=lambda r: (
            _STABILITY_ORDER[r["status"]],
            r["min_freq_THz"] if r["min_freq_THz"] != "" else 0.0,
            r["structure"],
        )
    )

    csv_path = Path(parent_dir) / STABILITY_CSV_NAME
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _print_stability_table(rows, mesh)
    print(f"\nWritten to {csv_path}.")
    return rows


def _imaginary_columns(result):
    """Batch-table columns for how widespread the imaginary modes are: the most
    bands imaginary at one q-point ("2/15") and the share of the zone ("12%")."""
    bands = result.get("imaginary_bands")
    fraction = result.get("imaginary_zone_fraction")
    if bands is None or fraction is None:
        # a result without the counts (should not happen for a fresh check)
        return {"imaginary_bands": "?" if result["n_imaginary"] else 0,
                "zone_imaginary": ""}
    n_bands = result.get("n_bands")
    return {
        "imaginary_bands": f"{bands}/{n_bands}" if n_bands else bands,
        "zone_imaginary": phonopy_process.zone_percent(fraction),
    }


def _stability_mesh_label(result):
    """The mesh a result came from; "coarse->fine" when it was re-sampled."""
    fine = "x".join(str(n) for n in result["mesh"])
    refined = result.get("refined_from")
    if not refined:
        return fine
    return "x".join(str(n) for n in refined["mesh"]) + "->" + fine


def _print_stability_table(rows, mesh):
    """Print the batch stability rows as an aligned table, plus a key."""
    width = max(len("structure"), *(len(r["structure"]) for r in rows))
    q_width = max(len("q of min"), *(len(r["min_qpoint"]) for r in rows))
    m_width = max(len("mesh"), *(len(r["mesh"]) for r in rows))
    if mesh is None:
        print(
            "\nPhonon stability (automatic Gamma-centred mesh per structure, a "
            "multiple of its supercell so the exactly computed q-points are "
            "included):"
        )
    else:
        print(f"\nPhonon stability on a Gamma-centred {'x'.join(map(str, mesh))} mesh:")
    print(f"  {'structure':<{width}}  {'status':<9}  {'min (THz)':>9}  "
          f"{'bands':>6}  {'zone':>4}  {'q of min':<{q_width}}  "
          f"{'mesh':<{m_width}}  assessment")
    for r in rows:
        print(
            f"  {r['structure']:<{width}}  {r['status']:<9}  "
            f"{str(r['min_freq_THz']):>9}  {str(r['imaginary_bands']):>6}  "
            f"{str(r['zone_imaginary']):>4}  "
            f"{r['min_qpoint']:<{q_width}}  {r['mesh']:<{m_width}}  {r['assessment']}"
        )
    if any("->" in r["mesh"] for r in rows):
        print(
            "  (a->b: borderline on mesh a, so re-sampled at double density on b; "
            "the row reports b.)"
        )

    counts = {s: sum(r["status"] == s for r in rows) for s in _STABILITY_ORDER}
    print(
        f"\n{counts['unstable']} unstable, {counts['stable']} stable, "
        f"{counts['not ready']} not ready (no FORCE_SETS), "
        f"{counts['failed']} failed."
    )
    if counts["unstable"]:
        print(
            f"\nImaginary = below -{phonopy_process.IMAGINARY_TOL_THZ} THz. bands: "
            "the most bands imaginary at any one q-point, of the total; zone: the "
            "share of the Brillouin zone with an imaginary band. q is in reduced "
            "coordinates of the primitive reciprocal lattice. What each assessment "
            "means:"
        )
        seen = []
        for r in rows:
            if r["status"] == "unstable" and r["assessment"] not in seen:
                seen.append(r["assessment"])
        for label in seen:
            note = phonopy_process.STABILITY_NOTES.get(label, "")
            print()
            print(wrap(f"{label}: {note}", "  - ", "    "))
        print(
            "\nRun Phonopy -> Checks -> stability check on a structure for its full "
            "explanation."
        )
        print(f"\n{phonopy_process.CONFIRM_ADVICE}")
        followable = [
            r["structure"] for r in rows
            if r["assessment"] in phonopy_process.FOLLOWABLE_ASSESSMENTS
        ]
        if followable:
            print(
                f"\n{', '.join(followable)}: real soft mode(s). Batch phonons -> "
                "4. Follow soft modes writes the distorted structure for each, "
                "ready for the next batch convergence pass."
            )


def batch_follow_soft_modes(
    parent_dir,
    amplitude=phonopy_process.SOFT_MODE_AMPLITUDE,
    exclude_original=True,
    inherit_convergence=True,
):
    """Write a distorted structure for every unstable structure in a batch.

    For each optimised structure under ``parent_dir`` with harmonic forces, runs
    the stability check and, where the softest mode is worth following (a real
    soft mode - see :data:`phonopy_process.FOLLOWABLE_ASSESSMENTS`), writes the
    structure displaced along it as a new structure folder beside the original
    (:func:`phonopy_process.follow_soft_mode`). Those folders hold a single
    POSCAR, so the next batch convergence pass picks them up as new structures.
    Structures whose imaginary modes look numerical are listed with what to fix
    instead. Runs locally; nothing is submitted.

    With ``exclude_original`` each followed structure is marked as superseded by
    its distortion, so the later batch stages (BORN, phono3py, QHA, analysis,
    ...) skip it - an already superseded one is not followed again.

    With ``inherit_convergence`` each distorted structure reuses its original's
    converged ENCUT and k-point spacing (see :mod:`gogophono.convergence.inherit`),
    so it goes straight to batch optimisation.

    Returns the rows (structure, assessment, outcome), or None when no optimised
    structures were found.
    """
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        print(f"No completed optimisations found under {parent_dir}.")
        return None

    rows, n_stable, n_pending = [], 0, 0
    for struct_dir in progress(struct_dirs):
        if not (struct_dir / PHON_DIR_NAME / "FORCE_SETS").is_file():
            n_pending += 1
            continue
        opt_path = find_opt_final(struct_dir)
        try:
            result = phonopy_process.harmonic_stability(opt_path)
        except Exception as exc:
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
            result = None
        if result is None:
            rows.append({"structure": struct_dir.name, "assessment": "failed",
                         "outcome": "stability check failed"})
            continue
        label, _ = phonopy_process.assess_stability(result)
        if label == "stable":
            n_stable += 1
            continue
        if label not in phonopy_process.FOLLOWABLE_ASSESSMENTS:
            rows.append({
                "structure": struct_dir.name,
                "assessment": label,
                "outcome": "not followed: "
                + phonopy_process.NOT_FOLLOWABLE_ADVICE[label],
            })
            continue
        say(f"Following the soft mode of {struct_dir.name}")
        try:
            new_poscar = phonopy_process.follow_soft_mode(
                opt_path, stability=result, amplitude=amplitude,
                supersede=exclude_original,
                inherit_convergence=inherit_convergence,
            )
        except Exception as exc:
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
            new_poscar = None
        rows.append({
            "structure": struct_dir.name,
            "assessment": label,
            "outcome": (
                f"-> {new_poscar.parent}" if new_poscar else "failed to build"
            ),
        })

    print(
        f"\n{len(rows)} unstable or failed, {n_stable} stable, {n_pending} not ready "
        "(no FORCE_SETS)."
    )
    for r in rows:
        print(f"  {r['structure']}: [{r['assessment']}] {r['outcome']}")

    made = [r for r in rows if r["outcome"].startswith("->")]
    if made:
        root = _search_root(parent_dir).resolve()
        outside = [
            r for r in made
            if root not in Path(r["outcome"][3:]).resolve().parents
        ]
        inherited = [
            r for r in made
            if (Path(r["outcome"][3:]) / CONV_DIR_NAME / "convergence_inherited.json").is_file()
        ]
        if inherited and len(inherited) == len(made):
            series = (
                "They inherited their original's ENCUT and k-point spacing, so "
                "skip the convergence test: Workflow -> 2. Batch optimisation "
                "(ISIF=3 lets the cell relax with the distortion), then 3. Batch "
                "phonons"
            )
        else:
            series = (
                "Run them through the usual series - Workflow -> 1. Batch "
                "convergence, 2. Batch optimisation (ISIF=3 lets the cell relax "
                "with the distortion), 3. Batch phonons"
            )
            if inherited:
                series += (
                    f" ({len(inherited)} of them inherited their original's "
                    "convergence and can go straight to optimisation)"
                )
        print(
            "\nNext: the distorted structures are new structure folders (one "
            f"POSCAR each, plus soft_mode_origin.json). {series} - then this "
            "stability check again. If a new soft mode appears, follow it the same "
            "way; when the spectrum is stable, compare its energy per atom with "
            "the parent's (Analysis -> polymorph comparison) to confirm it went "
            "downhill."
        )
        if exclude_original:
            print(
                "\nThe originals are marked as superseded, so the later batch stages "
                "(BORN, phono3py, QHA, analysis) skip them and run on the distorted "
                "structures instead. Batch phonons -> Superseded structures lists "
                "them and can bring them back."
            )
        if outside:
            print(
                f"\nNOTE: {len(outside)} of them sit outside {root} (it was a single "
                "structure's folder), so point the batch steps at its parent folder."
            )
    return rows


def soft_mode_replacements(parent_dir):
    """Structures that have a soft-mode distortion but are not superseded by it.

    Typically originals restored earlier. Returns ``[(original, replacement)]``
    sorted by name, the replacement being the most recently written distortion
    of that original. Distortions are found under ``parent_dir`` and beside it
    (a single structure's folder has its distortions next to it).
    """
    root = _search_root(parent_dir)
    inside = set(root.rglob(phonopy_process.SOFT_MODE_RECORD))
    beside = set(root.parent.glob(f"*/{phonopy_process.SOFT_MODE_RECORD}")) - inside
    latest = {}
    for record_path in inside | beside:
        child = record_path.parent
        try:
            parent = json.loads(record_path.read_text(encoding="utf-8"))[
                "parent_structure"
            ]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        original = Path(parent)
        if not original.is_dir():
            # recorded relative to another working directory: it sits beside
            original = child.parent / original.name
        if not original.is_dir() or supersede.superseded_by(original) is not None:
            continue
        key = original.resolve()
        if record_path in beside and key != root.resolve():
            continue  # a neighbouring folder's distortion, not this one's
        stamp = record_path.stat().st_mtime
        if key not in latest or stamp > latest[key][2]:
            latest[key] = (original, child, stamp)
    return sorted(
        ((orig, child) for orig, child, _ in latest.values()),
        key=lambda pair: pair[0].name,
    )


def batch_superseded(parent_dir, restore=None, exclude=None):
    """List the superseded structures under ``parent_dir``; restore or re-exclude.

    ``restore`` is None (just list), ``"all"``, or a collection of structure
    folder names to bring back into the batch stages. ``exclude`` does the
    reverse for structures that have a soft-mode distortion but are currently
    included (see :func:`soft_mode_replacements`, e.g. restored earlier): it marks
    them as superseded by that distortion again. Each superseded line shows the
    chain of replacements, e.g.
    ``STO -> STO_soft_Gamma -> STO_soft_Gamma_soft_q0.5_0.5_0``, so a structure
    followed more than once is easy to trace. Returns the superseded folders
    still marked after any change.
    """
    if restore is not None:
        names = None if restore == "all" else set(restore)
        for struct_dir in supersede.find_superseded(parent_dir):
            if names is None or struct_dir.name in names:
                supersede.restore(struct_dir)
                print(f"Restored {struct_dir.name}: the batch stages include it again.")
    if exclude is not None:
        names = None if exclude == "all" else set(exclude)
        for original, replacement in soft_mode_replacements(parent_dir):
            if names is None or original.name in names:
                supersede.mark_superseded(
                    original, replacement, "excluded in favour of its soft-mode distortion"
                )
                print(
                    f"Excluded {original.name}: the batch stages skip it in favour "
                    f"of {replacement.name}."
                )

    marked = supersede.find_superseded(parent_dir)
    included = soft_mode_replacements(parent_dir)
    if not marked and not included:
        print(f"No superseded structures under {parent_dir}.")
        return []
    if included:
        print(
            "\nIncluded in the batch stages, though a soft-mode distortion of them "
            "exists (can be excluded again):"
        )
        for original, replacement in included:
            print(f"  {original.name}   (distortion: {replacement.name})")
    if not marked:
        return []

    print(f"\nSuperseded structures under {parent_dir} (skipped by batch stages):")
    for struct_dir in marked:
        chain, current, seen = [struct_dir.name], struct_dir, {struct_dir}
        while True:
            record = supersede.superseded_by(current)
            if record is None:
                break
            nxt = current.parent / record.get("superseded_by", "?")
            chain.append(nxt.name)
            if nxt in seen or not nxt.is_dir():
                break
            seen.add(nxt)
            current = nxt
        reason = supersede.superseded_by(struct_dir).get("reason", "")
        print(f"  {' -> '.join(chain)}" + (f"   ({reason})" if reason else ""))
    return marked


def batch_born_submit(parent_dir, resources, dry_run=False, method="auto"):
    """Batch BORN/dielectric submission for every optimised structure.

    Submits the static dielectric/Born-effective-charge calculation (the input
    the BORN file and POP frequency are built from) for each optimised structure
    under ``parent_dir`` that has a phonopy folder. Only meaningful for
    polar/insulating systems; a structure's band gap is reported first so metals
    are easy to spot and skip afterwards. Once these jobs finish, the BORN files
    are built by :func:`batch_born_generate`, and POP frequencies computed by the
    batch analysis stage. In dry-run mode the inputs are prepared but nothing is
    submitted.
    """
    say("Running batch BORN/dielectric submission")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    done, queued = [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        if not (struct_dir / PHON_DIR_NAME).is_dir():
            skipped += 1
            print(
                f"NO PHONOPY FOLDER FOR {struct_dir}! Run 'Batch phonopy setup "
                "+ force calcs' first. SKIPPING"
            )
            continue
        if _skip_existing(
            _born_state(struct_dir), struct_dir.name, "dielectric",
            struct_dir / PHON_DIR_NAME / "born_calc", done, queued,
        ):
            skipped += 1
            continue
        try:
            # report the gap so metals (no Born charges) are visible in the log
            phonopy_process.report_band_gap(opt_path)
            phonopy_process.phonopy_born_submit(opt_path, resources, dry_run, method)
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Batch BORN submission complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(done, queued, "BORN file already built")


def batch_born_generate(parent_dir):
    """Batch BORN generation from the completed dielectric calculations.

    For every structure whose ``2_phonopy_calcs/born_calc`` run has finished,
    builds the BORN file with phonopy-vasp-born (see
    :func:`phonopy_process.phonopy_born_generate`). That one file is the single
    source of the Born charges: the phonopy NAC, the phono3py NAC (its folder is
    refreshed with a copy) and the POP frequency all read it.

    Structures with no born_calc folder are skipped - for a metal that is
    correct, since Born charges are not defined - and a gapped structure without
    one is named in the log, because its phono3py conductivity runs will refuse
    to start until it has a BORN file.
    """
    say("Running batch BORN generation")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    still_needed, current = [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        born_calc = struct_dir / PHON_DIR_NAME / "born_calc"
        if not (born_calc / "vasprun.xml").exists():
            skipped += 1
            status, gap = phonopy_process.born_status(opt_path)
            if status == "missing":
                still_needed.append((struct_dir.name, gap))
            continue
        if _born_current(struct_dir):
            skipped += 1
            current.append(struct_dir.name)
            continue
        try:
            if phonopy_process.phonopy_born_generate(opt_path) is None:
                failed += 1
            else:
                success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Batch BORN generation complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(current, [], "Already up to date")
    if still_needed:
        print(
            "\nGapped structures with no finished dielectric calculation (their "
            "conductivity runs will refuse to start without a BORN file):"
        )
        for name, gap in still_needed:
            print(f"  {name}  (gap {gap:.3f} eV)")
    # a new BORN file (with FORCE_SETS there) completes the POP frequency's inputs
    batch_pop_frequencies(parent_dir, auto=True)


def born_rebuilds_due(parent_dir):
    """``[(struct_dir, state)]`` for every structure whose BORN file should be
    rebuilt from a denser dielectric mesh (see
    :func:`electrical.born_rebuild_state`). Quiet."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        struct_dirs = _optimised_structure_dirs(parent_dir)
    due = []
    for struct_dir in struct_dirs:
        try:
            state = electrical.born_rebuild_state(find_opt_final(struct_dir))
        except Exception:
            state = None
        if state is not None:
            due.append((struct_dir, state))
    return due


def batch_born_rebuild(parent_dir, retire_kappa=True):
    """Rebuild BORN from the converged dielectric mesh wherever it is due.

    The BORN run's own k-mesh is the coarsest point of Branch B's dielectric
    check; when its epsilon_inf is off the converged mesh's by more than the
    tolerance (recorded by the Branch B collect), BORN is built again from the
    converged run (:func:`electrical.rebuild_born`). Everything read from the
    old BORN then needs redoing:

    - the POP frequency is computed again here;
    - with ``retire_kappa``, kappa results are moved into an ``old_BORN_<time>``
      folder (:func:`phono3py_process.retire_kappa_results`), so the RTA sweep
      (Workflow 5 > 3) runs again with the new NAC; without it they are kept
      and named;
    - AMSET runs that already finished used the old POP frequency: they are
      named, and runs submitted from now on use the new one.

    Returns the names of the structures rebuilt.
    """
    import time

    say("Rebuilding BORN files from the converged dielectric meshes")
    due = born_rebuilds_due(parent_dir)
    if not due:
        print(
            "No BORN file needs rebuilding: none differs from its converged "
            "dielectric mesh by more than the tolerance (or Branch B has not "
            "been collected yet - Workflow 6 > 2 makes that check)."
        )
        return []
    folder_name = time.strftime("old_BORN_%Y%m%d-%H%M%S")
    rebuilt, failed, moved, kept, amset_used = [], [], [], [], []
    for struct_dir, _state in progress(due):
        print(f"\n=== {struct_dir.name}")
        opt_path = find_opt_final(struct_dir)
        try:
            label = electrical.rebuild_born(opt_path)
        except Exception as exc:
            label = None
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
        if label is None:
            failed.append(struct_dir.name)
            continue
        rebuilt.append(struct_dir.name)
        if phono3py_process.kappa_results_exist(opt_path):
            if retire_kappa:
                n = phono3py_process.retire_kappa_results(opt_path, folder_name)
                print(f"  {n} kappa result file(s) moved into {folder_name}/.")
                moved.append(struct_dir.name)
            else:
                kept.append(struct_dir.name)
        amset_dir = struct_dir / amset_runs.AMSET_DIR_NAME
        if amset_dir.is_dir() and any(amset_dir.rglob("transport_*.json")):
            amset_used.append(struct_dir.name)
    print(
        f"\nBORN rebuild complete: {len(rebuilt)} rebuilt, {len(failed)} failed"
        + (f" ({', '.join(failed)})" if failed else "") + "."
    )
    if moved:
        print(
            f"Kappa results made with the old BORN moved aside ({', '.join(moved)}): "
            "run the RTA sweep again (Workflow 5 > 3), then collect it (5 > 4)."
        )
    if kept:
        print(
            f"Kappa results made with the old BORN were kept ({', '.join(kept)}): "
            "their NAC used the old Born charges."
        )
    if amset_used:
        print(
            "Finished AMSET runs used the old POP frequency "
            f"({', '.join(amset_used)}); runs submitted from now on use the new "
            "one."
        )
    if rebuilt:
        # BORN changed: the POP frequency built from it is out of date
        batch_pop_frequencies(parent_dir, auto=True)
    return rebuilt


def pop_pending(parent_dir):
    """Structures under ``parent_dir`` whose POP frequency needs computing.

    ``{struct_dir: "missing" | "stale"}`` - FORCE_SETS and BORN both exist,
    and the POP frequency is not there or is older than either of them (see
    :func:`gogophono.workflow.status_report.pop_state`). Quiet: it is the check
    other batch steps make before computing it as a by-product.
    """
    import contextlib
    import io

    from gogophono.workflow import status_report as sr

    with contextlib.redirect_stdout(io.StringIO()):
        struct_dirs = _optimised_structure_dirs(parent_dir)
    pending = {}
    for struct_dir in struct_dirs:
        state = sr.pop_state(struct_dir)
        if state in ("missing", "stale"):
            pending[struct_dir] = state
    return pending


def batch_pop_frequencies(parent_dir, auto=False):
    """Compute the POP frequency wherever FORCE_SETS and BORN allow it.

    The POP frequency is a phonon property - the Gamma-point modes weighted by
    their Born charges - so it is ready as soon as stages 3 and 4 are, and takes
    seconds on this machine (no job). Only structures where it is missing or
    older than FORCE_SETS / BORN are computed (:func:`pop_pending`).

    ``auto``: called as a by-product of another batch step (force sets, BORN
    files, the Branch B collection, AMSET submission) - says nothing when there
    is nothing to do. Needs Phonopy-Spectroscopy; without it, the structures
    waiting are named and nothing is computed. Returns the number computed.
    """
    from gogophono.tools import spectroscopy_lib

    pending = pop_pending(parent_dir)
    if not pending:
        if not auto:
            print(
                "POP frequencies: nothing to compute - every structure with "
                "FORCE_SETS and BORN has a current one."
            )
        return 0
    if not spectroscopy_lib.available():
        print(
            f"\nPOP frequency needed for {len(pending)} structure(s) "
            f"({', '.join(d.name for d in pending)}), but Phonopy-Spectroscopy "
            "is not set up: fetch it from Workflow 7 > 6 (it asks once)."
        )
        return 0
    say(f"Computing the POP frequency for {len(pending)} structure(s)")
    done, failed = [], []
    for struct_dir, state in pending.items():
        print(f"\n=== {struct_dir.name} ({'out of date' if state == 'stale' else 'new'})")
        try:
            ok = phonopy_process.phonopy_pop_frequency(find_opt_final(struct_dir))
        except Exception as exc:
            ok = None
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
        (done if ok is not None else failed).append(struct_dir.name)
    print(
        f"POP frequencies: {len(done)} computed, {len(failed)} failed"
        + (f" ({', '.join(failed)})" if failed else "") + "."
    )
    return len(done)


# ---------------------------------------------------------------------------
# Batch phono3py (lattice thermal conductivity)
#
# The workflow runs in series up to the harmonic phonons - convergence ->
# optimisation -> phonopy displacements/FORCE_SETS (+ the dielectric/BORN run) -
# and then branches: this phono3py stage and the tensor stage need nothing from
# each other and run in parallel. AMSET then takes kappa_lattice from here and
# the tensors from the other branch. Each step below picks up only the
# structures that are ready for it and reports the rest, so a batch can be
# re-run as its jobs finish.
# ---------------------------------------------------------------------------


def batch_phono3py_setup(
    parent_dir,
    resources,
    dry_run=False,
    override_map=None,
    cutoff_pair_distance=None,
    allow_unstable=False,
    skip_existing=True,
):
    """Batch phono3py stage 1: pair displacements + force-calc submission.

    For every structure whose harmonic stage has reached FORCE_SETS, checks the
    harmonic spectrum for imaginary modes, creates the pair-displaced supercells
    and submits their single points as a job array.

    - The fc3 supercell is inherited from the harmonic run unless the structure's
      folder name is in ``override_map`` (``{name: [na, nb, nc]}``, loaded with
      :func:`load_supercell_overrides`).
    - FORCE_SETS is required (not just the displacements): without it the
      imaginary-mode check cannot run, and the check is the point of gating here.
    - Unstable structures are skipped and listed unless ``allow_unstable``.
    - With ``skip_existing`` a structure whose force calculations were already
      queued (or have produced output) is left alone, so re-running the batch
      never resubmits hundreds of single points. One that was only prepared - a
      dry run, a refused submission, a crash between setup and submission - is
      set up and submitted again (see
      :func:`phono3py_process.forces_submission_state`).
    """
    override_map = override_map or {}
    say("Running batch phono3py setup + pair-displacement force submission")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    unstable = []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        phon = struct_dir / PHON_DIR_NAME
        phon3 = struct_dir / PHON3PY_DIR_NAME
        if not (phon / "FORCE_SETS").exists():
            skipped += 1
            print(
                f"NO HARMONIC FORCE_SETS FOR {struct_dir}! Run 'Batch force "
                "constants' after the phonopy force calcs finish. SKIPPING"
            )
            continue
        state = phono3py_process.forces_submission_state(phon3)
        if skip_existing and state == "submitted":
            skipped += 1
            print(
                f"{struct_dir.name}: phono3py force calcs already submitted - "
                "SKIPPING (if they stopped, Batch phono3py -> 7 resubmits the "
                "unfinished ones)"
            )
            continue
        if skip_existing and state == "unknown":
            # job scripts from before submissions were recorded, and no output
            # yet: they may still be sitting in the queue, so do not double up
            skipped += 1
            print(
                f"{struct_dir.name}: phono3py job scripts exist but there is no "
                "record of their submission and no output yet - they may still "
                "be queued. SKIPPING. If they were never submitted, delete "
                f"{phon3 / 'phono3py_disp.yaml'} and re-run this step."
            )
            continue
        if state == "prepared":
            say(f"{struct_dir.name}: set up but never submitted - redoing")
        try:
            go_ahead, stability = phono3py_process.check_harmonic_stability(
                opt_path, allow_unstable
            )
            if not go_ahead:
                skipped += 1
                unstable.append((struct_dir.name, stability))
                continue
            disp = override_map.get(struct_dir.name)
            if disp is not None:
                say(f"{struct_dir.name}: fc3 supercell {disp} (override)")
            ok = phono3py_process.phono3py_setup(
                disp,
                opt_path,
                cutoff_pair_distance=cutoff_pair_distance,
                allow_unstable=True,
                stability_result=stability,
            )
            if ok and phono3py_process.phono3py_forces_submit(
                opt_path, resources, dry_run
            ):
                success += 1
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Phono3py setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    if unstable:
        print(
            "\nSkipped as dynamically unstable (imaginary harmonic modes - phono3py "
            "would drop them from kappa). Re-run with allow_unstable to include:"
        )
        for name, stability in unstable:
            print(
                f"  {name}  ({phonopy_process.describe_imaginary_extent(stability)}, "
                f"min {stability['min_freq']:.3f} THz)"
            )


def batch_phono3py_force_constants(parent_dir):
    """Batch phono3py stage 2: FORCES_FC3 -> fc2.hdf5 (inherited) -> fc3.hdf5.

    Local post-processing once the pair-displacement jobs have finished.
    Structures whose single points are not all complete are skipped as "not
    ready" (phono3py reports which), and ones that already have fc3.hdf5 are
    skipped as done, so this can be re-run as jobs come in.
    """
    say("Running batch phono3py force constants")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        phon3 = struct_dir / PHON3PY_DIR_NAME
        if not (phon3 / "phono3py_disp.yaml").exists():
            skipped += 1
            print(f"NO PHONO3PY SETUP FOR {struct_dir}! SKIPPING")
            continue
        if (phon3 / "fc3.hdf5").exists():
            skipped += 1
            print(f"{struct_dir.name}: fc3.hdf5 already built - SKIPPING")
            continue
        opt_path = find_opt_final(struct_dir)
        try:
            if phono3py_process.phono3py_force_sets(opt_path) is None:
                skipped += 1
                continue
            if phono3py_process.phono3py_inherit_fc2(opt_path) is None:
                failed += 1
                continue
            if phono3py_process.phono3py_force_constants(opt_path) is None:
                failed += 1
                continue
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Phono3py force constants complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


def batch_kappa_submit(
    parent_dir,
    resources,
    sizes=None,
    dry_run=False,
    mode="rta",
    allow_no_nac=False,
    temperature_range=None,
    mesh_overrides=None,
):
    """Batch phono3py stage 3: submit conductivity runs for every ready structure.

    Two uses, chosen by ``sizes``:

    - a list of sizes (e.g. ``range(8, 29, 4)``) submits the q-point
      convergence SWEEP; each structure's meshes are scaled to its own
      reciprocal lattice (see :func:`phono3py_process.kappa_sweep_meshes`).
    - ``None`` submits one PRODUCTION run per structure at the mesh its RTA
      sweep selected (:func:`batch_kappa_collect`) - the route for LBTE/Wigner,
      which are too expensive to sweep.

    ``mesh_overrides`` (``{name: [qa, qb, qc]}``) pins a single mesh for a
    structure in either case. Gapped structures with no BORN file are skipped
    and listed unless ``allow_no_nac``.
    """
    mesh_overrides = mesh_overrides or {}
    say(f"Running batch {phono3py_process.TRANSPORT_NAMES.get(mode, mode)} submission")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    no_born, no_selection = [], []
    done, queued = [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        phon3 = struct_dir / PHON3PY_DIR_NAME
        if not (phon3 / "fc3.hdf5").exists():
            skipped += 1
            print(f"NO fc3.hdf5 FOR {struct_dir}! SKIPPING")
            continue
        opt_path = find_opt_final(struct_dir)

        status, gap = phonopy_process.born_status(opt_path)
        if status == "missing" and not allow_no_nac:
            skipped += 1
            no_born.append((struct_dir.name, gap))
            continue

        if struct_dir.name in mesh_overrides:
            meshes = [mesh_overrides[struct_dir.name]]
        elif sizes is not None:
            meshes = phono3py_process.kappa_sweep_meshes(opt_path, sizes)
        else:
            selection = phono3py_process.read_kappa_selection(opt_path, "rta")
            if not selection or not selection.get("mesh"):
                skipped += 1
                no_selection.append(struct_dir.name)
                continue
            meshes = [selection["mesh"]]

        # a re-run submits only the meshes with no result and none in the queue
        meshes, done_m, queued_m = phono3py_process.kappa_meshes_to_run(
            opt_path, meshes, mode
        )
        if not meshes:
            skipped += 1
            (done if not queued_m else queued).append(struct_dir.name)
            continue
        if done_m or queued_m:
            print(
                f"{struct_dir.name}: {len(done_m)} mesh(es) already done and "
                f"{len(queued_m)} already submitted - submitting the other "
                f"{len(meshes)}."
            )

        try:
            if phono3py_process.phono3py_kappa_submit(
                opt_path,
                meshes,
                resources,
                dry_run,
                mode=mode,
                allow_no_nac=allow_no_nac,
                temperature_range=temperature_range,
            ):
                success += 1
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Conductivity submission complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(done, queued, "Every mesh already computed")
    if no_born:
        print(
            "\nSkipped - gapped but no BORN file (generate it: Workflow -> BORN "
            "-> option 2, or pass allow_no_nac):"
        )
        for name, gap in no_born:
            print(f"  {name}  (gap {gap:.3f} eV)")
    if no_selection:
        print(
            "\nSkipped - no converged RTA mesh selected yet (collect the RTA sweep "
            "first):"
        )
        for name in no_selection:
            print(f"  {name}")


def batch_kappa_collect(
    parent_dir,
    temperature=300.0,
    mode="rta",
    tolerance_pct=phono3py_process.DEFAULT_KAPPA_TOLERANCE_PCT,
    check_temperatures=None,
    export=True,
    allow_partial=False,
):
    """Batch phono3py stage 4: convergence table, mesh choice and kappa(T) export.

    For every structure with kappa files of this treatment: collects the
    convergence table and selects the mesh (see
    :func:`phono3py_process.phono3py_kappa_collect`), then - with ``export`` -
    writes kappa_lattice against temperature at that mesh, which is what the
    AMSET/zT stage takes. One summary row per structure goes into
    ``kappa_summary.csv`` (``kappa_summary_<mode>.csv`` for LBTE/Wigner) under
    ``parent_dir``, so unconverged or unstable structures stand out.

    A structure with submitted meshes still lacking a result is held back
    unless ``allow_partial``: the densest meshes finish last, so a choice made
    without them is usually only "converged" against coarser meshes.
    """
    say(f"Running batch kappa collection ({mode})")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    rows = []
    held = []
    success, failed, skipped = 0, 0, 0
    for struct_dir in progress(struct_dirs):
        phon3 = struct_dir / PHON3PY_DIR_NAME
        if not phono3py_process._kappa_files(phon3, mode):
            skipped += 1
            continue
        if not allow_partial:
            detail = _unfinished_kappa(struct_dir, mode)
            if detail:
                held.append((struct_dir.name, detail))
                continue
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        try:
            if (
                phono3py_process.phono3py_kappa_collect(
                    opt_path,
                    temperature,
                    mode=mode,
                    tolerance_pct=tolerance_pct,
                    check_temperatures=check_temperatures,
                )
                is None
            ):
                failed += 1
                continue
            selection = phono3py_process.read_kappa_selection(opt_path, mode) or {}
            kappa_at_t = None
            if export:
                csv_path = phono3py_process.phono3py_kappa_export(opt_path, mode=mode)
                kappa_at_t = _kappa_at(csv_path, temperature)
            n_imaginary = None
            record = phon3 / phono3py_process.STABILITY_RECORD
            if record.exists():
                with open(record) as handle:
                    n_imaginary = json.load(handle).get("n_imaginary")
            rows.append(
                {
                    "structure": struct_dir.name,
                    "mesh": "x".join(str(n) for n in selection.get("mesh") or []),
                    "converged": selection.get("converged"),
                    f"kappa_iso_{temperature:g}K": kappa_at_t,
                    "n_imaginary_harmonic": n_imaginary,
                    "born": phonopy_process.born_status(opt_path)[0],
                }
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")

    if rows:
        label = phono3py_process._kappa_label(mode)
        summary = Path(parent_dir) / f"kappa_summary{label}.csv"
        with open(summary, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSummary written to {summary}.")
        unconverged = [r["structure"] for r in rows if not r["converged"]]
        if unconverged:
            print(
                "NOT converged (extend the sweep before using their kappa): "
                + ", ".join(unconverged)
            )
    print(
        f"Kappa collection complete: {success} succeeded, "
        f"{skipped} skipped (no kappa files), {failed} failed"
        + (f", {len(held)} held back." if held else ".")
    )
    _report_held_back(held)


def batch_kappa_export(parent_dir, mode, temperature=300.0):
    """Batch export of a production treatment's kappa_lattice(T) (LBTE / Wigner).

    The RTA route goes through :func:`batch_kappa_collect`, which sweeps and
    selects. LBTE and Wigner are single production runs at the RTA-selected
    mesh, so there is nothing to collect: each structure with a run of this
    treatment gets kappa_lattice_vs_T_<mode>.csv written (see
    :func:`phono3py_process.phono3py_kappa_export`), and one summary row per
    structure goes into ``kappa_summary_<mode>.csv`` under ``parent_dir``.
    """
    name = phono3py_process.TRANSPORT_NAMES.get(mode, mode)
    say(f"Running batch kappa export ({name})")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    rows = []
    success, failed, skipped = 0, 0, 0
    for struct_dir in progress(struct_dirs):
        phon3 = struct_dir / PHON3PY_DIR_NAME
        if not phono3py_process._kappa_files(phon3, mode):
            skipped += 1
            continue
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        try:
            csv_path = phono3py_process.phono3py_kappa_export(opt_path, mode=mode)
            if csv_path is None:
                failed += 1
                continue
            selection = phono3py_process.read_kappa_selection(opt_path, "rta") or {}
            rows.append(
                {
                    "structure": struct_dir.name,
                    "rta_selected_mesh": "x".join(
                        str(n) for n in selection.get("mesh") or []
                    ),
                    "rta_converged": selection.get("converged"),
                    f"kappa_iso_{temperature:g}K": _kappa_at(csv_path, temperature),
                    "born": phonopy_process.born_status(opt_path)[0],
                }
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")

    if rows:
        label = phono3py_process._kappa_label(mode)
        summary = Path(parent_dir) / f"kappa_summary{label}.csv"
        with open(summary, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSummary written to {summary}.")
    print(
        f"Kappa export complete: {success} succeeded, "
        f"{skipped} skipped (no {name} runs), {failed} failed."
    )


def _kappa_at(csv_path, temperature):
    """k_iso at the temperature nearest ``temperature`` in an export CSV, or None."""
    if csv_path is None:
        return None
    try:
        with open(csv_path, newline="") as handle:
            reader = csv.DictReader(handle)
            best = min(reader, key=lambda r: abs(float(r["T [K]"]) - temperature))
        return float(best["k_iso [W/m.K]"])
    except (OSError, ValueError, KeyError):
        return None


# ---------------------------------------------------------------------------
# Batch electrical properties (Branch B: the tensors AMSET needs)
#
# Runs alongside the phono3py branch, on the optimised cell: elastic constants,
# deformation potentials and the dielectric k-mesh check (which starts from the
# BORN run, stage 4). The POP frequency is NOT part of this branch - it comes
# from the phonons and BORN (stages 3 and 4, then Batch analysis -> POP).
# ---------------------------------------------------------------------------

ELECTRICAL_SUBMIT = {
    "wavefunction": electrical.wavefunction_submit,
    "hybrid_gap": electrical.hybrid_gap_submit,
    "elastic": electrical.elastic_submit,
    "deformation": electrical.deformation_submit,
    "dielectric": electrical.dielectric_submit,
}


def refresh_stability(struct_dirs):
    """Run the harmonic stability check wherever FORCE_SETS has none.

    For each structure with FORCE_SETS but no stability verdict, or one older
    than FORCE_SETS, samples the phonons (:func:`phonopy_process.
    harmonic_stability`, run locally in seconds, nothing submitted), which
    records the verdict. Quiet. Returns ``(checked, failed)`` structure names.
    """
    import contextlib
    import io

    from gogophono.workflow import status_report as sr

    checked, failed = [], []
    for struct_dir in struct_dirs:
        if sr.phonon_verdict(struct_dir) != "unchecked":
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result = phonopy_process.harmonic_stability(find_opt_final(struct_dir))
        except Exception:
            result = None
        (checked if result is not None else failed).append(struct_dir.name)
    return checked, failed


# why Branch B waits for a structure, by its phonon verdict
_PHONON_WAIT_REASON = {
    "no_phonons": "phonons not finished",
    "unchecked": "stability check failed - Workflow 3 > 3 shows why",
}


def branch_b_holds(parent_dir):
    """``{name: verdict}`` for the structures Branch B would hold back.

    Runs the missing stability checks first (:func:`refresh_stability`). The
    verdicts are those of :func:`status_report.phonon_verdict`: "unstable", or
    "no_phonons" / "unchecked" for a structure with no verdict yet. Quiet.
    """
    import contextlib
    import io

    from gogophono.workflow import status_report as sr

    with contextlib.redirect_stdout(io.StringIO()):
        struct_dirs = _optimised_structure_dirs(parent_dir)
    refresh_stability(struct_dirs)
    verdicts = {d.name: sr.phonon_verdict(d) for d in struct_dirs}
    return {name: v for name, v in verdicts.items() if v != "stable"}


def batch_electrical_submit(
    parent_dir, resources, dry_run=False, properties=electrical.DEFAULT_PROPERTIES,
    allow_unstable=False, allow_unchecked=False,
):
    """Set up and submit the chosen electrical calculations for every structure.

    Each property is skipped for a structure where it is already finished or
    queued (see :func:`electrical.property_states`), so the step can be re-run
    as structures are added. The dielectric check needs the structure's BORN
    run set up first (Batch BORN / dielectric).

    Branch B starts only on a structure whose phonons are shown stable: one
    found unstable is replaced by its distortion, and its Branch B runs would
    be wasted. So the missing stability checks are run first
    (:func:`refresh_stability`), and structures are skipped and listed when
    their phonons are not finished or the check failed (unless
    ``allow_unchecked``), or when they have imaginary harmonic modes (unless
    ``allow_unstable``: phono3py stops them too, so they would never reach zT).
    """
    from gogophono.workflow import status_report as sr

    say("Running batch electrical property submission")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    checked, _ = refresh_stability(struct_dirs)
    if checked:
        print(
            f"Phonon stability checked first for {len(checked)} structure(s): "
            f"{', '.join(checked)}"
        )
    verdicts = {d.name: sr.phonon_verdict(d) for d in struct_dirs}
    counts = {p: [0, 0, 0] for p in properties}  # submitted, skipped, failed
    existing = {p: ([], []) for p in properties}  # done, queued
    no_born, held, waiting = [], [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            for p in properties:
                counts[p][1] += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        # Branch B waits for the phonons to be shown stable
        verdict = verdicts[struct_dir.name]
        hold = True
        if verdict == "unstable" and not allow_unstable:
            held.append(struct_dir.name)
        elif verdict in _PHONON_WAIT_REASON and not allow_unchecked:
            waiting.append(f"{struct_dir.name} ({_PHONON_WAIT_REASON[verdict]})")
        else:
            hold = False
        if hold:
            for p in properties:
                counts[p][1] += 1
            continue
        states = electrical.property_states(struct_dir)
        for prop in properties:
            done, queued = existing[prop]
            if _skip_existing(
                states[prop], struct_dir.name, prop,
                struct_dir / electrical.ELEC_DIR_NAME, done, queued,
            ):
                counts[prop][1] += 1
                continue
            if prop == "dielectric" and not (
                electrical.born_calc_folder(opt_path) / "INCAR"
            ).is_file():
                counts[prop][1] += 1
                no_born.append(struct_dir.name)
                continue
            try:
                ok = ELECTRICAL_SUBMIT[prop](opt_path, resources, dry_run)
            except Exception as exc:
                ok = False
                print(f"ERROR processing {prop} for {struct_dir}: {_describe_exc(exc)}")
            counts[prop][0 if ok else 2] += 1

    print("Batch electrical property submission complete:")
    for prop in properties:
        sub, skip, fail = counts[prop]
        print(f"  {prop:<12} {sub} submitted, {skip} skipped, {fail} failed")
    for prop in properties:
        done, queued = existing[prop]
        if done or queued:
            print(f" {prop}:")
            _report_existing(done, queued)
    if no_born:
        print(
            "  No BORN/dielectric run set up yet (submit it with Batch BORN / "
            f"dielectric first) - dielectric check skipped: {', '.join(no_born)}"
        )
    if held:
        print(
            "  Skipped as dynamically unstable (follow their soft modes first, "
            f"Workflow 3 > 4, or include them when asked): {', '.join(held)}"
        )
    if waiting:
        print(
            "  Waiting on the phonons (Branch B starts once a structure is shown "
            "stable; Workflow 3, or include them when asked): "
            + ", ".join(waiting)
        )


def batch_electrical_collect(parent_dir):
    """Read every finished electrical calculation and write the AMSET settings.

    For each structure: the elastic tensor, deformation.h5 (amset deform read),
    the dielectric k-mesh comparison, then amset_material_settings.yaml from
    whatever is available - with the POP frequency taken from the phonon
    branch where it has been computed, and flagged where it has not. Writes
    batch_electrical_summary.csv in ``parent_dir``.
    """
    say("Running batch electrical property collection")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return
    # the settings file carries the POP frequency: make any that are due first
    batch_pop_frequencies(parent_dir, auto=True)

    rows = []
    for struct_dir in progress(struct_dirs):
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            continue
        print(f"\n=== {struct_dir.name}")
        states = electrical.property_states(struct_dir)
        try:
            if "complete" in (states["wavefunction"], states["hybrid_gap"]):
                electrical.collect_band_gaps(opt_path)
            wave_h5 = struct_dir / electrical.ELEC_DIR_NAME / (
                electrical.WAVEFUNCTION_DIR
            ) / electrical.WAVEFUNCTION_H5
            if states["wavefunction"] == "complete" and not wave_h5.is_file():
                electrical.wavefunction_collect(opt_path)
            if states["elastic"] == "complete":
                electrical.elastic_collect(opt_path)
            h5 = struct_dir / electrical.ELEC_DIR_NAME / electrical.DEFORM_DIR / (
                electrical.DEFORMATION_H5
            )
            if states["deformation"] == "complete" and not h5.is_file():
                electrical.deformation_collect(opt_path)
            if electrical.dielectric_points(opt_path):
                electrical.dielectric_collect(opt_path)
            electrical.write_amset_settings(opt_path)
            settings, missing, _ = electrical.amset_settings(opt_path)
        except Exception as exc:
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
            continue
        row = {"structure": struct_dir.name}
        for key in electrical.SETTINGS_ORDER:
            if key in settings:
                row[key] = "set"
            elif key == "piezoelectric_constant" and str(
                missing.get(key, "")
            ).startswith("zero"):
                # left out on purpose (centrosymmetric): not a gap
                row[key] = "zero (omitted)"
            else:
                row[key] = "missing"
        # complete = what the AMSET submission requires (the band gap and a
        # zero piezoelectric tensor are optional), plus the band structure
        row["amset_inputs_complete"] = "yes" if (
            all(key in settings for key in amset_runs.REQUIRED)
            and amset_runs.vasprun_path(opt_path).is_file()
        ) else "no"
        rows.append(row)

    if not rows:
        print("No optimised structures to collect.")
        return
    summary = Path(_search_root(parent_dir)) / "batch_electrical_summary.csv"
    with open(summary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    complete = [r["structure"] for r in rows if r["amset_inputs_complete"] == "yes"]
    no_pop = [r["structure"] for r in rows if r["pop_frequency"] == "missing"]
    print(
        f"\nElectrical collection complete: {len(complete)} of {len(rows)} "
        f"structure(s) have every input AMSET needs. Summary: {summary}"
    )
    if no_pop:
        print(
            "  POP frequency still missing (it is made once the phonons, stage 3, "
            f"and BORN, stage 4, are done): {', '.join(no_pop)}"
        )


def batch_amset_submit(
    parent_dir, stage, resources, dry_run=False, grid=None, factors=None,
    factor=None,
):
    """Submit one AMSET stage ("convergence" or "production") for every structure.

    A structure is skipped where the stage is finished or queued, where an
    AMSET input is still missing (listed), and - for production - where no
    interpolation factor has been chosen yet (unless ``factor`` is given).
    ``grid`` / ``factors`` default to the stage's own (see
    :mod:`gogophono.transport.amset_runs`).
    """
    name = amset_runs.STAGE_NAMES[stage]
    say(f"Running batch AMSET {name} submission")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return
    grid = grid or (
        amset_runs.CONV_GRID if stage == "convergence" else amset_runs.PROD_GRID
    )
    # AMSET reads the POP frequency: make any that are due (or out of date) first
    batch_pop_frequencies(parent_dir, auto=True)
    submitted, failed = [], []
    done, queued = [], []
    not_ready, no_factor = {}, []
    for struct_dir in progress(struct_dirs):
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        if _skip_existing(
            amset_runs.stage_state(struct_dir, stage), struct_dir.name,
            f"AMSET {name}", struct_dir / amset_runs.AMSET_DIR_NAME / stage,
            done, queued,
        ):
            continue
        try:
            _, problems, _ = amset_runs.material_inputs(opt_path)
            if problems:
                not_ready[struct_dir.name] = problems
                continue
            if stage == "convergence":
                ok = amset_runs.convergence_submit(
                    opt_path, resources, dry_run,
                    factors or amset_runs.CONV_FACTORS, grid,
                )
            else:
                if factor is None and amset_runs.read_interpolation_record(
                    opt_path
                ) is None:
                    no_factor.append(struct_dir.name)
                    continue
                ok = amset_runs.production_submit(
                    opt_path, resources, dry_run, factor, grid
                )
        except Exception as exc:
            ok = False
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
        (submitted if ok else failed).append(struct_dir.name)

    print(
        f"Batch AMSET {name} submission complete: {len(submitted)} submitted, "
        f"{len(failed)} failed."
    )
    _report_existing(done, queued)
    if not_ready:
        print("  Not ready - an AMSET input is missing (see Workflow p):")
        for struct, problems in sorted(not_ready.items()):
            print(f"    {struct}: {', '.join(problems)}")
    if no_factor:
        print(
            "  No interpolation factor chosen yet (collect the convergence runs "
            f"first): {', '.join(no_factor)}"
        )


def batch_amset_collect(parent_dir, stage, allow_partial=False):
    """Collect one AMSET stage for every structure that has finished runs.

    Convergence: compares the factors and records the chosen one per
    structure. Production: writes each structure's amset_transport.csv. Both
    write a one-line-per-structure summary CSV in ``parent_dir``.

    A structure with some runs still unfinished is held back unless
    ``allow_partial``: the factor would be chosen, or the transport table
    written, from part of the grid.
    """
    name = amset_runs.STAGE_NAMES[stage]
    say(f"Running batch AMSET {name} collection")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return
    rows = []
    held = []
    for struct_dir in progress(struct_dirs):
        opt_path = find_opt_final(struct_dir)
        folder = struct_dir / amset_runs.AMSET_DIR_NAME / stage
        finished, total = amset_runs.run_counts(folder)
        if not total:
            continue
        if not allow_partial:
            detail = _unfinished_amset(struct_dir, stage)
            if detail:
                held.append((struct_dir.name, detail))
                continue
        print(f"\n=== {struct_dir.name}")
        row = {"structure": struct_dir.name, "runs_finished": finished,
               "runs": total}
        try:
            if stage == "convergence":
                result = amset_runs.convergence_collect(opt_path)
                if result is not None:
                    row["interpolation_factor"], row["converged"] = result
            else:
                best = amset_runs.production_collect(opt_path) or {}
                for carrier in amset_runs.CARRIERS:
                    if carrier in best:
                        top = best[carrier]
                        row[f"{carrier}_max_power_factor_W_mK2"] = top[amset_runs.PF]
                        row[f"{carrier}_at_concentration_cm3"] = top["concentration_cm3"]
                        row[f"{carrier}_at_temperature_K"] = top["temperature_K"]
        except Exception as exc:
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
        rows.append(row)

    if not rows:
        if held:
            print(f"No structures collected for AMSET {name}.")
            _report_held_back(held)
        else:
            print(f"No structures with AMSET {name} runs.")
        return
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    summary = Path(_search_root(parent_dir)) / f"batch_amset_{stage}_summary.csv"
    with open(summary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nBatch AMSET {name} collection complete ({len(rows)} structure(s)). "
          f"Summary: {summary}")
    _report_held_back(held)


def batch_qha_setup(parent_dir, strains, relax, resources, dry_run=False):
    """Batch QHA stage 1: volume-scaled energy calcs for every structure.

    Runs :func:`phonopy_process.phonopy_qha_setup` for each optimised structure
    under ``parent_dir`` with the shared strain grid and relax/static choice.
    """
    say("Running batch QHA setup (volume energy calcs)")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    done, queued = [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        qha_folder = phonopy_process._qha_folder(opt_path)
        if _skip_existing(
            _qha_volumes_state(qha_folder), struct_dir.name, "QHA volume",
            qha_folder, done, queued,
        ):
            skipped += 1
            continue
        try:
            phonopy_process.phonopy_qha_setup(
                opt_path, strains, relax, resources, dry_run
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Batch QHA setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(done, queued)
    if done or queued:
        print(
            "  (A different strain grid for one of them needs its qha_calcs "
            "folder moved or deleted first.)"
        )


def batch_qha_phonons(parent_dir, target_length, resources, dry_run=False):
    """Batch QHA stage 2: phonons at each volume for every structure.

    The supercell is auto-sized per structure from its optimised lattice to reach
    ``target_length`` (A), mirroring :func:`batch_phonopy_setup`, then
    :func:`phonopy_process.phonopy_qha_phonons` is run for each structure.
    """
    say("Running batch QHA phonons")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
    done, queued = [], []
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        qha_folder = phonopy_process._qha_folder(opt_path)
        if _skip_existing(
            _qha_phonons_state(qha_folder), struct_dir.name, "QHA phonon",
            qha_folder, done, queued,
        ):
            skipped += 1
            continue
        disp_values = phonopy_process.supercell_for_target_length(
            opt_path / "POSCAR.Opt", target_length
        )
        if disp_values is None:
            skipped += 1
            print(f"COULD NOT SIZE SUPERCELL FOR {struct_dir}! SKIPPING")
            continue
        try:
            phonopy_process.phonopy_qha_phonons(
                opt_path, disp_values, resources, dry_run
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(
        f"Batch QHA phonons complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )
    _report_existing(done, queued)


def batch_qha_process(parent_dir, mesh=(20, 20, 20)):
    """Batch QHA stage 3: process results and run phonopy-qha for every structure."""
    say("Running batch QHA processing")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed = 0, 0
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        try:
            if phonopy_process.phonopy_qha_process(opt_path, mesh) is None:
                failed += 1
            else:
                success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {_describe_exc(exc)}")
    print(f"Batch QHA processing complete: {success} succeeded, {failed} failed.")


def any_phonons_computed(parent_dir):
    """True when at least one structure under ``parent_dir`` has FORCE_SETS.

    The results summary's stability check needs computed phonons, so it is
    only worth offering once one structure has them.
    """
    from gogophono.workflow import status_report as sr

    return any(
        (struct_dir / PHON_DIR_NAME / "FORCE_SETS").is_file()
        for struct_dir in sr.find_structures(parent_dir)
    )


ZT_SUMMARY_COLUMNS = (
    "kappa_lattice_export",
    "branchB_complete",
    "branchB_collected",
    "pop_frequency_THz",
    "bandgap_for_amset_eV",
    "amset_ready",
    "amset_missing",
    "amset_stage",
    "interpolation_factor",
    "n_max_power_factor_W_mK2",
    "n_max_pf_concentration_cm3",
    "n_max_pf_temperature_K",
    "p_max_power_factor_W_mK2",
    "p_max_pf_concentration_cm3",
    "p_max_pf_temperature_K",
    "n_max_zT",
    "n_max_zT_concentration_cm3",
    "n_max_zT_temperature_K",
    "p_max_zT",
    "p_max_zT_concentration_cm3",
    "p_max_zT_temperature_K",
)


def _zt_summary_columns(struct_dir, opt_path):
    """The zT-stage columns of the results summary for one structure.

    Every column is always present (blank where it does not apply), so the CSV
    has the same shape whichever structures have got how far.
    """
    from gogophono.workflow import status_report as sr

    row = dict.fromkeys(ZT_SUMMARY_COLUMNS, "")
    if not validate_opt_dir(opt_path):
        return row
    try:
        export = (
            Path(struct_dir) / "analysis" / "lattice_thermal" / "kappa_lattice_vs_T.csv"
        )
        row["kappa_lattice_export"] = "yes" if export.is_file() else "no"

        elec = sr.electrical_status(struct_dir)
        if elec["started"]:
            row["branchB_complete"] = f"{elec['n_done']}/{elec['n_total']}"
            row["branchB_collected"] = "yes" if elec["collected"] else "no"
        else:
            row["branchB_complete"] = "not started"
            row["branchB_collected"] = "no"

        pop = sr.pop_status(struct_dir)
        row["pop_frequency_THz"] = round(pop["value"], 4) if pop["done"] else ""

        ready = amset_runs.readiness(opt_path, "workflow")
        if "bandgap" in ready.settings:
            row["bandgap_for_amset_eV"] = round(ready.settings["bandgap"], 3)
        row["amset_ready"] = "yes" if ready.ready else "no"
        row["amset_missing"] = "; ".join(
            f"{m.label} ({m.step})" for m in ready.missing
        )
        text, step = amset_runs.stage_progress(opt_path, "workflow")
        row["amset_stage"] = text + (f" - next: {step}" if step else "")
        record = amset_runs.read_interpolation_record(opt_path)
        if record:
            row["interpolation_factor"] = record["interpolation_factor"]
        for carrier, best in amset_runs.best_power_factors(opt_path).items():
            row[f"{carrier}_max_power_factor_W_mK2"] = best[amset_runs.PF]
            row[f"{carrier}_max_pf_concentration_cm3"] = best["concentration_cm3"]
            row[f"{carrier}_max_pf_temperature_K"] = best["temperature_K"]
        # from the last zT written (workflow AMSET menu 7, or gogophono-zt)
        from gogophono.transport import zt

        zt_csv = zt.zt_csv_path(opt_path)
        if zt_csv.is_file():
            for carrier, best in zt.best_zt(zt.read_zt_csv(zt_csv)).items():
                row[f"{carrier}_max_zT"] = round(best["zT_iso"], 4)
                row[f"{carrier}_max_zT_concentration_cm3"] = best["concentration_cm3"]
                row[f"{carrier}_max_zT_temperature_K"] = best["temperature_K"]
    except Exception as exc:
        row["amset_stage"] = f"could not read: {_describe_exc(exc)}"
    return row


def batch_results_summary(parent_dir, check_stability=False):
    """Collate a one-row-per-structure results CSV across a whole batch.

    Walks every crystal structure under ``parent_dir`` and records, where
    available: the chosen convergence parameters (k-mesh, ENCUT), the relaxed
    cell volume and final energy, whether phonons are ready (FORCE_SETS) and -
    optionally - the minimum phonon frequency (a dynamic-stability flag), the
    molecular-crystal lattice energy, and how far the zT stages have got
    (:data:`ZT_SUMMARY_COLUMNS`: the kappa export, Branch B, the POP frequency,
    whether AMSET can run and what it still needs, and its best power
    factors), and the latest scheduler job ID of each of its job folders.
    Writes ``batch_results_summary.csv`` in ``parent_dir``. The stability check recomputes a phonon mesh per structure, so
    it is off by default. Returns the csv path, or None if nothing was found.
    """
    from gogophono.workflow import status_report as sr
    from gogophono.convergence.conv_process import get_conv_val
    from gogophono.tools import lattice_energy

    parent = Path(parent_dir)
    structures = sr.find_structures(parent)
    if not structures:
        print(f"No crystal structures found under {parent}.")
        return None

    rows = []
    for struct_dir in progress(structures):
        row = {"structure": struct_dir.name}

        # chosen convergence parameters
        conv_dir = struct_dir / sr.CONV_DIR_NAME
        try:
            kx, ky, kz, encut = get_conv_val(conv_dir)
            row.update({"kx": kx, "ky": ky, "kz": kz, "ENCUT_eV": encut})
        except Exception:
            row.update({"kx": "", "ky": "", "kz": "", "ENCUT_eV": ""})

        # relaxed geometry + energy
        opt_path = find_opt_final(struct_dir)
        if validate_opt_dir(opt_path):
            try:
                cell = vp.read_poscar_cell(opt_path / "POSCAR.Opt")
                row["volume_Ang3"] = round(cell["volume"], 3)
            except Exception:
                row["volume_Ang3"] = ""
            outcar = lattice_energy._final_opt_outcar(opt_path)
            energy = vp.read_outcar_energy(outcar) if outcar else None
            row["final_energy_eV"] = energy if energy is not None else ""
        else:
            row["volume_Ang3"] = ""
            row["final_energy_eV"] = ""

        # phonon readiness / stability
        phon_dir = struct_dir / PHON_DIR_NAME
        has_fc = (phon_dir / "FORCE_SETS").is_file()
        row["phonons_ready"] = "yes" if has_fc else "no"
        if check_stability and has_fc:
            try:
                min_freq = phonopy_process.phonopy_stability_check(opt_path)
                row["min_freq_THz"] = round(min_freq, 4) if min_freq is not None else ""
                row["stable"] = (
                    "yes" if (min_freq is not None and min_freq > -0.05) else "no"
                )
            except Exception:
                row["min_freq_THz"] = ""
                row["stable"] = ""

        # lattice energy (only for molecular crystals with gas references)
        try:
            latt = lattice_energy.lattice_energy_for_structure(struct_dir)
            row["E_lattice_kJ_per_mol"] = (
                round(latt["e_latt_kjmol"], 2) if not latt.get("error") else ""
            )
        except Exception:
            row["E_lattice_kJ_per_mol"] = ""

        # the zT stages: phono3py, Branch B, POP, AMSET - each column says
        # whether that stage is done, and amset_missing what AMSET still needs
        row.update(_zt_summary_columns(struct_dir, opt_path))

        # replaced by its soft-mode distortion (the batch stages skip it)
        record = supersede.superseded_by(struct_dir)
        row["superseded_by"] = record.get("superseded_by", "?") if record else ""
        # the latest scheduler job ID per job folder, to look a problem
        # structure's jobs up (every submission: batch_job_ids.csv, Workflow p)
        row["latest_job_ids"] = "; ".join(
            f"{folder}={job}"
            for folder, job in submission.latest_job_ids(struct_dir).items()
        )

        rows.append(row)

    # union of keys across rows so partial data still writes cleanly
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    csv_path = parent / "batch_results_summary.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote batch results summary for {len(rows)} structure(s) to {csv_path}.")
    return csv_path


def batch_cleanup(parent_dir, confirmed=False):
    """Delete removable VASP scratch files across a whole batch tree.

    Thin wrapper over :func:`gogophono.tools.housekeeping.clean_calc_directory`
    so a finished high-throughput run can reclaim disk in one step. Previews
    first and only deletes when ``confirmed`` is True (the menu obtains that
    confirmation, since the deletion is irreversible). Returns bytes reclaimed.
    """
    return housekeeping.clean_calc_directory(parent_dir, confirmed=confirmed)
