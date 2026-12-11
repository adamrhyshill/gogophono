"""Reclaim disk space from completed VASP calculations.

VASP leaves large binary scratch files behind that are only needed while a job
runs (the wavefunction ``WAVECAR``, charge densities ``CHGCAR``/``CHG``, ...).
Once a stage is finished these can be deleted to reclaim a lot of disk without
losing anything the workflow needs downstream: ``vasprun.xml`` (phonopy reads
the forces from it), ``OUTCAR``, ``CONTCAR``/``POSCAR.Opt``, ``FORCE_SETS`` and
the phonopy inputs are all preserved.

Deleting is destructive and cannot be undone, so the caller is expected to
confirm first; :func:`preview_cleanup` reports what would be removed and how much
space it would free without touching anything.
"""

import os
from pathlib import Path

# Files safe to delete after a run has finished. These are regenerable scratch
# outputs; nothing here is read by a later workflow stage. vasprun.xml is
# deliberately NOT in this list - phonopy collects the displacement forces from
# it, so removing it would break force-set generation.
REMOVABLE_NAMES = (
    "WAVECAR",
    "CHGCAR",
    "CHG",
    "TMPCAR",
    "WAVEDER",
    "PROCAR",
    "vaspwave.h5",
    "DOSCAR",
    "ELFCAR",
    "LOCPOT",
    "PCDAT",
)


def _still_needed(path):
    """True for scratch a later step still reads.

    The electrical stage's dense run (3_electrical_calcs/wavefunction) keeps
    its WAVECAR until ``amset wave`` has turned it into wavefunction.h5.
    """
    folder = path.parent
    return (
        path.name == "WAVECAR"
        and folder.name == "wavefunction"
        and folder.parent.name == "3_electrical_calcs"
        and not (folder / "wavefunction.h5").exists()
    )


def _human_bytes(n_bytes):
    """Human-readable byte size (GB/MB/KB)."""
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0


def find_removable(parent_dir):
    """Return ``(paths, total_bytes)`` for every removable scratch file under
    ``parent_dir`` (searched recursively)."""
    parent = Path(parent_dir)
    paths = []
    total = 0
    for name in REMOVABLE_NAMES:
        for path in parent.rglob(name):
            if path.is_file() and not _still_needed(path):
                try:
                    total += path.stat().st_size
                except OSError:
                    continue
                paths.append(path)
    return paths, total


def preview_cleanup(parent_dir):
    """Report what a cleanup would remove without deleting anything.

    Returns ``(paths, total_bytes)`` so the caller can decide whether to proceed.
    """
    paths, total = find_removable(parent_dir)
    if not paths:
        print(f"No removable scratch files found under {parent_dir}.")
        return paths, total
    # tally by file name so the user sees what is being cleared
    by_name = {}
    for path in paths:
        by_name[path.name] = by_name.get(path.name, 0) + 1
    print(f"\nCleanup preview for {parent_dir}:")
    for name in sorted(by_name):
        print(f"  {name:<12} x {by_name[name]}")
    print(
        f"Total: {len(paths)} file(s), {_human_bytes(total)} reclaimable.\n"
        "(vasprun.xml, OUTCAR, CONTCAR/POSCAR.Opt and FORCE_SETS are kept, and\n"
        "so is a dense band-structure WAVECAR until wavefunction.h5 is built.)"
    )
    return paths, total


def clean_calc_directory(parent_dir, confirmed=False):
    """Delete removable VASP scratch files under ``parent_dir``.

    Always previews first. Only deletes when ``confirmed`` is True - the menu is
    responsible for obtaining that confirmation, since the deletion cannot be
    undone. Returns the number of bytes actually reclaimed.
    """
    paths, total = preview_cleanup(parent_dir)
    if not paths:
        return 0
    if not confirmed:
        print("Not confirmed - nothing deleted.")
        return 0

    reclaimed = 0
    removed = 0
    for path in paths:
        try:
            size = path.stat().st_size
            path.unlink()
            reclaimed += size
            removed += 1
        except OSError as exc:
            print(f"Could not remove {path}: {exc}")
    print(f"Removed {removed} file(s), reclaimed {_human_bytes(reclaimed)}.")
    return reclaimed
