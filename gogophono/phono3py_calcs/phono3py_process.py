"""Anharmonic (phono3py) stage: third-order force constants and what follows.

The harmonic stage (2_phonopy_calcs) already produced everything phono3py needs
for its *second*-order force constants - the same converged POSCAR/POTCAR/ENCUT,
and the force constants themselves - so this stage inherits from that folder
rather than repeating the work. What is genuinely new here is the third-order
set:

    2_phonopy_calcs/FORCE_SETS -> force_constants.hdf5 -> 3_phono3py_calcs/fc2.hdf5
    3_phono3py_calcs/POSCAR-XXXXX                       -> 3_phono3py_calcs/fc3.hdf5

Only the second line is new work. fc2 comes from the harmonic run either way: its
force_constants.hdf5 is reused where it exists and built from its FORCE_SETS where
it does not, so no harmonic displacement set is ever computed twice.

phono3py describes the two supercells separately: ``--dim`` is the (usually
smaller) supercell the pair displacements are built on, and ``--dim-fc2`` the
harmonic one. Setting ``--dim-fc2`` to the supercell the phonopy run actually
used is what makes its force constants transferable, so the harmonic dimensions
are read back out of 2_phonopy_calcs/phonopy_disp.yaml rather than re-entered.
"""

import json
import os
import shutil

from pathlib import Path

import subprocess as sp

from importlib_resources import files

import gogophono.io_menu.hpc_scripts as hpc
import gogophono.tools.vasp_parse as vp
import pandas as pd
from gogophono.phonopy_calcs.phonopy_process import (
    ANALYSIS_SUBDIRS,
    METALLIC_GAP,
    PHON_DIR_NAME,
    PHON3PY_DIR_NAME,
    _analysis_folder,
    _phon_folder,
    _require_postprocess_inputs,
    _run_phonopy_load,
    _submit_or_dry,
    _valid_disp_values,
)

# Cap on how many pair-displacement array tasks run concurrently. An fc3
# displacement set is an order of magnitude larger than a harmonic one (hundreds
# to thousands of supercells), so the throttle matters more here than it does for
# the phonopy stage - without it a single setup would fill the queue on its own.
PHON3_ARRAY_MAX_CONCURRENT = 20

# The harmonic force-constant files a phonopy run leaves behind. The HDF5 form is
# what phono3py reads as fc2.hdf5 without any conversion; the text form is only
# mentioned in diagnostics, as a hint that the HDF5 one is a re-run away.
#
# phonopy's '--writefc --hdf5' writes a COMPACT array - (n_prim, n_super, 3, 3)
# rather than the full (n_super, n_super, 3, 3) - alongside the 'p2s_map' that
# indexes it. phono3py's own reader takes that in its stride (checked against
# phonopy/phono3py 4.4.0: read_fc2_from_hdf5 returns the compact array intact),
# so the copy needs no '--full-fc' and no conversion.
PHONOPY_FC_HDF5 = "force_constants.hdf5"
PHONOPY_FC_TEXT = "FORCE_CONSTANTS"


def _phon3_folder(opt_folder_path):
    """The 3_phono3py_calcs folder that sits alongside the optimisation folder."""
    return Path(Path(opt_folder_path).parent / PHON3PY_DIR_NAME)


def _run_phono3py(cwd, args, action, exe="phono3py"):
    """Run a phono3py command, reporting failures the way phonopy_process does.

    phono3py writes its diagnostics to stdout as well as stderr, so both are
    combined into the error message - otherwise the real reason for a failure (a
    displacement/force count mismatch, an unreadable vasprun.xml) is hidden
    behind the generic message. Returns the CompletedProcess, or None on failure;
    a missing entry point raises FileNotFoundError for the caller to handle.
    """
    try:
        return sp.run(
            [exe, *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except sp.CalledProcessError as e:
        print(f"ERROR: phono3py failed to {action}.")
        print((e.stdout or "") + (e.stderr or ""))
        return None


def _run_phono3py_setup(cwd, args, action):
    """Run a phono3py setup operation, supporting both phono3py v3 and v4.

    In phono3py v4 the setup operations (displacement generation '-d', force
    collection '--cf3'/'--cf2', ...) moved from the 'phono3py' command to a
    dedicated 'phono3py-init' entry point - the same split phonopy made at its
    own v4, which the harmonic stage already handles in
    :func:`gogophono.phonopy_calcs.phonopy_process._run_phonopy_setup`. The v4
    entry point is tried first and the v3 form used when it is not installed.
    Returns the CompletedProcess on success, or None on failure.
    """
    for exe in ("phono3py-init", "phono3py"):
        try:
            return _run_phono3py(cwd, args, action, exe=exe)
        except FileNotFoundError:
            # this entry point isn't installed - try the next one
            continue
    print(
        f"ERROR: could not {action} - neither 'phono3py-init' (v4) nor "
        "'phono3py' (v3) was found. Is phono3py installed / the anaconda module "
        "loaded?"
    )
    return None


# Whether this phono3py's CLI still takes '--sym-fc'. In v3 the flag is how force
# constant symmetrisation is switched on; v4 makes it the default and keeps only
# the negation ('--no-fc-symmetry' / '--no-sym-fc'), rejecting '--sym-fc'
# outright - which would otherwise fail every force-constant build. Seeded from
# the presence of 'phono3py-init' (a v4-only entry point) and corrected from
# phono3py's own error message on first use, mirroring how the harmonic stage
# handles phonopy's removed '--nac'.
_SYM_FC_FLAG_SUPPORTED = None


def _sym_fc_flag_supported():
    """True when this phono3py's CLI still takes '--sym-fc' (i.e. v3)."""
    global _SYM_FC_FLAG_SUPPORTED
    if _SYM_FC_FLAG_SUPPORTED is None:
        _SYM_FC_FLAG_SUPPORTED = not _phono3py_is_v4()
    return _SYM_FC_FLAG_SUPPORTED


def _run_phono3py_fc(phon3_folder_path, action):
    """Build the force constants from the displacement yaml and FORCES_FC3.

    Both versions read phono3py_disp.yaml positionally and write fc3.hdf5 (and
    fc2.hdf5 when it is not already there). They differ only over '--sym-fc', so
    the flag is added on v3 and dropped when phono3py reports it as unrecognised
    - which also corrects a wrong seed guess for every later call.
    """
    global _SYM_FC_FLAG_SUPPORTED

    while True:
        cmd = ["phono3py", "phono3py_disp.yaml"]
        if _sym_fc_flag_supported():
            cmd.append("--sym-fc")

        try:
            result = sp.run(
                cmd,
                cwd=phon3_folder_path,
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            print(
                f"ERROR: could not {action} - the 'phono3py' command was not "
                "found. Is phono3py installed / the anaconda module loaded?"
            )
            return None
        except sp.CalledProcessError as e:
            # phono3py writes its diagnostics to stdout as well as stderr, so
            # combine both - otherwise the real reason for the failure is hidden
            output = (e.stdout or "") + (e.stderr or "")
            # a phono3py that rejects '--sym-fc' is newer than the seed guess
            # made: record that and retry without it (symmetrisation still
            # applies, by default). Only ever steps v3 -> v4, so it cannot loop.
            if "--sym-fc" in cmd and "--sym-fc" in output:
                _SYM_FC_FLAG_SUPPORTED = False
                continue
            print(f"ERROR: phono3py failed to {action}.")
            print(output)
            return None

        return result


def _generate_harmonic_fc2(phon_folder_path, dim):
    """Write force_constants.hdf5 in the harmonic folder from its FORCE_SETS.

    This is what makes "reuse the phonopy force constants" the default rather
    than a step the user has to remember: if the harmonic stage was only taken as
    far as FORCE_SETS, the HDF5 force constants phono3py needs are built here.

    Two command forms are tried, because phonopy split them across its v3 -> v4
    boundary the same way phono3py did:

      both:    ``phonopy-load phonopy_disp.yaml --writefc --hdf5``
      v3 only: ``phonopy -c POSCAR --dim="na nb nc" --writefc --hdf5 --pa=auto``

    v4 moved ``--dim`` off the 'phonopy' command onto 'phonopy-init', so the
    second form only ever succeeds on v3 - it is the fallback for a v3 whose
    phonopy-load cannot rebuild the force constants. ``dim`` is the harmonic
    supercell (from phonopy_disp.yaml); without it the fallback is skipped.
    Returns the force_constants.hdf5 path, or None.
    """
    fc_hdf5 = phon_folder_path / PHONOPY_FC_HDF5

    # phonopy-load rebuilds the force constants from phonopy_disp.yaml +
    # FORCE_SETS, so neither the supercell nor the primitive axis is re-stated
    if _run_phonopy_load(
        phon_folder_path, ["--writefc", "--hdf5"], "write force_constants.hdf5"
    ) is not None and fc_hdf5.exists():
        return fc_hdf5

    if not dim:
        return None

    # v3 fallback: state the cell, supercell and primitive axis explicitly
    print("Retrying with the phonopy v3 force-constant command.")
    args = [
        "-c",
        "POSCAR",
        f"--dim={dim[0]} {dim[1]} {dim[2]}",
        "--writefc",
        "--hdf5",
        "--pa=auto",
    ]
    try:
        result = sp.run(
            ["phonopy", *args],
            cwd=phon_folder_path,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print(
            "ERROR: the 'phonopy' command was not found. Is phonopy installed / "
            "the anaconda module loaded?"
        )
        return None
    except sp.CalledProcessError as e:
        print("ERROR: phonopy failed to write force_constants.hdf5.")
        print((e.stdout or "") + (e.stderr or ""))
        return None

    print(result.stdout)
    return fc_hdf5 if fc_hdf5.exists() else None


def _diagonal_dim(matrix):
    """The [na, nb, nc] multipliers of a diagonal supercell matrix, else None.

    phonopy writes the supercell as a full 3x3 matrix. Only a diagonal one maps
    back onto the ``--dim="na nb nc"`` form this stage passes to phono3py; a
    general matrix (from a non-diagonal phonopy run) has no such shorthand and is
    reported rather than silently mangled into one.
    """
    if matrix is None or len(matrix) != 3:
        return None
    for i, row in enumerate(matrix):
        if len(row) != 3:
            return None
        for j, value in enumerate(row):
            if i != j and value != 0:
                return None
    dim = [int(matrix[i][i]) for i in range(3)]
    return dim if all(n >= 1 for n in dim) else None


def _supercell_dim(yaml_path, key="supercell_matrix"):
    """Read a supercell matrix out of a phonopy/phono3py yaml as [na, nb, nc].

    Returns None when the file is missing, unreadable, lacks the key, or holds a
    non-diagonal matrix (see :func:`_diagonal_dim`).
    """
    # imported lazily, as elsewhere in the phonopy stage: the yaml readers are
    # only reached once a calculation has actually produced a disp yaml
    import yaml

    try:
        with open(yaml_path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return None
    try:
        data = yaml.safe_load(text)
    except Exception:
        # any parse failure (a truncated yaml from an interrupted run, most
        # likely) means there is no supercell to report. This is called to
        # render the menu, so it must degrade to "unknown" rather than raise.
        return None
    if not isinstance(data, dict):
        return None
    return _diagonal_dim(data.get(key))


def harmonic_dim(opt_folder_path):
    """The supercell multipliers the harmonic phonopy run used, or None."""
    return _supercell_dim(_phon_folder(opt_folder_path) / "phonopy_disp.yaml")


def report_harmonic_inheritance(opt_folder_path):
    """Print what 3_phono3py_calcs can take over from the harmonic stage.

    Every later step depends on some part of 2_phonopy_calcs, so this is the one
    place that says which parts are actually there: the VASP inputs the
    displacement setup copies, the supercell its ``--dim-fc2`` has to match, and
    the force constants the fc2 inheritance step copies across. Returns a dict of
    what was found (``{"folder", "dim", "inputs", "fc_hdf5", "fc_text"}``), or
    None when there is no harmonic folder to inherit from at all.
    """
    phon = _phon_folder(opt_folder_path)
    print(f"Harmonic stage folder: {phon}")
    if not phon.is_dir():
        print(
            f"  NOT FOUND - no {PHON_DIR_NAME} folder alongside {opt_folder_path}.\n"
            "  Run the phonopy menu's force generation for this structure first: "
            "the anharmonic stage inherits its structure, VASP inputs and "
            "harmonic force constants from there."
        )
        return None

    # the VASP inputs the displacement step copies forward
    inputs = {
        name: (phon / name).exists()
        for name in ("POSCAR", "POTCAR", "INCAR", "KPOINTS")
    }
    for name, present in inputs.items():
        print(f"  {name:<16} {'found' if present else 'MISSING'}")

    # the supercell --dim-fc2 has to reproduce for an inherited fc2 to be valid
    dim = harmonic_dim(opt_folder_path)
    if dim:
        print(
            f"  harmonic supercell {dim[0]}x{dim[1]}x{dim[2]} "
            "(from phonopy_disp.yaml)"
        )
    elif (phon / "phonopy_disp.yaml").exists():
        print(
            "  harmonic supercell UNREADABLE - phonopy_disp.yaml holds a "
            "non-diagonal supercell matrix, which has no --dim-fc2 equivalent. "
            "fc2 cannot be inherited from it."
        )
    else:
        print(
            "  phonopy_disp.yaml MISSING - create the harmonic displacements "
            "first (Phonopy menu -> Force generation, option 1)."
        )

    # the force constants themselves
    fc_hdf5 = phon / PHONOPY_FC_HDF5
    fc_text = phon / PHONOPY_FC_TEXT
    if fc_hdf5.exists():
        print(f"  {PHONOPY_FC_HDF5:<16} found - can be inherited as fc2.hdf5")
    elif fc_text.exists():
        print(
            f"  {PHONOPY_FC_HDF5:<16} MISSING (only the text {PHONOPY_FC_TEXT} "
            "is present). Re-run Phonopy -> Force generation, option 4 to write "
            "the HDF5 form."
        )
    else:
        print(
            f"  {PHONOPY_FC_HDF5:<16} MISSING - write the harmonic force "
            "constants first (Phonopy menu -> Force generation, option 4)."
        )

    # the Born charges. Their absence is not an error - phono3py just computes
    # without the non-analytical term correction - so say what that means here
    # rather than leaving a silently un-corrected polar material to be spotted
    born = phon / "BORN"
    if born.exists():
        print("  BORN             found - LO-TO splitting (NAC) will be applied")
    else:
        gap_result = vp.get_band_gap_from_dir(opt_folder_path)
        if gap_result is not None and gap_result[0] > METALLIC_GAP:
            print(
                f"  BORN             MISSING - this material has a "
                f"{gap_result[0]:.3f} eV gap, so conductivity would be computed "
                "without LO-TO splitting. Run the BORN / dielectric menu."
            )
        elif gap_result is not None:
            print("  BORN             absent - correct for a metal (no LO-TO)")
        else:
            print("  BORN             absent - no band gap read to judge if needed")

    return {
        "folder": phon,
        "dim": dim,
        "inputs": inputs,
        "fc_hdf5": fc_hdf5 if fc_hdf5.exists() else None,
        "fc_text": fc_text if fc_text.exists() else None,
        "born": born if born.exists() else None,
    }


def _inherit_vasp_inputs(phon_folder_path, phon3_folder_path, disp_values):
    """Copy the harmonic stage's VASP inputs into the anharmonic folder.

    POSCAR and POTCAR carry over unchanged - the two stages describe the same
    unit cell, and re-deriving either would risk a different atom ordering than
    the force constants being inherited alongside them. The INCAR is rebuilt from
    the phonon template at the harmonic run's ENCUT (rather than copied) so the
    supercell-dependent tags set at submission time start from a clean template.
    KPOINTS is re-derived for *this* supercell: the harmonic KPOINTS was already
    divided down by the harmonic multipliers, so it is multiplied back up to the
    unit-cell mesh before being divided by the fc3 multipliers.

    Returns True when POSCAR and POTCAR both made it across (the two the
    displacement step cannot run without).
    """
    for name in ("POSCAR", "POTCAR"):
        source = phon_folder_path / name
        if not source.exists():
            print(f"ERROR: {name} not found in {phon_folder_path}.")
            return False
        shutil.copy(source, phon3_folder_path / name)

    # INCAR: the same static single-point template as the harmonic force runs,
    # at the ENCUT the harmonic stage inherited from the optimisation
    harmonic_incar = phon_folder_path / "INCAR"
    encut = None
    if harmonic_incar.exists():
        encut = vp.parse_incar(harmonic_incar).get("ENCUT")
    if encut is None:
        # no harmonic INCAR to read: fall back to the POTCAR's recommended
        # cutoff, matching what phonopy_setup does in the same situation
        _, encut = vp.get_default_cutoffs_from_potcar(phon3_folder_path / "POTCAR")
        print(
            "WARNING: no ENCUT found in the harmonic INCAR; falling back to the "
            f"POTCAR default ({encut} eV). This has NOT been convergence tested."
        )
    vp.write_incar(phon3_folder_path / "INCAR", encut, "INCAR", "phon")

    # KPOINTS: undo the harmonic supercell division, then apply this one
    harmonic_kpoints = phon_folder_path / "KPOINTS"
    if not harmonic_kpoints.exists():
        print(
            f"NOTE: no KPOINTS in {phon_folder_path} - add one to "
            f"{phon3_folder_path} before submitting force calculations."
        )
        return True
    unit_cell_mesh = vp.parse_k_points(harmonic_kpoints)
    harmonic_multipliers = _supercell_dim(phon_folder_path / "phonopy_disp.yaml")
    if harmonic_multipliers:
        unit_cell_mesh = [k * n for k, n in zip(unit_cell_mesh, harmonic_multipliers)]
    else:
        print(
            "WARNING: the harmonic supercell could not be read, so the harmonic "
            "KPOINTS mesh is being reused as if it were a unit-cell mesh. Check "
            f"{phon3_folder_path / 'KPOINTS'} before submitting."
        )
    # divide down for the (larger) fc3 supercell, never below a single point
    phon3_mesh = [max(1, k // n) for k, n in zip(unit_cell_mesh, disp_values)]
    vp.write_k_points(phon3_folder_path / "KPOINTS", phon3_mesh, "KPOINTS")

    # the Born charges, when the harmonic stage has them. Copied again at
    # conductivity time (see phono3py_kappa_submit) so a BORN produced after this
    # setup is still picked up.
    born = phon_folder_path / "BORN"
    if born.exists():
        shutil.copy(born, phon3_folder_path / "BORN")
        print("Inherited the BORN file - LO-TO splitting (NAC) will be applied.")
    return True


def phono3py_setup(
    disp_values, opt_folder_path, fc2_dim=None, cutoff_pair_distance=None
):
    """Create the pair-displaced supercells the third-order force constants need.

    ``disp_values`` are the ``--dim`` multipliers for the fc3 supercell. Passing
    None - the default route - inherits the supercell the phonopy run used, which
    is the case fc3 supercells are usually chosen at or below: the two orders then
    share one supercell, ``--dim-fc2`` is not needed at all, and the inherited fc2
    matches by construction. A caller that names its own supercell overrules that,
    and a larger one than the harmonic run's is flagged rather than refused.

    ``fc2_dim`` is the harmonic supercell to declare with ``--dim-fc2``; passing
    None reads it from the phonopy run, which is what keeps an inherited fc2
    valid. When it matches the fc3 supercell the flag is omitted entirely.

    ``cutoff_pair_distance`` (A) drops pair displacements whose two atoms sit
    further apart than the cutoff. The displacement count grows steeply with
    supercell size, so this is usually the difference between a feasible and an
    unaffordable set; leaving it None keeps every pair.

    Writes phono3py_disp.yaml and POSCAR-XXXXX into 3_phono3py_calcs.
    """
    phon = _phon_folder(opt_folder_path)
    if not phon.is_dir():
        print(
            f"ERROR: harmonic folder {phon} not found. The anharmonic stage "
            "inherits its inputs from the phonopy stage - run that first."
        )
        return

    # the supercell the phonopy run used: the default for the fc3 displacements
    # and for --dim-fc2 alike
    harmonic = harmonic_dim(opt_folder_path)

    if disp_values is None:
        if harmonic is None:
            print(
                "ERROR: could not read the harmonic supercell from "
                f"{phon / 'phonopy_disp.yaml'}, so there is none to inherit. "
                "Give the fc3 supercell explicitly."
            )
            return
        disp_values = list(harmonic)
        print(
            f"Inheriting the harmonic supercell {disp_values[0]}x{disp_values[1]}"
            f"x{disp_values[2]} for the fc3 displacements."
        )
    if not _valid_disp_values(disp_values, context="fc3 supercell"):
        return

    # the harmonic supercell to declare to phono3py. Read from the phonopy run
    # unless the caller pinned one: an fc2 taken over from that run is only valid
    # on the supercell it was computed on.
    if fc2_dim is None:
        fc2_dim = harmonic
        if fc2_dim is None:
            print(
                "WARNING: could not read the harmonic supercell from "
                f"{phon / 'phonopy_disp.yaml'}. Setting up without --dim-fc2, so "
                "fc2 would have to be computed on the fc3 supercell rather than "
                "inherited from the phonopy run."
            )
    elif not _valid_disp_values(fc2_dim, context="fc2 supercell"):
        return

    # an fc3 supercell is normally at or below the harmonic one - the pair
    # displacement count scales far more steeply with size than the harmonic set
    # does, so a larger one is usually a slip rather than a choice
    if harmonic and any(n > h for n, h in zip(disp_values, harmonic)):
        print(
            f"WARNING: the fc3 supercell {disp_values[0]}x{disp_values[1]}x"
            f"{disp_values[2]} is larger than the harmonic "
            f"{harmonic[0]}x{harmonic[1]}x{harmonic[2]} on at least one axis. "
            "Third-order supercells are normally equal to or smaller than the "
            "harmonic one - check this is what you intended."
        )

    phon3 = _phon3_folder(opt_folder_path)
    os.makedirs(phon3, exist_ok=True)

    if not _inherit_vasp_inputs(phon, phon3, disp_values):
        return

    dim_str = " ".join(str(n) for n in disp_values)
    args = ["-d", f"--dim={dim_str}", "--pa=auto", "-c", "POSCAR"]
    # only declare a separate harmonic supercell when it really is a different
    # one; otherwise phono3py builds both orders on the same supercell
    separate_fc2 = bool(fc2_dim) and list(fc2_dim) != list(disp_values)
    if separate_fc2:
        args.append("--dim-fc2=" + " ".join(str(n) for n in fc2_dim))
    if cutoff_pair_distance:
        args.append(f"--cutoff-pair-distance={cutoff_pair_distance}")

    result = _run_phono3py_setup(phon3, args, "create pair-displaced supercells")
    if result is None:
        return
    # phono3py prints the supercell / displacement summary to stdout
    print(result.stdout)

    disp_files = sorted(
        p for p in phon3.glob("POSCAR-*") if p.name.split("-")[-1].isdigit()
    )
    if not disp_files:
        print("ERROR: phono3py did not produce any pair-displaced supercell files.")
        return
    print(f"Created {len(disp_files)} pair-displaced supercell(s) in {phon3}.")
    if separate_fc2:
        # these exist because --dim-fc2 was declared, but the harmonic forces
        # were already computed in 2_phonopy_calcs - say so, or they read as work
        # still to be done
        print(
            "NOTE: the POSCAR_FC2-XXXXX files alongside them do NOT need to be "
            f"run - the harmonic force constants are inherited from "
            f"{PHON_DIR_NAME} (Force generation, option 4)."
        )
    # next: a VASP single point per pair displacement (option 2), collected into
    # FORCES_FC3 (option 3)


def phono3py_forces_submit(
    opt_folder_path, resources=hpc.JobResources(12, "1-0", 1), dry_run=False
):
    """Submit a static single-point VASP calculation for every pair displacement.

    Mirrors the harmonic force submission: each POSCAR-XXXXX runs once at its
    displaced geometry in its own disp-XXXXX subfolder, driven as a job array by
    the same run_phon_sp.py template (the fc3 displacements follow the same
    POSCAR-<digits> naming, so the template needs no phono3py-specific variant).
    """
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return

    disp_files = sorted(
        p for p in phon3.glob("POSCAR-*") if p.name.split("-")[-1].isdigit()
    )
    if not disp_files:
        print(
            f"ERROR: no pair displacements (POSCAR-XXXXX) in {phon3}. Create "
            "them first (Force generation, option 1)."
        )
        return

    missing = [
        name for name in ("INCAR", "POTCAR", "KPOINTS") if not (phon3 / name).exists()
    ]
    if missing:
        print(
            f"ERROR: missing VASP input(s) {missing} in {phon3}. "
            "Add them before submitting force calculations."
        )
        return

    # force a static single point at the displaced geometry - a relaxation would
    # move the atoms off the displacement the force constants are defined by
    incar_path = phon3 / "INCAR"
    vp.incar_change(incar_path, ["IBRION", "NSW"], [-1, 0])

    # MAGMOM was seeded from the unit cell; rewrite it from a displacement
    # supercell so its entry count matches the supercell's NIONS
    if "MAGMOM" in vp.parse_incar(incar_path):
        _, magmom = vp.check_magnetic(disp_files[0])
        vp.incar_change(incar_path, ["MAGMOM"], [vp.format_magmom(magmom)])

    # size cores/nodes from a displacement supercell rather than the unit cell
    resources = hpc.resolve_resources_for_poscar(resources, disp_files[0])
    vp.incar_change(
        incar_path,
        ["NCORE", "NPAR"],
        [hpc.compute_ncore(resources.cores, resources.nodes), None],
    )

    shutil.copy(Path(python_template_dir / "run_phon_sp.py"), phon3)

    n_disp = len(disp_files)
    sub_job_path = phon3 / "phono3py_forces_VASP.sub"
    script_contents = hpc.write_job_script(
        "run_phon_sp.py",
        "VASP_phon3_sp",
        resources.cores,
        resources.time,
        resources.nodes,
        array_size=n_disp,
        array_throttle=PHON3_ARRAY_MAX_CONCURRENT,
    )
    if script_contents is None:
        # write_job_script already reported the unrecognised scheduler; writing
        # the literal "None" into a .sub and submitting it would be worse
        return
    with open(sub_job_path, "w") as jobscript:
        jobscript.write(script_contents)

    print(
        f"Submitting {n_disp} pair-displacement single-point calculation(s) as a "
        f"job array (max {PHON3_ARRAY_MAX_CONCURRENT} running concurrently)."
    )
    _submit_or_dry(sub_job_path, dry_run)


def phono3py_force_sets(opt_folder_path):
    """Collect the pair-displacement forces into FORCES_FC3.

    Runs ``--cf3 disp-00001/vasprun.xml ...`` in the phono3py folder (on the v4
    'phono3py-init' entry point, or 'phono3py' on v3 - see
    :func:`_run_phono3py_setup`). phono3py reads the displacement dataset from
    phono3py_disp.yaml and the forces from each completed single point. Returns
    the FORCES_FC3 path, or None.
    """
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return None
    if not (phon3 / "phono3py_disp.yaml").exists():
        print(
            f"ERROR: phono3py_disp.yaml not found in {phon3}. Create "
            "pair-displaced supercells first (Force generation, option 1)."
        )
        return None

    disp_dirs = sorted(
        d
        for d in phon3.glob("disp-*")
        if d.is_dir() and d.name.split("-")[-1].isdigit()
    )
    # absolute paths: phono3py runs with cwd=phon3, so a relative path still
    # carrying the '3_phono3py_calcs' prefix would be resolved inside that folder
    # again and reported as missing
    vasprun_files = [
        str((d / "vasprun.xml").resolve())
        for d in disp_dirs
        if (d / "vasprun.xml").exists()
    ]
    if not vasprun_files:
        print(
            f"ERROR: no disp-XXXXX/vasprun.xml files found in {phon3}. Run the "
            "force calculations first (Force generation, option 2)."
        )
        return None

    n_disp = len(
        [p for p in phon3.glob("POSCAR-*") if p.name.split("-")[-1].isdigit()]
    )
    if n_disp and len(vasprun_files) != n_disp:
        print(
            f"WARNING: found {len(vasprun_files)} vasprun.xml file(s) but "
            f"{n_disp} pair displacement(s). Some force calculations may not "
            "have finished - FORCES_FC3 will be incomplete or rejected."
        )

    result = _run_phono3py_setup(
        phon3, ["--cf3", *vasprun_files], "create FORCES_FC3"
    )
    if result is None:
        return None
    print(result.stdout)

    forces_fc3 = phon3 / "FORCES_FC3"
    if not forces_fc3.exists():
        print("ERROR: phono3py did not produce a FORCES_FC3 file.")
        return None
    print(
        f"FORCES_FC3 written to {forces_fc3} "
        f"from {len(vasprun_files)} displacement(s)."
    )
    return forces_fc3


def phono3py_inherit_born(opt_folder_path):
    """Copy the harmonic stage's BORN file into the phono3py folder.

    phono3py applies the non-analytical term correction whenever a BORN file sits
    in its working folder - v4 switches NAC on automatically from the file's
    presence (it removed '--nac' and kept '--nonac'), v3 took '--nac' - so for a
    polar material the LO-TO splitting depends on this file having been copied
    across. Nothing fails without it: phono3py simply computes without NAC and
    returns a different answer, which is why its absence is reported here rather
    than left to be noticed.

    The band gap decides how loudly that is said: Born charges are not defined
    for a metal, so a missing BORN is correct there and only worth a note.
    Returns the copied path, or None when there was nothing to copy.
    """
    phon = _phon_folder(opt_folder_path)
    phon3 = _phon3_folder(opt_folder_path)
    source = phon / "BORN"

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return None

    if source.exists():
        target = phon3 / "BORN"
        shutil.copy(source, target)
        print(
            f"Inherited Born effective charges: {source} -> {target}\n"
            "  LO-TO splitting (NAC) will be applied to the conductivity runs."
        )
        return target

    # no BORN to inherit - whether that matters depends on the material
    gap_result = vp.get_band_gap_from_dir(opt_folder_path)
    if gap_result is None:
        print(
            f"NOTE: no BORN file in {phon}, and the band gap could not be read "
            "to judge whether one is needed. Conductivity runs will be computed "
            "without LO-TO splitting."
        )
    elif gap_result[0] <= METALLIC_GAP:
        print(
            f"No BORN file in {phon} - correct for a metal (gap "
            f"{gap_result[0]:.3f} eV): Born charges are not defined and there is "
            "no LO-TO splitting to correct for."
        )
    else:
        print(
            f"*** WARNING: no BORN file in {phon}, but this material has a "
            f"{gap_result[0]:.3f} eV gap. ***\n"
            "    Conductivity will be computed WITHOUT the non-analytical term "
            "correction, so the optical branches near Gamma - and the lattice "
            "thermal conductivity that depends on them - will be wrong for a "
            "polar material.\n"
            "    Run the BORN / dielectric menu first, then repeat this step."
        )
    return None


def phono3py_inherit_fc2(opt_folder_path):
    """Put the phonopy stage's harmonic force constants in place as fc2.hdf5.

    Reusing them is the default route to fc2 - the harmonic data is already in
    2_phonopy_calcs, so nothing here recomputes it from a fresh displacement set.
    phono3py reads an fc2.hdf5 in its working folder in place of FORCES_FC2.

    The phonopy stage may only have been taken as far as FORCE_SETS, so
    force_constants.hdf5 is built there when it is missing (see
    :func:`_generate_harmonic_fc2`) rather than sending the user back to the
    phonopy menu. It is only valid on the supercell phono3py expects, so the
    harmonic supercell (phonopy_disp.yaml) is checked against the one recorded at
    setup time (phono3py_disp.yaml's phonon_supercell_matrix, or its
    supercell_matrix when no separate --dim-fc2 was given) before anything is
    built. Returns the fc2.hdf5 path, or None.
    """
    phon = _phon_folder(opt_folder_path)
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return None

    # the supercell phono3py will expect fc2 on: the separate harmonic one when
    # --dim-fc2 was declared at setup, otherwise the fc3 supercell itself. This is
    # checked before anything is built, so a setup pointed at the wrong supercell
    # fails immediately instead of after generating force constants it cannot use.
    disp_yaml = phon3 / "phono3py_disp.yaml"
    expected = _supercell_dim(
        disp_yaml, "phonon_supercell_matrix"
    ) or _supercell_dim(disp_yaml)
    found = harmonic_dim(opt_folder_path)
    if expected and found and list(expected) != list(found):
        print(
            "ERROR: supercell mismatch. The harmonic force constants are for a "
            f"{found[0]}x{found[1]}x{found[2]} supercell, but this phono3py setup "
            f"expects fc2 on {expected[0]}x{expected[1]}x{expected[2]}.\n"
            "       Re-run the displacement setup (Force generation, option 1) so "
            "its --dim-fc2 matches the phonopy run, or recompute the harmonic "
            "stage at the expected size."
        )
        return None
    if not expected or not found:
        print(
            "WARNING: could not confirm the fc2 supercell from the displacement "
            "yaml files. phono3py will reject the fc2.hdf5 if it does not match."
        )

    # build the harmonic force constants if the phonopy stage stopped at
    # FORCE_SETS, so reusing them is the default rather than a step to remember
    source = phon / PHONOPY_FC_HDF5
    if not source.exists():
        print(
            f"No {PHONOPY_FC_HDF5} in {phon} - building it from the harmonic "
            "FORCE_SETS."
        )
        if not _require_postprocess_inputs(phon):
            return None
        source = _generate_harmonic_fc2(phon, found)
        if source is None:
            print(
                f"ERROR: could not build {PHONOPY_FC_HDF5} in {phon}. Write the "
                "harmonic force constants from the Phonopy menu (Force "
                "generation, option 4) and try again."
            )
            return None

    target = phon3 / "fc2.hdf5"
    shutil.copy(source, target)
    print(f"Inherited harmonic force constants: {source} -> {target}")
    return target


def phono3py_force_constants(opt_folder_path):
    """Build fc3.hdf5 from FORCES_FC3, reusing the inherited fc2.hdf5.

    Reads phono3py_disp.yaml and FORCES_FC3 in the phono3py folder, symmetrising
    the force constants (explicitly with '--sym-fc' on v3, by default on v4 -
    see :func:`_run_phono3py_fc`). fc2.hdf5 is expected to already be there from
    :func:`phono3py_inherit_fc2`; without it phono3py would fall back to building
    fc2 from FORCES_FC2, which this workflow deliberately does not compute.
    Returns the ``(fc3.hdf5, fc2.hdf5)`` paths, or None on failure.
    """
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return None
    if not (phon3 / "FORCES_FC3").exists():
        print(
            f"ERROR: FORCES_FC3 not found in {phon3}. Create the force sets "
            "first (Force generation, option 3)."
        )
        return None

    fc2_path = phon3 / "fc2.hdf5"
    if not fc2_path.exists():
        print(
            f"ERROR: fc2.hdf5 not found in {phon3}. Inherit the harmonic force "
            f"constants from {PHON_DIR_NAME} first (Force generation, option 4) - "
            "this workflow does not compute a separate harmonic displacement set."
        )
        return None

    result = _run_phono3py_fc(phon3, "write fc3.hdf5")
    if result is None:
        return None
    print(result.stdout)

    fc3_path = phon3 / "fc3.hdf5"
    if not fc3_path.exists():
        print("ERROR: phono3py did not produce fc3.hdf5.")
        return None
    print(
        f"Third-order force constants written to {fc3_path} "
        f"(fc2 inherited from {fc2_path})."
    )
    return fc3_path, fc2_path


# ---------------------------------------------------------------------------
# Lattice thermal conductivity
#
# Every mesh reads the same fc2.hdf5 / fc3.hdf5, so a q-point convergence sweep
# costs no further VASP time - the displacement single points are already spent.
# That is what makes sweeping the mesh the standard convergence check rather than
# an optional extra.
# ---------------------------------------------------------------------------

# Cap on concurrent conductivity array tasks. Lower than the displacement cap:
# a dense mesh is memory-hungry (an LBTE collision matrix especially so), and a
# sweep runs its densest meshes at the same time as its cheapest ones.
KAPPA_ARRAY_MAX_CONCURRENT = 8

# How each transport treatment is asked for on the command line.
#   rta    - single-mode relaxation time approximation; the usual first answer
#   lbte   - direct solution of the linearised BTE (Chaput); far more expensive
#            in time and memory, so converge the mesh under RTA first
#   wigner - adds the coherence (off-diagonal) term to the particle-like one,
#            which matters for complex or strongly anharmonic crystals
TRANSPORT_MODES = ("rta", "lbte", "wigner")

TRANSPORT_NAMES = {
    "rta": "BTE-RTA",
    "lbte": "direct LBTE (Chaput)",
    "wigner": "Wigner transport equation (coherences)",
}

# The Wigner solver moved out of phono3py at v4: '--wigner' was removed and the
# solver is now the separate 'phono3py-wte' plugin, selected with '--tt wte'.
PHONO3PY_WTE_URL = "https://github.com/MSimoncelli/phono3py-wte"


def _phono3py_is_v4():
    """True when this install has the v4-only 'phono3py-init' entry point."""
    return shutil.which("phono3py-init") is not None


def _kappa_filename(mesh):
    """phono3py's output name for a mesh, e.g. (11, 11, 11) -> kappa-m111111.hdf5.

    phono3py builds the suffix as '-m%d%d%d' from the three mesh numbers, so each
    mesh writes its own file and a sweep does not overwrite itself.
    """
    return "kappa-m%d%d%d.hdf5" % tuple(mesh)


def _transport_args(mode):
    """Command-line flags for a transport treatment, or None if unknown.

    Wigner is version-dependent: v3 took '--wigner' alongside '--br', while v4
    removed it in favour of the phono3py-wte plugin selected by '--tt wte'. The
    flags are chosen from the phono3py on PATH.
    """
    if mode == "rta":
        return ["--br"]
    if mode == "lbte":
        return ["--lbte"]
    if mode == "wigner":
        if _phono3py_is_v4():
            print(
                "NOTE: on phono3py v4 the Wigner solver is the separate "
                f"'phono3py-wte' plugin ({PHONO3PY_WTE_URL}), selected with "
                "'--tt wte'. Install it in the environment the job runs in, or "
                "the run will fail with an unknown transport type."
            )
            return ["--br", "--tt", "wte"]
        return ["--br", "--wigner"]
    print(
        f"ERROR: unknown transport mode {mode!r}; expected one of "
        f"{TRANSPORT_MODES}."
    )
    return None


def _kappa_command_forms(phon3_folder_path):
    """The phono3py invocations to try for a conductivity run, in order.

    The primary form reads phono3py_disp.yaml positionally, which both versions
    accept. The fallback states the cell and supercell explicitly for a v3 that
    will not take the yaml on its own; it needs the supercell, so it is omitted
    when that cannot be read. Returns ``(primary, fallback_or_None)``.
    """
    primary = ["phono3py", "phono3py_disp.yaml"]
    dim = _supercell_dim(phon3_folder_path / "phono3py_disp.yaml")
    if dim is None:
        return primary, None
    fallback = [
        "phono3py",
        "--fc3",
        "--fc2",
        "-c",
        "POSCAR",
        f"--dim={dim[0]} {dim[1]} {dim[2]}",
    ]
    return primary, fallback


def phono3py_kappa_submit(
    opt_folder_path,
    meshes,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
    mode="rta",
):
    """Submit lattice thermal conductivity runs for one or more q-point meshes.

    ``meshes`` is a list of ``[na, nb, nc]`` triples. Passing several is the
    q-point convergence sweep: each mesh reads the same force constants and
    writes its own kappa-mNNN.hdf5, which :func:`phono3py_kappa_collect` then
    reads back as a kappa-vs-mesh curve. Passing one is a single production run.

    ``mode`` selects the transport treatment (see :data:`TRANSPORT_MODES`). The
    meshes are independent, so they are submitted as a job array.
    """
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return

    if not meshes:
        print("ERROR: no q-point meshes given.")
        return
    for mesh in meshes:
        if not _valid_disp_values(mesh, context="q-point mesh"):
            return

    mode_args = _transport_args(mode)
    if mode_args is None:
        return

    # the force constants are what every mesh reads; without them there is
    # nothing to do and the job would fail once per array task
    missing = [
        name for name in ("fc2.hdf5", "fc3.hdf5") if not (phon3 / name).exists()
    ]
    if missing:
        print(
            f"ERROR: missing force constants {missing} in {phon3}.\n"
            "       Build fc2.hdf5 from the harmonic force constants and "
            "fc3.hdf5 from FORCES_FC3 first (Force generation, options 4 and 5)."
        )
        return

    # refresh the Born charges from the harmonic stage before submitting. NAC is
    # switched on by the BORN file simply being in the folder, and the harmonic
    # stage may well have produced one after these displacements were set up, so
    # this is the last point at which it can still be picked up.
    phono3py_inherit_born(opt_folder_path)

    primary, fallback = _kappa_command_forms(phon3)
    config = {
        "meshes": [list(mesh) for mesh in meshes],
        "mode_args": mode_args,
        "primary": primary,
    }
    if fallback:
        config["fallback"] = fallback
    with open(phon3 / "kappa_job.json", "w") as handle:
        json.dump(config, handle, indent=2)

    shutil.copy(Path(python_template_dir / "run_phon3_kappa.py"), phon3)

    n_mesh = len(meshes)
    sub_job_path = phon3 / "phono3py_kappa.sub"
    script_contents = hpc.write_job_script(
        "run_phon3_kappa.py",
        f"phon3_{mode}",
        resources.cores,
        resources.time,
        resources.nodes,
        array_size=n_mesh,
        array_throttle=KAPPA_ARRAY_MAX_CONCURRENT,
    )
    if script_contents is None:
        return
    with open(sub_job_path, "w") as jobscript:
        jobscript.write(script_contents)

    mesh_list = ", ".join("x".join(str(n) for n in m) for m in meshes)
    print(
        f"Submitting {n_mesh} {TRANSPORT_NAMES[mode]} calculation(s) as a job "
        f"array (max {KAPPA_ARRAY_MAX_CONCURRENT} running concurrently).\n"
        f"  meshes: {mesh_list}"
    )
    _submit_or_dry(sub_job_path, dry_run)


def _read_kappa_file(path, temperature):
    """Read one kappa-mNNN.hdf5 at the temperature nearest ``temperature``.

    Returns a dict of the mesh, the temperature actually used and the six kappa
    components, plus any additional 'kappa_*' tensors the file carries - a Wigner
    run adds the particle-like and coherence terms under their own names, so they
    are picked up as found rather than assumed. None on failure.
    """
    import h5py
    import numpy as np

    try:
        with h5py.File(path, "r") as handle:
            if "kappa" not in handle or "temperature" not in handle:
                print(
                    f"WARNING: {path.name} has no kappa/temperature data - skipped."
                )
                return None
            temps = np.array(handle["temperature"][:], dtype=float)
            kappa = np.array(handle["kappa"][:], dtype=float)
            mesh = [int(n) for n in handle["mesh"][:]] if "mesh" in handle else None
            # the coherence terms a Wigner run adds, whatever they are called
            extras = {
                key: np.array(handle[key][:], dtype=float)
                for key in handle
                if key.startswith("kappa_") and key != "kappa_unit_conversion"
            }
    except (OSError, KeyError, ValueError) as e:
        print(f"WARNING: could not read {path.name} ({e}) - skipped.")
        return None

    if temps.size == 0 or kappa.ndim != 2:
        print(f"WARNING: {path.name} holds no usable kappa - skipped.")
        return None

    index = int(np.argmin(np.abs(temps - temperature)))
    row = {
        "file": path.name,
        "mesh": mesh,
        "temperature_K": float(temps[index]),
        "kappa": kappa[index],
    }
    for key, values in extras.items():
        # same temperature axis, same six-component layout where it applies
        if values.ndim == 2 and values.shape[0] == temps.size:
            row[key] = values[index]
    return row


def phono3py_kappa_collect(opt_folder_path, temperature=300.0):
    """Collect every kappa-mNNN.hdf5 into a kappa-vs-mesh convergence table.

    This is the q-point convergence check: each file is one mesh, read at the
    temperature nearest ``temperature``, ordered by q-point count so the trend is
    readable. The reported change is against the previous (coarser) mesh, which
    is the number to judge convergence on - a few percent between successive
    meshes is the usual target.

    kappa is stored as the six independent tensor components in phono3py's order
    (xx, yy, zz, yz, xz, xy); the isotropic average quoted here is the trace/3.
    Writes kappa_convergence.csv and .pdf into analysis/lattice_thermal, and
    returns the csv path (or None).
    """
    phon3 = _phon3_folder(opt_folder_path)
    if not phon3.is_dir():
        print(f"ERROR: phono3py folder {phon3} not found.")
        return None

    kappa_files = sorted(phon3.glob("kappa-m*.hdf5"))
    if not kappa_files:
        print(
            f"ERROR: no kappa-m*.hdf5 files in {phon3}. Run a conductivity "
            "calculation first (Thermal conductivity menu)."
        )
        return None

    rows = [
        row
        for row in (_read_kappa_file(p, temperature) for p in kappa_files)
        if row is not None
    ]
    if not rows:
        print("ERROR: none of the kappa files could be read.")
        return None

    import numpy as np

    records = []
    for row in rows:
        mesh = row["mesh"]
        kappa = row["kappa"]
        record = {
            "mesh": "x".join(str(n) for n in mesh) if mesh else row["file"],
            "q_points": int(np.prod(mesh)) if mesh else 0,
            "temperature_K": row["temperature_K"],
            "kappa_xx": float(kappa[0]),
            "kappa_yy": float(kappa[1]),
            "kappa_zz": float(kappa[2]),
            # trace/3: the isotropic average, which is what a convergence check
            # is normally judged on even for anisotropic cells
            "kappa_avg": float(np.mean(kappa[:3])),
        }
        for key in row:
            if key.startswith("kappa_") and key != "kappa":
                record[f"{key}_avg"] = float(np.mean(row[key][:3]))
        records.append(record)

    # order by q-point count so the change column compares each mesh with the
    # next coarsest one rather than with whatever sorted alphabetically
    records.sort(key=lambda r: (r["q_points"], r["mesh"]))
    previous = None
    for record in records:
        if previous is None or previous == 0:
            record["change_pct"] = float("nan")
        else:
            record["change_pct"] = 100.0 * (record["kappa_avg"] - previous) / previous
        previous = record["kappa_avg"]

    analysis_dir = _analysis_folder(
        opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME]
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    csv_path = analysis_dir / "kappa_convergence.csv"
    df.to_csv(csv_path, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["q_points"], df["kappa_avg"], "o-", color="C0")
    for _, r in df.iterrows():
        ax.annotate(
            r["mesh"],
            (r["q_points"], r["kappa_avg"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )
    ax.set_xlabel("q-points in the sampling mesh (na x nb x nc)")
    ax.set_ylabel("kappa_lattice (W/m/K), trace/3")
    ax.set_title(
        f"q-point convergence at {records[0]['temperature_K']:.0f} K: "
        f"{Path(opt_folder_path).parent.name}"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf_path = analysis_dir / "kappa_convergence.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\nq-point convergence at {records[0]['temperature_K']:.0f} K:")
    print(f"  {'mesh':<12}{'q-points':>10}{'kappa_avg':>12}{'change':>11}")
    for record in records:
        change = record["change_pct"]
        # NaN on the coarsest mesh, which has nothing to be compared against
        change_str = "-" if change != change else f"{change:+.2f}%"
        print(
            f"  {record['mesh']:<12}{record['q_points']:>10}"
            f"{record['kappa_avg']:>12.3f}{change_str:>11}"
        )
    if len(records) < 2:
        print(
            "\nOnly one mesh present - run at least two more to see a trend "
            "(the sweep needs no further VASP work)."
        )
    print(f"\nWritten to {csv_path} and {pdf_path}.")
    return csv_path


def phono3py_kaccum(opt_folder_path, mesh=None, versus_mfp=False):
    """Run phono3py-kaccum for a mesh and save its cumulative-kappa output.

    Cumulative kappa against frequency (or mean free path with ``versus_mfp``) is
    the sharper half of the convergence check: kappa is carried by low-frequency,
    long-mean-free-path modes that live near Gamma, which is exactly what a coarse
    mesh under-samples. A stepped or still-climbing low-frequency tail means the
    mesh is too coarse even when the total looks settled.

    ``mesh`` selects which kappa file to read; the densest available is used when
    it is None. The raw column output is saved verbatim rather than parsed into a
    tidy CSV - the column layout depends on the flags and phono3py version, so it
    is left as phono3py wrote it. Returns the saved path, or None.
    """
    phon3 = _phon3_folder(opt_folder_path)
    if not phon3.is_dir():
        print(f"ERROR: phono3py folder {phon3} not found.")
        return None

    if mesh is not None:
        if not _valid_disp_values(mesh, context="q-point mesh"):
            return None
        kappa_file = phon3 / _kappa_filename(mesh)
        if not kappa_file.exists():
            print(f"ERROR: {kappa_file} not found - run that mesh first.")
            return None
    else:
        candidates = sorted(phon3.glob("kappa-m*.hdf5"))
        if not candidates:
            print(
                f"ERROR: no kappa-m*.hdf5 files in {phon3}. Run a conductivity "
                "calculation first."
            )
            return None
        # the file name encodes the mesh, so the longest digit string is the
        # densest mesh - the one worth inspecting
        kappa_file = max(candidates, key=lambda p: len(p.stem))

    args = ["phono3py_disp.yaml", kappa_file.name]
    if versus_mfp:
        args.append("--mfp")

    try:
        result = sp.run(
            ["phono3py-kaccum", *args],
            cwd=phon3,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print(
            "ERROR: the 'phono3py-kaccum' command was not found. Is phono3py "
            "installed / the anaconda module loaded?"
        )
        return None
    except sp.CalledProcessError as e:
        print("ERROR: phono3py-kaccum failed.")
        print((e.stdout or "") + (e.stderr or ""))
        return None

    analysis_dir = _analysis_folder(
        opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME]
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)
    axis = "mfp" if versus_mfp else "frequency"
    out_path = analysis_dir / f"kaccum_{axis}_{kappa_file.stem}.dat"
    out_path.write_text(result.stdout, encoding="utf-8")
    print(f"Cumulative kappa vs {axis} for {kappa_file.name} written to {out_path}.")
    return out_path
