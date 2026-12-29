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
import re
import shutil

from pathlib import Path

import subprocess as sp

from importlib_resources import files

import gogophono.io_menu.hpc_scripts as hpc
from gogophono.io_menu.output import wrap
import gogophono.tools.vasp_parse as vp
from gogophono.tools import symmetry
from gogophono.tools import tensor_frames
import pandas as pd
from gogophono.phonopy_calcs.phonopy_process import (
    ANALYSIS_SUBDIRS,
    PHON_DIR_NAME,
    PHON3PY_DIR_NAME,
    _analysis_folder,
    _format_q,
    describe_imaginary_extent,
    _phon_folder,
    _require_postprocess_inputs,
    _run_phonopy_load,
    _QUERY_QUEUE,
    _submit_array_jobs,
    _submit_or_dry,
    FORCE_RUN_DRIVER,
    prepare_force_inputs,
    resubmit_force_runs,
    _valid_disp_values,
    displacement_files,
    assess_stability,
    born_ok,
    born_problem,
    born_status,
    born_unreadable,
    harmonic_stability,
    print_stability_report,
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
    """Build fc3.hdf5 from the displacement yaml and FORCES_FC3, keeping fc2.hdf5.

    The inherited fc2.hdf5 must be READ, not rebuilt: the workflow never computes
    a harmonic displacement set here, and on the plain 'phono3py' command of v3
    an fc2 is only read when '--fc2' asks for it - otherwise it is recomputed
    from FORCES_FC3 and the inherited file overwritten (or, with a separate
    --dim-fc2, the run fails looking for FORCES_FC2).

    The load form is used first (see :func:`_phono3py_post_command`: plain
    'phono3py' on v4, 'phono3py-load' before): it reads fc2.hdf5 / fc3.hdf5 when
    present, builds what is missing from the forces, and symmetrises by default.
    Installs without it fall back to ``phono3py phono3py_disp.yaml --fc2``,
    with '--sym-fc' added on v3 and dropped when phono3py reports it as
    unrecognised - which also corrects a wrong seed guess for every later call.
    v4 gets no fallback: its plain 'phono3py' already IS the load form, and it
    rejects '--fc2'.
    The caller removes any stale fc3.hdf5 first, so its appearance is the test of
    success - also when phono3py exits non-zero AFTER writing it (it writes
    phono3py.yaml last, and a failure there leaves a complete fc3.hdf5).
    """
    fc3_path = Path(phon3_folder_path) / "fc3.hdf5"
    load = _phono3py_post_command()
    v4 = load == "phono3py"
    try:
        result = sp.run(
            [load, "phono3py_disp.yaml"],
            cwd=phon3_folder_path,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        # an install that predates phono3py-load: use the explicit form below
        result = None
    except sp.CalledProcessError as e:
        output = (e.stdout or "") + (e.stderr or "")
        if _fc3_complete(fc3_path):
            print(
                f"WARNING: '{load} phono3py_disp.yaml' wrote a complete fc3.hdf5 "
                "but then exited with an error - the force constants are "
                "usable. phono3py's error:\n  " + _last_line(output)
            )
            if "Read-only file system" in output:
                print(
                    f"  Some file in {phon3_folder_path} cannot be written (often "
                    "a leftover phono3py.yaml). Check it with 'ls -l' there."
                )
            return sp.CompletedProcess(e.cmd, e.returncode, e.stdout, e.stderr)
        if v4:
            print(f"ERROR: phono3py failed to {action}.")
            print(output)
            return None
        print(
            f"WARNING: '{load} phono3py_disp.yaml' failed to {action}; retrying "
            "with the 'phono3py --fc2' form."
        )
        print(output)
        result = None
    if result is not None:
        if fc3_path.exists():
            return result
        if v4:
            print(f"ERROR: '{load} phono3py_disp.yaml' finished without writing fc3.hdf5.")
            print((result.stdout or "") + (result.stderr or ""))
            return None
        print(
            f"NOTE: '{load} phono3py_disp.yaml' finished without writing "
            "fc3.hdf5; retrying with the 'phono3py --fc2' form."
        )
    return _run_phono3py_fc_legacy(phon3_folder_path, action)


def _fc3_complete(fc3_path):
    """True when fc3_path is a readable HDF5 file holding the 'fc3' dataset.

    Used when phono3py exits non-zero, to tell an fc3.hdf5 it finished writing
    (the failure came later) from one cut off part-way.
    """
    try:
        import h5py

        with h5py.File(fc3_path, "r") as handle:
            return "fc3" in handle
    except Exception:
        # missing, truncated, not HDF5, or no h5py to check with
        return False


def _last_line(text):
    """The last non-blank line of a command's output (a traceback's message)."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else "(no output)"


def _run_phono3py_fc_legacy(phon3_folder_path, action):
    """The pre-phono3py-load fc build: ``phono3py phono3py_disp.yaml --fc2``."""
    global _SYM_FC_FLAG_SUPPORTED

    while True:
        # --fc2 reads the inherited fc2.hdf5 instead of rebuilding it
        cmd = ["phono3py", "phono3py_disp.yaml", "--fc2"]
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
        *symmetry.phonopy_cell_args(phon_folder_path / "POSCAR"),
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
    status, gap = born_status(opt_folder_path)
    if born_unreadable(born):
        print(
            f"  BORN             UNREADABLE ({born_problem(born)}) - build it "
            "again from the dielectric run"
        )
    elif status == "present":
        print("  BORN             found - LO-TO splitting (NAC) will be applied")
    elif status == "missing":
        print(
            f"  BORN             MISSING - this material has a {gap:.3f} eV gap, "
            "so the conductivity runs will refuse to start without it. Run the "
            "BORN / dielectric menu."
        )
    elif status == "metal":
        print("  BORN             absent - correct for a metal (no LO-TO)")
    else:
        print("  BORN             absent - no band gap read to judge if needed")

    # imaginary harmonic modes: phono3py drops them from kappa, so an unstable
    # structure gives a kappa that is incomplete and slow to converge in mesh
    stability = harmonic_stability(opt_folder_path)
    if stability is None:
        print("  stability        not checked (needs FORCE_SETS)")
    elif stability["n_imaginary"] == 0:
        print(
            "  stability        no imaginary modes "
            f"(min {stability['min_freq']:.3f} THz)"
        )
    else:
        label, _ = assess_stability(stability)
        print(
            f"  stability        UNSTABLE - {describe_imaginary_extent(stability)}, "
            f"min {stability['min_freq']:.3f} THz"
            + (
                f" at q = {_format_q(stability['min_qpoint'])}"
                if stability.get("min_qpoint")
                else ""
            )
            + f" ({label}; run the stability check for details)"
        )

    return {
        "folder": phon,
        "dim": dim,
        "inputs": inputs,
        "fc_hdf5": fc_hdf5 if fc_hdf5.exists() else None,
        "fc_text": fc_text if fc_text.exists() else None,
        "born": born if born_ok(born) else None,
        "stability": stability,
    }


def _unit_cell_kpoints(opt_folder_path, phon_folder_path, phon3_folder_path):
    """The converged unit-cell k-mesh to divide down for the fc3 supercell.

    The optimisation's KPOINTS is the converged unit-cell mesh itself, so it is
    used whenever it exists - the same source the harmonic stage divided down,
    which keeps the two supercells sampled consistently. Rebuilding it from the
    harmonic KPOINTS (multiplying back up by the harmonic supercell) is only the
    fallback for a run with no optimisation: that round trip is lossy, since the
    harmonic division truncated (9/2 -> 4 -> 8) and clamped to at least one
    point (3/4 -> 1 -> 4). Returns the mesh, or None when there is none at all.
    """
    if opt_folder_path is not None:
        opt_kpoints = Path(opt_folder_path) / "KPOINTS"
        if opt_kpoints.exists():
            return vp.parse_k_points(opt_kpoints)

    harmonic_kpoints = phon_folder_path / "KPOINTS"
    if not harmonic_kpoints.exists():
        return None
    unit_cell_mesh = vp.parse_k_points(harmonic_kpoints)
    harmonic_multipliers = _supercell_dim(phon_folder_path / "phonopy_disp.yaml")
    if harmonic_multipliers:
        print(
            "NOTE: no optimisation KPOINTS to inherit - rebuilding the unit-cell "
            "mesh from the harmonic one. Check "
            f"{phon3_folder_path / 'KPOINTS'} before submitting."
        )
        return [k * n for k, n in zip(unit_cell_mesh, harmonic_multipliers)]
    print(
        "WARNING: the harmonic supercell could not be read, so the harmonic "
        "KPOINTS mesh is being reused as if it were a unit-cell mesh. Check "
        f"{phon3_folder_path / 'KPOINTS'} before submitting."
    )
    return unit_cell_mesh


def _inherit_vasp_inputs(
    phon_folder_path, phon3_folder_path, disp_values, opt_folder_path=None
):
    """Copy the harmonic stage's VASP inputs into the anharmonic folder.

    POSCAR and POTCAR carry over unchanged - the two stages describe the same
    unit cell, and re-deriving either would risk a different atom ordering than
    the force constants being inherited alongside them. The INCAR is rebuilt from
    the phonon template at the harmonic run's ENCUT (rather than copied) so the
    supercell-dependent tags set at submission time start from a clean template.
    KPOINTS is derived for *this* supercell from the converged unit-cell mesh
    (see :func:`_unit_cell_kpoints`), divided by the fc3 multipliers the same way
    the harmonic stage divides by its own.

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

    # KPOINTS: the converged unit-cell mesh, divided down for this supercell
    unit_cell_mesh = _unit_cell_kpoints(
        opt_folder_path, phon_folder_path, phon3_folder_path
    )
    if unit_cell_mesh is None:
        print(
            f"NOTE: no KPOINTS in the optimisation or {phon_folder_path} - add "
            f"one to {phon3_folder_path} before submitting force calculations."
        )
    else:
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


# Where the harmonic stability verdict is recorded at setup time, so the
# convergence step can explain a noisy kappa-vs-mesh curve without rerunning it.
STABILITY_RECORD = "harmonic_stability.json"


def check_harmonic_stability(opt_folder_path, allow_unstable=False):
    """Gate the anharmonic stage on the harmonic spectrum having no imaginary modes.

    phono3py leaves imaginary modes out of the conductivity sum altogether, so
    for an unstable structure kappa is missing part of its phase space and the
    mesh convergence is erratic - the cubic SrTiO3 reference run (imaginary down
    to -2.8 THz) wanders by 4-6% between successive meshes even at 28x28x28.
    The pair-displacement set is the expensive part of this stage, so this is
    checked before any of it is created.

    Returns ``(go_ahead, stability)``. ``go_ahead`` is True when the structure is
    stable, when the check could not be made (no FORCE_SETS yet - reported, not
    fatal), or when ``allow_unstable`` is set (e.g. a high-symmetry phase studied
    deliberately); False otherwise. ``stability`` is the
    :func:`harmonic_stability` dict, or None when there was no check.
    """
    stability = harmonic_stability(opt_folder_path)
    if stability is None:
        print(
            "NOTE: the harmonic spectrum could not be checked for imaginary modes "
            f"(no FORCE_SETS in {_phon_folder(opt_folder_path)} yet). Run the "
            "phonopy stability check before trusting the conductivity."
        )
        return True, None

    if stability["n_imaginary"] == 0:
        print(
            "Harmonic spectrum: no imaginary modes (minimum "
            f"{stability['min_freq']:.3f} THz on a "
            f"{'x'.join(str(n) for n in stability['mesh'])} mesh)."
        )
        return True, stability

    print("Harmonic spectrum:")
    print_stability_report(stability, indent="    ")
    print()
    print(wrap(
        "phono3py drops imaginary modes from kappa, so the result is "
        "incomplete and its mesh convergence erratic. Usually the structure "
        "should be followed down the soft mode to its stable phase first.",
        "    ",
    ))
    if allow_unstable:
        print("    Continuing anyway, as requested.")
        return True, stability
    print("    Not continuing. Pass allow_unstable to override.")
    return False, stability


# Default for phono3py_setup's stability_result: "nobody has checked yet". Kept
# distinct from None, which a caller passes to say it checked and the spectrum
# could not be read (no FORCE_SETS) - that must not trigger a second check.
_NOT_CHECKED = object()


def phono3py_setup(
    disp_values,
    opt_folder_path,
    fc2_dim=None,
    cutoff_pair_distance=None,
    allow_unstable=False,
    stability_result=_NOT_CHECKED,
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

    The harmonic spectrum is checked for imaginary modes first (see
    :func:`check_harmonic_stability`); an unstable structure is refused unless
    ``allow_unstable`` is set. A caller that has already run that check (the
    batch stage, which sorts structures on the answer, and the menu, which asks
    before any other question) passes its result as ``stability_result`` - None
    included, meaning "could not be checked" - so the phonon mesh is not
    computed, nor the verdict printed, twice.

    Writes phono3py_disp.yaml and POSCAR-XXXXX into 3_phono3py_calcs. Returns
    True on success, False on any failure or refusal.
    """
    phon = _phon_folder(opt_folder_path)
    if not phon.is_dir():
        print(
            f"ERROR: harmonic folder {phon} not found. The anharmonic stage "
            "inherits its inputs from the phonopy stage - run that first."
        )
        return False

    if stability_result is not _NOT_CHECKED:
        stability = stability_result
        if stability and stability["n_imaginary"] > 0 and not allow_unstable:
            print("Not continuing: the harmonic spectrum has imaginary modes.")
            return False
    else:
        go_ahead, stability = check_harmonic_stability(
            opt_folder_path, allow_unstable
        )
        if not go_ahead:
            return False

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
            return False
        disp_values = list(harmonic)
        print(
            f"Inheriting the harmonic supercell {disp_values[0]}x{disp_values[1]}"
            f"x{disp_values[2]} for the fc3 displacements."
        )
    if not _valid_disp_values(disp_values, context="fc3 supercell"):
        return False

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
        return False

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

    if not _inherit_vasp_inputs(phon, phon3, disp_values, opt_folder_path):
        return False

    dim_str = " ".join(str(n) for n in disp_values)
    # --pa=auto, or the magnetic primitive matrix and moments for an
    # antiferromagnet (see symmetry.phonopy_cell_args)
    args = [
        "-d", f"--dim={dim_str}", *symmetry.phonopy_cell_args(phon3 / "POSCAR"),
        "-c", "POSCAR",
    ]
    # only declare a separate harmonic supercell when it really is a different
    # one; otherwise phono3py builds both orders on the same supercell
    separate_fc2 = bool(fc2_dim) and list(fc2_dim) != list(disp_values)
    if separate_fc2:
        args.append("--dim-fc2=" + " ".join(str(n) for n in fc2_dim))
    if cutoff_pair_distance:
        args.append(f"--cutoff-pair-distance={cutoff_pair_distance}")

    result = _run_phono3py_setup(phon3, args, "create pair-displaced supercells")
    if result is None:
        return False
    # phono3py prints the supercell / displacement summary to stdout
    print(result.stdout)

    disp_files = sorted(
        p for p in phon3.glob("POSCAR-*") if p.name.split("-")[-1].isdigit()
    )
    if not disp_files:
        print("ERROR: phono3py did not produce any pair-displaced supercell files.")
        return False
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
    # keep the stability verdict next to the displacements, so the convergence
    # step can say why a kappa-vs-mesh curve is noisy without recomputing it
    if stability is not None:
        with open(phon3 / STABILITY_RECORD, "w") as handle:
            json.dump(stability, handle, indent=2)
    # next: a VASP single point per pair displacement (option 2), collected into
    # FORCES_FC3 (option 3)
    return True


def phono3py_forces_submit(
    opt_folder_path, resources=hpc.JobResources(12, "1-0", 1), dry_run=False
):
    """Submit a static single-point VASP calculation for every pair displacement.

    Mirrors the harmonic force submission: each POSCAR-XXXXX runs once at its
    displaced geometry in its own disp-XXXXX subfolder, driven as a job array by
    the same run_phon_sp.py template (the fc3 displacements follow the same
    POSCAR-<digits> naming, so the template needs no phono3py-specific variant).
    """
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return False

    disp_files = displacement_files(phon3)
    if not disp_files:
        print(
            f"ERROR: no pair displacements (POSCAR-XXXXX) in {phon3}. Create "
            "them first (Force generation, option 1)."
        )
        return False

    missing = [
        name for name in ("INCAR", "POTCAR", "KPOINTS") if not (phon3 / name).exists()
    ]
    if missing:
        print(
            f"ERROR: missing VASP input(s) {missing} in {phon3}. "
            "Add them before submitting force calculations."
        )
        return False

    # static single points (a relaxation would move the atoms off the
    # displacement the force constants are defined by), MAGMOM and NCORE for
    # the supercell, and the run_phon_sp.py driver
    resources = prepare_force_inputs(phon3, disp_files, resources)

    # Pair-displacement sets routinely exceed SLURM's stock 1000-task array
    # limit, so a large set is split into several arrays (_submit_array_jobs).
    n_disp = len(disp_files)
    print(
        f"Submitting {n_disp} pair-displacement single-point calculation(s) as a "
        f"job array (max {PHON3_ARRAY_MAX_CONCURRENT} running concurrently)."
    )
    paths = _submit_array_jobs(
        phon3,
        FORCE_RUN_DRIVER,
        PHON3_FORCES_JOB_NAME,
        PHON3_FORCES_SUB_STEM,
        resources,
        n_disp,
        PHON3_ARRAY_MAX_CONCURRENT,
        dry_run,
    )
    # record whether the jobs were really queued: the batch setup skips a
    # structure only when they were, so a dry run or a refused submission is
    # picked up again on the next pass instead of being taken as done
    _write_forces_record(phon3, paths is not None and not dry_run, dry_run, n_disp)
    return paths is not None


def _write_forces_record(phon3, submitted, dry_run, n_disp):
    record = {
        "submitted": bool(submitted),
        "dry_run": bool(dry_run),
        "n_displacements": n_disp,
    }
    with open(Path(phon3) / FORCES_SUBMIT_RECORD, "w") as handle:
        json.dump(record, handle, indent=2)


# the pair-displacement force runs' job name and job-script name stem
PHON3_FORCES_JOB_NAME = "VASP_phon3_sp"
PHON3_FORCES_SUB_STEM = "phono3py_forces_VASP"


def phono3py_forces_resubmit(phon3, resources=None, dry_run=False, queue=_QUERY_QUEUE):
    """Resubmit the pair-displacement force runs in ``phon3`` that have not
    finished (see :func:`gogophono.phonopy_calcs.phonopy_process.resubmit_force_runs`)."""
    queued = resubmit_force_runs(
        phon3, PHON3_FORCES_JOB_NAME, PHON3_FORCES_SUB_STEM,
        PHON3_ARRAY_MAX_CONCURRENT, resources, dry_run, queue,
    )
    if queued and not dry_run:
        _write_forces_record(phon3, True, False, len(displacement_files(phon3)))
    return queued


# Written by phono3py_forces_submit: whether the pair-displacement single points
# were actually queued (not just prepared in a dry run, or refused).
FORCES_SUBMIT_RECORD = "forces_submitted.json"


def forces_submission_state(phon3_folder_path):
    """How far a phono3py folder's force calculations got, for the batch setup.

    Returns one of:

        "submitted"    the jobs were queued, or have already produced output
        "prepared"     displacements exist but the jobs were never queued (a dry
                       run, a refused submission, or a crash between setup and
                       submission) - safe to set up and submit again
        "unknown"      job scripts exist from before submissions were recorded,
                       with no output yet - they may still be queued
        "none"         no displacement setup at all
    """
    phon3 = Path(phon3_folder_path)
    if not (phon3 / "phono3py_disp.yaml").exists():
        return "none"
    # output on disk means the jobs ran, whatever the record says
    if (phon3 / "FORCES_FC3").exists() or any(
        d.is_dir() and d.name.split("-")[-1].isdigit() for d in phon3.glob("disp-*")
    ):
        return "submitted"
    record_path = phon3 / FORCES_SUBMIT_RECORD
    if record_path.exists():
        try:
            with open(record_path) as handle:
                submitted = json.load(handle).get("submitted", False)
        except (OSError, ValueError):
            submitted = False
        return "submitted" if submitted else "prepared"
    if any(phon3.glob("phono3py_forces_VASP*.sub")):
        return "unknown"
    return "prepared"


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


def phono3py_inherit_born(opt_folder_path, warn_missing=True):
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

    The harmonic folder is the single source (see
    :func:`gogophono.phonopy_calcs.phonopy_process.born_status`): a BORN found
    only in the phono3py folder has no dielectric calculation behind it that
    this workflow knows of, so it is reported as such rather than silently used.
    ``warn_missing=False`` drops the long warning for a gapped material with no
    BORN, for a caller whose user has already been told and chosen to go on.
    Returns the BORN path in the phono3py folder, or None when there is none.
    """
    phon = _phon_folder(opt_folder_path)
    phon3 = _phon3_folder(opt_folder_path)
    source = phon / "BORN"
    target = phon3 / "BORN"

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return None

    # phono3py reads any BORN in its folder, so an unreadable one stops the
    # conductivity runs: name it rather than copy it or count it as no BORN
    status, gap = born_status(opt_folder_path)
    broken = [
        born for born in (source, target)
        if born_unreadable(born) and not (born is target and status == "present")
    ]
    if broken:
        for born in broken:
            print(f"ERROR: {born} is unreadable ({born_problem(born)}).")
        print(
            "  Build the BORN file again from the dielectric run (Workflow 4 > 2, "
            "or the BORN menu, option 3); that refreshes the "
            "phono3py copy too."
        )
        return None
    if status == "present":
        shutil.copy(source, target)
        print(
            f"Inherited Born effective charges: {source} -> {target}\n"
            "  LO-TO splitting (NAC) will be applied to the conductivity runs."
        )
        return target

    # a copy with no source: phono3py WILL apply NAC from it, so say where it
    # did not come from instead of pretending there is no BORN at all
    if target.exists():
        print(
            f"WARNING: {target} exists but there is no BORN in {phon} to match it "
            "against. phono3py will apply NAC from this copy. If it was placed by "
            "hand that is fine; otherwise regenerate the BORN file from the "
            "dielectric calculation (BORN menu, option 3) so both stages agree."
        )
        return target

    # no BORN to inherit - whether that matters depends on the material
    if status == "unknown":
        print(
            f"NOTE: no BORN file in {phon}, and the band gap could not be read "
            "to judge whether one is needed. Conductivity runs will be computed "
            "without LO-TO splitting."
        )
    elif status == "metal":
        print(
            f"No BORN file in {phon} - correct for a metal (gap "
            f"{gap:.3f} eV): Born charges are not defined and there is "
            "no LO-TO splitting to correct for."
        )
    elif warn_missing:
        print(
            f"*** WARNING: no BORN file in {phon}, but this material has a "
            f"{gap:.3f} eV gap. ***\n"
            "    Conductivity would be computed WITHOUT the non-analytical term "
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

    Reads phono3py_disp.yaml and FORCES_FC3 in the phono3py folder through
    phono3py-load where it exists, or the older ``phono3py --fc2`` form (see
    :func:`_run_phono3py_fc`), so the force constants are symmetrised and the
    inherited fc2.hdf5 is read rather than recomputed. fc2.hdf5 is expected to
    already be there from :func:`phono3py_inherit_fc2`; without it phono3py
    would fall back to building fc2 from FORCES_FC2, which this workflow
    deliberately does not compute. A previous fc3.hdf5 is moved to
    fc3.hdf5.bak first, so the rebuild always reflects the current FORCES_FC3.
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

    # an fc3.hdf5 left from an earlier build would be READ by phono3py-load
    # rather than rebuilt from the current FORCES_FC3, so move it aside first
    fc3_path = phon3 / "fc3.hdf5"
    if fc3_path.exists():
        backup = phon3 / "fc3.hdf5.bak"
        fc3_path.replace(backup)
        print(f"NOTE: moved the previous fc3.hdf5 to {backup.name} before rebuilding.")

    result = _run_phono3py_fc(phon3, "write fc3.hdf5")
    if result is None:
        return None
    print(result.stdout)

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


def _phono3py_post_command():
    """The command that reads a phono3py_disp.yaml with its stored results.

    phono3py v4 moved setup onto 'phono3py-init' and made plain 'phono3py' do
    what 'phono3py-load' did (reading fc2/fc3.hdf5, FORCES_FC3 and BORN), keeping
    'phono3py-load' only as a deprecated alias. Before v4 that is
    'phono3py-load'.
    """
    return "phono3py" if _phono3py_is_v4() else "phono3py-load"


def _kappa_suffix(mode):
    """The name a transport treatment's kappa files are stored under, or None.

    phono3py names its output after the mesh alone (kappa-m111111.hdf5), so an
    RTA sweep and an LBTE run at the same mesh would write the SAME file - and
    the job runner skips a mesh whose file is already there, so the second
    treatment would silently never run (and the convergence table would mix the
    two). The job runner (run_phon3_kappa.py) therefore runs each mesh in its own
    work folder and stores the result with '.NAME' before the extension
    (kappa-m111111.lbte.hdf5). phono3py's '-o NAME' is not used for this: it
    did the same up to v3, but from v4 it only renames phono3py.yaml. RTA, the
    convergence workhorse, keeps phono3py's plain name.
    """
    return None if mode == "rta" else mode


def _kappa_filename(mesh, mode="rta"):
    """The stored kappa file name for a mesh and treatment.

    phono3py builds the suffix as '-m%d%d%d' from the three mesh numbers; the
    job runner adds '.NAME' for a treatment other than RTA (see
    :func:`_kappa_suffix`):
    (11, 11, 11) -> kappa-m111111.hdf5 under RTA, kappa-m111111.lbte.hdf5 under
    LBTE.
    """
    base = "kappa-m%d%d%d" % tuple(mesh)
    suffix = _kappa_suffix(mode)
    return f"{base}.{suffix}.hdf5" if suffix else f"{base}.hdf5"


def _kappa_label(mode):
    """Filename tag for a treatment's analysis outputs ('' for RTA)."""
    suffix = _kappa_suffix(mode)
    return f"_{suffix}" if suffix else ""


def _kappa_config_name(mode, n=1):
    """The job config a treatment's array reads its meshes from.

    One per treatment: a single shared kappa_job.json would be rewritten by the
    next submission while an earlier array was still queued, and that array's
    remaining tasks would then run the new meshes / flags instead of their own.
    For the same reason a later submission of the same treatment, while meshes of
    an earlier one are still pending, gets its own numbered file (``n`` > 1).
    """
    return f"kappa_job_{mode}.json" if n == 1 else f"kappa_job_{mode}_{n}.json"


# kappa-m<digits>[.<name>].hdf5 - phono3py's naming, with the treatment's name
_KAPPA_NAME = re.compile(r"^kappa-m(\d+)(?:\.([A-Za-z0-9_]+))?\.hdf5$")


def _kappa_files(phon3_folder_path, mode="rta"):
    """The kappa files one treatment wrote, and only those."""
    suffix = _kappa_suffix(mode)
    found = []
    for path in sorted(Path(phon3_folder_path).glob("kappa-m*.hdf5")):
        match = _KAPPA_NAME.match(path.name)
        if match and match.group(2) == suffix:
            found.append(path)
    return found


def _mesh_of_kappa_file(path):
    """The mesh a kappa file was computed on, or None.

    The file's own 'mesh' dataset is authoritative. Failing that the name is
    parsed, which only works when the digits split evenly into three
    (kappa-m121212 -> 12x12x12): phono3py runs the numbers together, so a name
    such as kappa-m9911 could be 9x9x11 or 9x91x1 and is left unresolved.
    """
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            if "mesh" in handle:
                return [int(n) for n in handle["mesh"][:]]
    except Exception:
        pass
    match = _KAPPA_NAME.match(Path(path).name)
    digits = match.group(1) if match else ""
    if digits and len(digits) % 3 == 0:
        width = len(digits) // 3
        return [int(digits[i * width : (i + 1) * width]) for i in range(3)]
    return None


def _primitive_reciprocal_lengths(phon3_folder_path):
    """|b1|, |b2|, |b3| (1/A, no 2pi) of the primitive cell phono3py samples.

    phono3py's --mesh divides the reciprocal lattice of the PRIMITIVE cell, which
    phono3py_disp.yaml records. Returns None when that cannot be read.
    """
    import numpy as np
    import yaml

    try:
        with open(
            Path(phon3_folder_path) / "phono3py_disp.yaml", "r", encoding="utf-8"
        ) as handle:
            data = yaml.safe_load(handle)
        lattice = np.array(data["primitive_cell"]["lattice"], dtype=float)
        reciprocal = np.linalg.inv(lattice).T
        lengths = [float(np.linalg.norm(row)) for row in reciprocal]
    except Exception:
        return None
    if len(lengths) != 3 or min(lengths) <= 0:
        return None
    return lengths


def kappa_sweep_meshes(opt_folder_path, sizes):
    """Meshes for a convergence sweep, scaled to the cell's reciprocal lattice.

    ``sizes`` are the subdivisions along the LONGEST reciprocal axis (the
    shortest real-space one); the other two axes get proportionally fewer, so the
    q-point spacing is the same in every direction. For a cubic cell this is just
    NxNxN; for an elongated one it stops the long real axis being oversampled at
    the cost of the short one. Falls back to NxNxN when the primitive cell cannot
    be read. Duplicate meshes (possible for strongly anisotropic cells at small
    N) are dropped.

    Every axis keeps the parity of N (see :func:`_round_to_parity`): Gamma-centred
    odd and even meshes sample the region around Gamma differently, so a sweep
    that mixes them looks noisy even while it converges, and plain rounding of
    the scaled axes would reintroduce exactly that mix on a non-cubic cell.
    """
    lengths = _primitive_reciprocal_lengths(_phon3_folder(opt_folder_path))
    meshes = []
    for n in sizes:
        n = int(n)
        if lengths is None:
            mesh = [n] * 3
        else:
            longest = max(lengths)
            mesh = [_round_to_parity(n * length / longest, n) for length in lengths]
        if mesh not in meshes:
            meshes.append(mesh)
    return meshes


def _round_to_parity(value, like):
    """``value`` rounded to the nearest integer with the same parity as ``like``.

    Never below the smallest such mesh (1 for odd, 2 for even).
    """
    parity = int(like) % 2
    rounded = 2 * int(round((value - parity) / 2.0)) + parity
    return max(rounded, 1 if parity else 2)


def sweep_sizes(start, stop, step=2):
    """The longest-axis mesh sizes for a convergence sweep, or None if invalid.

    ``step`` must be even so every size shares ``start``'s parity (an odd step
    alternates odd and even meshes, which is the noise the sweep is meant to
    avoid). Reports the problem and returns None when the range is unusable.
    """
    if stop < start:
        print("ERROR: the densest mesh must not be coarser than the coarsest.")
        return None
    if step < 2 or step % 2:
        print(
            f"ERROR: a step of {step} would mix odd and even meshes, which "
            "sample Gamma differently and make the sweep look noisy. Use an "
            "even step (2, 4, ...)."
        )
        return None
    return list(range(start, stop + 1, step))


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

    The primary form is ``phono3py phono3py_disp.yaml`` on v4 and
    ``phono3py-load phono3py_disp.yaml`` before (see
    :func:`_phono3py_post_command`): it reads fc2.hdf5 and fc3.hdf5 and applies
    NAC from a BORN file on its own, so nothing has to be restated. Installs too
    old to have phono3py-load get the explicit form the manual workflow used: the
    cell and supercell(s), '--fc2 --fc3' so the stored force constants are READ
    (without them the plain v3 'phono3py' command rebuilds both from the forces
    in every array task, overwriting the inherited fc2), and '--nac' when a BORN
    file is present (that command never applies NAC unasked). v4 rejects those
    setup flags and '--nac', so it gets no fallback; nor does a supercell that
    cannot be read. The job runner moves on to the fallback when the primary
    form is missing or fails. Returns ``(primary, fallback_or_None)``.
    """
    phon3 = Path(phon3_folder_path)
    disp_yaml = phon3 / "phono3py_disp.yaml"
    primary = [_phono3py_post_command(), "phono3py_disp.yaml"]
    if primary[0] == "phono3py":
        return primary, None
    dim = _supercell_dim(disp_yaml)
    if dim is None:
        return primary, None
    fallback = [
        "phono3py",
        "--fc3",
        "--fc2",
        "-c",
        "POSCAR",
        f"--dim={dim[0]} {dim[1]} {dim[2]}",
        *symmetry.phonopy_cell_args(phon3 / "POSCAR"),
    ]
    fc2_dim = _supercell_dim(disp_yaml, "phonon_supercell_matrix")
    if fc2_dim and list(fc2_dim) != list(dim):
        fallback.append(f"--dim-fc2={fc2_dim[0]} {fc2_dim[1]} {fc2_dim[2]}")
    if born_ok(phon3 / "BORN"):
        fallback.append("--nac")
    return primary, fallback


def phono3py_kappa_submit(
    opt_folder_path,
    meshes,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
    mode="rta",
    allow_no_nac=False,
    temperature_range=None,
):
    """Submit lattice thermal conductivity runs for one or more q-point meshes.

    ``meshes`` is a list of ``[na, nb, nc]`` triples. Passing several is the
    q-point convergence sweep: each mesh reads the same force constants and
    writes its own kappa file, which :func:`phono3py_kappa_collect` then reads
    back as a kappa-vs-mesh curve. Passing one is a single production run.

    ``mode`` selects the transport treatment (see :data:`TRANSPORT_MODES`); each
    writes under its own file name and job config, so treatments never overwrite
    one another. The meshes are independent, so they are submitted as a job array.

    A gapped material with no BORN file is refused unless ``allow_no_nac`` is set:
    phono3py would run happily without the non-analytical correction and return a
    wrong kappa for a polar material, and nothing downstream would notice.

    ``temperature_range`` is an optional ``(tmin, tmax, tstep)`` in K. phono3py's
    default (0-1000 K in 10 K steps) already contains the 200-1000 K / 20 K grid
    used for the electronic transport; set this only to go beyond it.

    phono3py parallelises with OpenMP threads inside ONE process, so each task
    runs on a single node with every requested core as a thread; a multi-node
    request is reduced to one node, and auto-configured resources become one
    whole node (see :func:`gogophono.io_menu.hpc_scripts.resolve_single_node_resources`).
    Returns True when submitted (or prepared, in a dry run), False otherwise.
    """
    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    phon3 = _phon3_folder(opt_folder_path)

    if not phon3.is_dir():
        print(
            f"ERROR: phono3py folder {phon3} not found. Create pair-displaced "
            "supercells first (Force generation, option 1)."
        )
        return False

    if not meshes:
        print("ERROR: no q-point meshes given.")
        return False
    for mesh in meshes:
        if not _valid_disp_values(mesh, context="q-point mesh"):
            return False

    mode_args = _transport_args(mode)
    if mode_args is None:
        return False

    temperature_args = []
    if temperature_range is not None:
        tmin, tmax, tstep = temperature_range
        if not (0 <= tmin < tmax and tstep > 0):
            print(
                f"ERROR: invalid temperature range {temperature_range}; expected "
                "(tmin, tmax, tstep) with 0 <= tmin < tmax and tstep > 0."
            )
            return False
        temperature_args = [
            "--tmin", f"{tmin:g}", "--tmax", f"{tmax:g}", "--tstep", f"{tstep:g}"
        ]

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
        return False

    # refresh the Born charges from the harmonic stage before submitting. NAC is
    # switched on by the BORN file simply being in the folder, and the harmonic
    # stage may well have produced one after these displacements were set up, so
    # this is the last point at which it can still be picked up.
    # When the caller has already agreed to run without NAC, the long "no BORN"
    # warning has been seen (and answered), so only the one-line note follows.
    phono3py_inherit_born(opt_folder_path, warn_missing=not allow_no_nac)
    if born_unreadable(phon3 / "BORN"):
        print("Not submitting: phono3py would stop on the unreadable BORN file.")
        return False
    status, _ = born_status(opt_folder_path)
    if status == "missing" and not born_ok(phon3 / "BORN"):
        if not allow_no_nac:
            print(
                "Not submitting: a gapped material needs its BORN file for the "
                "non-analytical correction. Generate it first, or pass "
                "allow_no_nac to run without LO-TO splitting deliberately."
            )
            return False
        print("Continuing WITHOUT NAC, as requested.")

    # Auto mode sizes from the atom count elsewhere, which says nothing about a
    # conductivity run's memory (set by the mesh), so take one whole node.
    resources = hpc.resolve_single_node_resources(resources)
    if resources.nodes > 1:
        print(
            f"NOTE: phono3py runs as one multi-threaded process, which cannot span "
            f"nodes - using 1 node with {resources.cores} threads instead of "
            f"{resources.nodes} nodes."
        )
        resources = hpc.JobResources(
            resources.cores, resources.time, 1, resources.auto
        )

    primary, fallback = _kappa_command_forms(phon3)
    config = {
        "meshes": [list(mesh) for mesh in meshes],
        "mode": mode,
        "mode_args": mode_args,
        "output_suffix": _kappa_suffix(mode),
        "temperature_args": temperature_args,
        "primary": primary,
    }
    if fallback:
        config["fallback"] = fallback
    config_name = _kappa_config_name(mode)
    if (phon3 / config_name).exists() and _queued_kappa_meshes(phon3, mode):
        # an earlier array of this treatment may still be waiting: its tasks read
        # their mesh from this file when they start, so give the new array its own
        n = 2
        while (phon3 / _kappa_config_name(mode, n)).exists():
            n += 1
        config_name = _kappa_config_name(mode, n)
    with open(phon3 / config_name, "w") as handle:
        json.dump(config, handle, indent=2)

    shutil.copy(Path(python_template_dir / "run_phon3_kappa.py"), phon3)

    n_mesh = len(meshes)
    sub_job_path = phon3 / f"phono3py_kappa_{mode}.sub"
    # the config name rides along as the script's first argument, so each
    # treatment's array reads its own meshes
    script_contents = hpc.write_job_script(
        f"run_phon3_kappa.py {config_name}",
        f"phon3_{mode}",
        resources.cores,
        resources.time,
        resources.nodes,
        array_size=n_mesh,
        array_throttle=KAPPA_ARRAY_MAX_CONCURRENT,
    )
    if script_contents is None:
        return False
    with open(sub_job_path, "w") as jobscript:
        jobscript.write(script_contents)

    mesh_list = ", ".join("x".join(str(n) for n in m) for m in meshes)
    print(
        f"Submitting {n_mesh} {TRANSPORT_NAMES[mode]} calculation(s) as a job "
        f"array (max {KAPPA_ARRAY_MAX_CONCURRENT} running concurrently).\n"
        f"  meshes: {mesh_list}"
    )
    queued = _submit_or_dry(sub_job_path, dry_run) is not False
    if queued and not dry_run:
        _record_kappa_meshes(phon3, mode, meshes)
    return queued


# Written by phono3py_kappa_submit: every mesh queued per treatment, so a re-run
# of the batch submission does not queue a mesh that is waiting or running.
def _kappa_record_name(mode):
    return f"kappa_submitted_{mode}.json"


def _submitted_kappa_meshes(phon3, mode):
    try:
        data = json.loads((Path(phon3) / _kappa_record_name(mode)).read_text())
        return [list(m) for m in data.get("meshes", [])]
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def _record_kappa_meshes(phon3, mode, meshes):
    known = _submitted_kappa_meshes(phon3, mode)
    known += [list(m) for m in meshes if list(m) not in known]
    try:
        (Path(phon3) / _kappa_record_name(mode)).write_text(
            json.dumps({"meshes": known}, indent=2)
        )
    except OSError:
        pass


def _queued_kappa_meshes(phon3, mode):
    """Meshes submitted for ``mode`` whose kappa file is not there yet."""
    return [
        m for m in _submitted_kappa_meshes(phon3, mode)
        if not (Path(phon3) / _kappa_filename(m, mode)).exists()
    ]


def kappa_meshes_to_run(opt_folder_path, meshes, mode="rta"):
    """Split ``meshes`` into ``(to_run, done, queued)`` for one treatment.

    ``done``: the mesh's kappa file exists. ``queued``: submitted before and
    still without its file (waiting, running, or stopped). Only ``to_run``
    needs a new submission - what a batch re-run sends.
    """
    phon3 = _phon3_folder(opt_folder_path)
    queued_set = [list(m) for m in _queued_kappa_meshes(phon3, mode)]
    to_run, done, queued = [], [], []
    for mesh in meshes:
        mesh = list(mesh)
        if (phon3 / _kappa_filename(mesh, mode)).exists():
            done.append(mesh)
        elif mesh in queued_set:
            queued.append(mesh)
        else:
            to_run.append(mesh)
    return to_run, done, queued


# Which dataset in a kappa file IS the lattice thermal conductivity, per
# treatment, in order of preference. RTA and LBTE store it as 'kappa'. A Wigner
# run splits it into the particle-like part (kappa_P_*) and the coherences
# (kappa_C), and the total of the two (kappa_TOT_*) is the conductivity - so that
# is what is exported, with plain 'kappa' as the last resort for a file that
# carries one.
KAPPA_DATASETS = {
    "rta": ("kappa",),
    "lbte": ("kappa",),
    "wigner": ("kappa_TOT_RTA", "kappa_TOT_exact", "kappa"),
}


def _kappa_dataset_name(handle, mode="rta"):
    """The name of the dataset holding a treatment's total kappa, or None."""
    for name in KAPPA_DATASETS.get(mode, ("kappa",)):
        if name in handle:
            return name
    return None


def _read_kappa_file(path, temperature, mode="rta"):
    """Read one kappa file at the temperature nearest ``temperature``.

    Returns a dict of the mesh, the temperature actually used and the six kappa
    components (the treatment's total - see :data:`KAPPA_DATASETS`), plus any
    additional 'kappa_*' tensors the file carries - a Wigner run adds the
    particle-like and coherence terms under their own names, so they are picked
    up as found rather than assumed. None on failure.
    """
    import h5py
    import numpy as np

    try:
        with h5py.File(path, "r") as handle:
            dataset = _kappa_dataset_name(handle, mode)
            if dataset is None or "temperature" not in handle:
                print(
                    f"WARNING: {path.name} has no kappa/temperature data - skipped."
                )
                return None
            temps = np.array(handle["temperature"][:], dtype=float)
            kappa = np.array(handle[dataset][:], dtype=float)
            mesh = [int(n) for n in handle["mesh"][:]] if "mesh" in handle else None
            # the coherence terms a Wigner run adds, whatever they are called
            extras = {
                key: np.array(handle[key][:], dtype=float)
                for key in handle
                if key.startswith("kappa_")
                and key not in ("kappa_unit_conversion", dataset)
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


# Column names for kappa against temperature. They match what the manual
# workflow's phono3py-get-kappa produced (and its Kappa-Plot.py reads), in
# phono3py's own component order: xx, yy, zz, yz, xz, xy. k_iso is trace/3.
KAPPA_T_COLUMNS = [
    "T [K]",
    "k_xx [W/m.K]",
    "k_yy [W/m.K]",
    "k_zz [W/m.K]",
    "k_yz [W/m.K]",
    "k_xz [W/m.K]",
    "k_xy [W/m.K]",
    "k_iso [W/m.K]",
]


def _write_kappa_vs_temperature(kappa_path, csv_path, mode="rta"):
    """Write every temperature in a kappa file to a CSV; returns the path or None.

    The kappa written is the treatment's total (see :data:`KAPPA_DATASETS`).
    """
    import h5py
    import numpy as np

    try:
        with h5py.File(kappa_path, "r") as handle:
            dataset = _kappa_dataset_name(handle, mode)
            if dataset is None:
                raise KeyError("no kappa dataset")
            temps = np.array(handle["temperature"][:], dtype=float)
            kappa = np.array(handle[dataset][:], dtype=float)
    except (OSError, KeyError, ValueError) as e:
        print(f"WARNING: could not read {Path(kappa_path).name} ({e}).")
        return None
    if kappa.ndim != 2 or kappa.shape != (temps.size, 6):
        print(f"WARNING: {Path(kappa_path).name} holds no usable kappa tensor.")
        return None

    table = np.column_stack([temps, kappa, kappa[:, :3].mean(axis=1)])
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table, columns=KAPPA_T_COLUMNS).to_csv(csv_path, index=False)
    return Path(csv_path)


# The constant relaxation-time approximation (CRTA) analysis of kappa_L
# (J. M. Skelton, J. Mater. Chem. C 9, 11772 (2021)): kappa = (kappa / tau^CRTA)
# x tau^CRTA, where kappa / tau^CRTA is the harmonic part (heat capacities and
# group velocities) and tau^CRTA a weighted-average phonon lifetime. Column names
# match the group's CRTA.py output, so its scripts read this file unchanged.
CRTA_CSV = "kappa_crta_vs_T.csv"
_VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
CRTA_COLUMNS = (
    ["T [K]"]
    + [f"k_{c} [W/m.K]" for c in (*_VOIGT, "iso")]
    + [f"(k/t)_{c} [W/m.K.ps]" for c in (*_VOIGT, "iso")]
    + [f"(t^CRTA)_{c} [ps]" for c in (*_VOIGT, "iso")]
)


def crta_table(kappa_path):
    """(temperatures, kappa, kappa/tau^CRTA, tau^CRTA) from an RTA kappa file.

    kappa and kappa/tau^CRTA are (n_T, 6) in phono3py's Voigt order. With
    tau = 1 / (4 pi gamma) ps for gamma in THz, each mode's share of kappa
    divided by its lifetime sums to kappa / tau^CRTA; the normalisation of
    mode_kappa cancels because it is scaled to the file's own kappa. Modes
    with no linewidth (the acoustic modes at Gamma) carry no kappa and are
    left out. tau^CRTA = kappa / (kappa / tau^CRTA), NaN where both are zero.
    """
    import h5py
    import numpy as np

    with h5py.File(kappa_path, "r") as handle:
        for name in ("mode_kappa", "gamma", "kappa", "temperature"):
            if name not in handle:
                raise KeyError(f"{Path(kappa_path).name} has no '{name}' (an RTA file is needed)")
        temps = np.array(handle["temperature"][:], dtype=float)
        kappa = np.array(handle["kappa"][:], dtype=float)
        over_tau = np.zeros_like(kappa)
        for i in range(temps.size):
            mode_kappa = np.array(handle["mode_kappa"][i], dtype=float)  # (q, band, 6)
            gamma = np.array(handle["gamma"][i], dtype=float)  # (q, band)
            total = mode_kappa.sum(axis=(0, 1))
            weighted = (mode_kappa * np.where(gamma > 0, 4 * np.pi * gamma, 0.0)[..., None])
            weighted = weighted.sum(axis=(0, 1))
            # mode_kappa sums to kappa times a fixed factor (the grid size)
            scale = np.divide(kappa[i], total, out=np.zeros(6), where=np.abs(total) > 1e-30)
            over_tau[i] = weighted * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(np.abs(over_tau) > 1e-30, kappa / over_tau, np.nan)
    return temps, kappa, over_tau, tau


def write_crta_vs_temperature(kappa_path, csv_path):
    """Write the CRTA analysis of an RTA kappa file to ``csv_path``; returns
    the path or None (with the reason printed)."""
    import numpy as np

    try:
        temps, kappa, over_tau, tau = crta_table(kappa_path)
    except (OSError, KeyError, ValueError) as exc:
        print(f"WARNING: no CRTA analysis of {Path(kappa_path).name} ({exc}).")
        return None
    k_iso = kappa[:, :3].mean(axis=1)
    o_iso = over_tau[:, :3].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_iso = np.where(np.abs(o_iso) > 1e-30, k_iso / o_iso, np.nan)
    table = np.column_stack([temps, kappa, k_iso, over_tau, o_iso, tau, t_iso])
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table, columns=CRTA_COLUMNS).to_csv(csv_path, index=False)
    return Path(csv_path)


def crta_csv_path(opt_folder_path):
    return _analysis_folder(opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME]) / CRTA_CSV


def phono3py_crta_export(opt_folder_path, mesh=None, quiet=False):
    """Write kappa_crta_vs_T.csv from the RTA run at ``mesh`` (default: the
    mesh the convergence sweep selected, or the only RTA run). Returns the
    path or None."""
    say = (lambda *a, **k: None) if quiet else print
    phon3 = _phon3_folder(opt_folder_path)
    if mesh is None:
        selection = read_kappa_selection(opt_folder_path, "rta")
        if selection and selection.get("mesh"):
            mesh = selection["mesh"]
        else:
            files = _kappa_files(phon3, "rta") if phon3.is_dir() else []
            mesh = _mesh_of_kappa_file(files[0]) if len(files) == 1 else None
    if mesh is None:
        say("NOTE: no RTA kappa run selected - no CRTA analysis.")
        return None
    kappa_file = phon3 / _kappa_filename(mesh, "rta")
    if not kappa_file.exists():
        say(f"NOTE: {kappa_file} not found - no CRTA analysis.")
        return None
    path = write_crta_vs_temperature(kappa_file, crta_csv_path(opt_folder_path))
    if path:
        say(f"CRTA analysis (kappa/tau^CRTA, tau^CRTA) written to {path}.")
    return path


# How close (%) a mesh's kappa must be to every denser mesh's to be called
# converged. A few percent is the usual target for kappa_L.
DEFAULT_KAPPA_TOLERANCE_PCT = 5.0


def select_converged_mesh(kappas, tolerance_pct=DEFAULT_KAPPA_TOLERANCE_PCT):
    """Index of the coarsest converged mesh in a coarse-to-dense kappa series.

    A mesh counts as converged when its kappa lies within ``tolerance_pct`` of
    EVERY denser mesh's, not merely the next one: kappa-vs-mesh curves are often
    non-monotonic (odd/even meshes, imaginary modes dropped from the sum), and a
    single neighbouring pair can agree by chance. For the cubic SrTiO3 reference
    run (300 K: 4.99, 4.39, 4.68, 4.22, 5.25, 5.22, 5.03, 5.36 W/m/K on meshes
    4..28) a 5% tolerance selects 20x20x20 - a successive-change test would have
    either stopped too early or never stopped.

    The densest mesh has nothing to be compared against, so it is never selected
    by itself. Returns None when no mesh qualifies (not converged).
    """
    return select_converged_mesh_all([kappas], tolerance_pct)


def _converged_at(kappas, index, tolerance_pct):
    """True when kappas[index] is within tolerance of every denser mesh's."""
    kappa = kappas[index]
    if kappa is None or kappa <= 0:
        return False
    return all(
        other is not None and abs(other - kappa) / kappa * 100.0 <= tolerance_pct
        for other in kappas[index + 1 :]
    )


def select_converged_mesh_all(series, tolerance_pct=DEFAULT_KAPPA_TOLERANCE_PCT):
    """The coarsest mesh that passes :func:`select_converged_mesh` at EVERY
    temperature.

    ``series`` holds one coarse-to-dense kappa list per temperature. Taking the
    largest of the per-temperature answers is not the same thing: being within
    tolerance of every denser mesh at one index says nothing about a denser
    index, whose own neighbours may differ by up to twice the tolerance. So the
    criterion is tested at each index against all temperatures together.
    Returns None when no mesh passes at all of them.
    """
    if not series:
        return None
    length = min(len(s) for s in series)
    for index in range(length - 1):
        if all(_converged_at(s[:length], index, tolerance_pct) for s in series):
            return index
    return None


def _selection_path(opt_folder_path, mode):
    analysis_dir = _analysis_folder(
        opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME]
    )
    return analysis_dir / f"kappa_selection{_kappa_label(mode)}.json"


def read_kappa_selection(opt_folder_path, mode="rta"):
    """The mesh choice written by :func:`phono3py_kappa_collect`, or None."""
    path = _selection_path(opt_folder_path, mode)
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def kappa_files_since_selection(opt_folder_path, mode="rta"):
    """Names of ``mode``'s kappa files the mesh choice did not compare: meshes
    that finished after it was made, or an extended sweep. [] when the choice
    is current, or was made before the compared files were recorded."""
    selection = read_kappa_selection(opt_folder_path, mode)
    if not selection or not isinstance(selection.get("files"), list):
        return []
    known = set(selection["files"])
    phon3 = _phon3_folder(opt_folder_path)
    return [p.name for p in _kappa_files(phon3, mode) if p.name not in known]


def kappa_results_exist(opt_folder_path):
    """True when any treatment has a kappa file or a mesh choice."""
    phon3 = _phon3_folder(opt_folder_path)
    return any(
        _kappa_files(phon3, mode) or read_kappa_selection(opt_folder_path, mode)
        for mode in TRANSPORT_MODES
    )


def retire_kappa_results(opt_folder_path, folder_name):
    """Move every kappa result into ``folder_name`` subfolders, so the sweep
    runs again from the start (after the BORN file has changed, say).

    The kappa files and the records of which meshes were submitted move to
    ``3_phono3py_calcs/<folder_name>/``; the mesh choices, kappa(T) exports and
    convergence tables to ``analysis/lattice_thermal/<folder_name>/``. Nothing
    is deleted. Returns how many files were moved.
    """
    phon3 = _phon3_folder(opt_folder_path)
    analysis_dir = _analysis_folder(opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME])
    moves = []
    for mode in TRANSPORT_MODES:
        label = _kappa_label(mode)
        moves += [(f, phon3) for f in _kappa_files(phon3, mode)]
        moves += [(phon3 / _kappa_record_name(mode), phon3)]
        moves += [
            (analysis_dir / name, analysis_dir) for name in (
                f"kappa_selection{label}.json", f"kappa_lattice_vs_T{label}.csv",
                f"kappa_convergence{label}.csv", f"kappa_convergence{label}.pdf",
            )
        ]
    moves.append((analysis_dir / "kappa_by_mesh", analysis_dir))
    n = 0
    for path, base in moves:
        if not path.exists():
            continue
        target = base / folder_name
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target / path.name))
        n += 1
    return n


def phono3py_kappa_collect(
    opt_folder_path,
    temperature=300.0,
    mode="rta",
    tolerance_pct=DEFAULT_KAPPA_TOLERANCE_PCT,
    check_temperatures=None,
):
    """Collect one treatment's kappa files into a convergence table and pick a mesh.

    This is the q-point convergence check: each file is one mesh, read at the
    temperature nearest ``temperature``, ordered by q-point count so the trend is
    readable. The change column is against the previous (coarser) mesh.

    The converged mesh is then chosen by :func:`select_converged_mesh` at every
    temperature in ``check_temperatures`` (default: just ``temperature``) and the
    most demanding answer kept - kappa converges worst at low temperature, where
    long-wavelength modes near Gamma dominate, so include the lowest temperature
    the zT map needs. The choice is written to kappa_selection.json, which
    :func:`phono3py_kappa_export` reads. When nothing converges the densest mesh
    is recorded with ``"converged": false``.

    Every mesh's full kappa(T) is also written to kappa_by_mesh/kappa-mNNN.csv,
    in the column layout the manual workflow's plotting script reads.

    kappa is stored as the six independent tensor components in phono3py's order
    (xx, yy, zz, yz, xz, xy); the isotropic average quoted here is the trace/3.
    Writes kappa_convergence.csv and .pdf into analysis/lattice_thermal, and
    returns the csv path (or None).
    """
    phon3 = _phon3_folder(opt_folder_path)
    if not phon3.is_dir():
        print(f"ERROR: phono3py folder {phon3} not found.")
        return None

    kappa_files = _kappa_files(phon3, mode)
    if not kappa_files:
        print(
            f"ERROR: no {TRANSPORT_NAMES.get(mode, mode)} kappa files in {phon3}. "
            "Run a conductivity calculation first (Thermal conductivity menu)."
        )
        return None

    rows = [
        row
        for row in (_read_kappa_file(p, temperature, mode) for p in kappa_files)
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
        record["_file"] = row["file"]
        record["_mesh"] = mesh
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

    # --- choose the converged mesh, at every temperature asked for -----------
    # one coarse-to-dense series per temperature; the chosen mesh has to pass
    # the convergence test at all of them together (select_converged_mesh_all)
    temps = sorted(set(check_temperatures or [temperature]))
    all_series = []
    for temp in temps:
        if temp == temperature:
            series = [r["kappa_avg"] for r in records]
        else:
            series = []
            for r in records:
                at_t = _read_kappa_file(phon3 / r["_file"], temp, mode)
                series.append(float(np.mean(at_t["kappa"][:3])) if at_t else None)
        all_series.append(series)
    chosen_index = select_converged_mesh_all(all_series, tolerance_pct)
    converged = len(records) >= 2 and chosen_index is not None
    if not converged:
        chosen_index = len(records) - 1
    chosen = records[chosen_index]
    for i, record in enumerate(records):
        record["selected"] = i == chosen_index

    analysis_dir = _analysis_folder(
        opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME]
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)
    label = _kappa_label(mode)

    # meshes submitted but without a result: the choice was made without
    # them, so it is only provisional (the progress report asks for the sweep
    # to be collected again once they finish - as it does for any kappa file
    # not in "files", e.g. an extended sweep)
    unfinished = _queued_kappa_meshes(phon3, mode)
    if unfinished:
        print(
            f"WARNING: {len(unfinished)} submitted mesh(es) have no result yet ("
            + ", ".join("x".join(str(n) for n in m) for m in unfinished)
            + "). The mesh is chosen from the finished ones only - collect "
            "again once they finish."
        )
    selection = {
        "mode": mode,
        "mesh": chosen["_mesh"],
        "file": chosen["_file"],
        "converged": converged,
        "tolerance_pct": tolerance_pct,
        "checked_temperatures_K": temps,
        "files": [r["_file"] for r in records],
        "unfinished_meshes": unfinished,
    }
    with open(_selection_path(opt_folder_path, mode), "w") as handle:
        json.dump(selection, handle, indent=2)

    # every mesh's kappa(T), for plotting the convergence across temperature
    for record in records:
        _write_kappa_vs_temperature(
            phon3 / record["_file"],
            analysis_dir / "kappa_by_mesh" / f"{Path(record['_file']).stem}.csv",
            mode,
        )

    df = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    )
    csv_path = analysis_dir / f"kappa_convergence{label}.csv"
    df.to_csv(csv_path, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["q_points"], df["kappa_avg"], "o-", color="C0")
    ax.plot(
        [chosen["q_points"]], [chosen["kappa_avg"]], "s", color="C3",
        markersize=10, fillstyle="none",
        label="selected" + ("" if converged else " (NOT converged)"),
    )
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
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf_path = analysis_dir / f"kappa_convergence{label}.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\nq-point convergence at {records[0]['temperature_K']:.0f} K:")
    print(f"  {'mesh':<12}{'q-points':>10}{'kappa_avg':>12}{'change':>11}")
    for record in records:
        change = record["change_pct"]
        # NaN on the coarsest mesh, which has nothing to be compared against
        change_str = "-" if change != change else f"{change:+.2f}%"
        marker = "  <- selected" if record["selected"] else ""
        print(
            f"  {record['mesh']:<12}{record['q_points']:>10}"
            f"{record['kappa_avg']:>12.3f}{change_str:>11}{marker}"
        )
    temps_str = ", ".join(f"{t:g}" for t in temps)
    if len(records) < 2:
        print(
            "\nOnly one mesh present - run at least two more to see a trend "
            "(the sweep needs no further VASP work)."
        )
    elif converged:
        print(
            f"\nConverged: {chosen['mesh']} is within {tolerance_pct:g}% of every "
            f"denser mesh at {temps_str} K."
        )
    else:
        print(
            f"\n*** NOT converged to {tolerance_pct:g}% at {temps_str} K - the "
            f"densest mesh ({chosen['mesh']}) is recorded, but extend the sweep "
            "(or loosen the tolerance) before relying on it. ***"
        )

    # an unstable harmonic spectrum is the usual reason a sweep will not settle
    record_path = phon3 / STABILITY_RECORD
    if record_path.exists():
        try:
            with open(record_path) as handle:
                stability = json.load(handle)
            if stability.get("n_imaginary", 0) > 0:
                print(
                    "NOTE: the harmonic spectrum is unstable "
                    f"({describe_imaginary_extent(stability)}); phono3py leaves "
                    "imaginary modes out of kappa - expect erratic convergence "
                    "and an incomplete kappa."
                )
        except (OSError, ValueError):
            pass

    print(f"\nWritten to {csv_path} and {pdf_path}.")
    return csv_path


def _mesh_label(mesh):
    return "x".join(str(n) for n in mesh)


def _production_mesh(opt_folder_path, mode):
    """The mesh of a treatment's production run to export, or None.

    LBTE and Wigner are run once, at the mesh the RTA sweep selected (that is
    what the production step submits), so that mesh is used when its file
    exists - and the RTA sweep's verdict is what says whether it is converged.
    A run made at some other mesh (a per-structure override) is used when it is
    the treatment's only one. With several and none at the selected mesh there
    is no safe guess, so the meshes are listed and the caller has to name one.
    """
    phon3 = _phon3_folder(opt_folder_path)
    name = TRANSPORT_NAMES.get(mode, mode)
    files = _kappa_files(phon3, mode)
    if not files:
        print(
            f"ERROR: no {name} kappa files in {phon3}. Run the production "
            "calculation first (Thermal conductivity menu)."
        )
        return None

    selection = read_kappa_selection(opt_folder_path, "rta")
    selected = selection.get("mesh") if selection else None
    if selected and (phon3 / _kappa_filename(selected, mode)).exists():
        if not selection.get("converged", False):
            print(
                f"WARNING: {_mesh_label(selected)} was recorded as NOT converged "
                "by the RTA sweep - exporting it anyway."
            )
        return selected

    if len(files) == 1:
        mesh = _mesh_of_kappa_file(files[0])
        if mesh:
            print(
                f"NOTE: exporting the only {name} run ({_mesh_label(mesh)}), which "
                "is not at a mesh selected by an RTA convergence sweep - check "
                "its convergence separately."
            )
            return mesh

    found = [_mesh_of_kappa_file(p) for p in files]
    labels = ", ".join(_mesh_label(m) if m else p.name for m, p in zip(found, files))
    print(
        f"ERROR: several {name} runs ({labels}) and none at the RTA-selected "
        "mesh - name the mesh to export."
    )
    return None


def phono3py_kappa_export(opt_folder_path, mesh=None, mode="rta"):
    """Write kappa_lattice against temperature at the chosen mesh.

    This is the lattice thermal conductivity the zT calculation takes:
    kappa_lattice_vs_T.csv in analysis/lattice_thermal (with a _lbte / _wigner
    suffix for those treatments), one row per temperature in the kappa file (see
    :data:`KAPPA_T_COLUMNS`). For RTA ``mesh`` defaults to the one
    :func:`phono3py_kappa_collect` selected, and a mesh recorded as not
    converged is exported with a warning. For LBTE and Wigner - single
    production runs, never swept - it defaults to the run at the RTA-selected
    mesh (see :func:`_production_mesh`). Returns the csv path, or None.
    """
    if mode not in TRANSPORT_MODES:
        print(f"ERROR: unknown transport mode {mode!r}; expected one of {TRANSPORT_MODES}.")
        return None
    phon3 = _phon3_folder(opt_folder_path)
    if mesh is None and mode != "rta":
        mesh = _production_mesh(opt_folder_path, mode)
        if mesh is None:
            return None
    elif mesh is None:
        selection = read_kappa_selection(opt_folder_path, mode)
        if selection is None or not selection.get("mesh"):
            print(
                "ERROR: no mesh selected yet. Collect the convergence sweep first "
                "(Thermal conductivity menu, option 2), or name a mesh."
            )
            return None
        mesh = selection["mesh"]
        if not selection.get("converged", False):
            print(
                f"WARNING: {_mesh_label(mesh)} was recorded as NOT "
                "converged - exporting it anyway."
            )
    elif not _valid_disp_values(mesh, context="q-point mesh"):
        return None

    kappa_file = phon3 / _kappa_filename(mesh, mode)
    if not kappa_file.exists():
        print(f"ERROR: {kappa_file} not found - run that mesh first.")
        return None

    analysis_dir = _analysis_folder(
        opt_folder_path, ANALYSIS_SUBDIRS[PHON3PY_DIR_NAME]
    )
    csv_path = _write_kappa_vs_temperature(
        kappa_file, analysis_dir / f"kappa_lattice_vs_T{_kappa_label(mode)}.csv", mode
    )
    if csv_path is None:
        return None

    df = pd.read_csv(csv_path)
    print(
        f"kappa_lattice ({TRANSPORT_NAMES.get(mode, mode)}, mesh "
        f"{'x'.join(str(n) for n in mesh)}) for {df['T [K]'].min():g}-"
        f"{df['T [K]'].max():g} K written to {csv_path}."
    )
    if mode == "rta":
        # kappa split into its harmonic part and an average lifetime, for the
        # lattice thermal conductivity figure
        phono3py_crta_export(opt_folder_path, mesh)
    # the same tensor in the IEEE frame and in the input's axes (the file
    # above stays in the calculation frame, which the zT stage reads)
    try:
        frames = tensor_frames.write_voigt_csv_frames(
            csv_path, phon3 / "POSCAR", KAPPA_T_COLUMNS[1:7]
        )
    except Exception as exc:
        frames = []
        print(f"WARNING: kappa not rotated into the IEEE/input frames ({exc}).")
    if frames:
        print(
            "  ...and in other frames: " + ", ".join(p.name for p in frames)
            + f" (see {tensor_frames.FRAMES_RECORD})."
        )
    return csv_path


def phono3py_kaccum(opt_folder_path, mesh=None, versus_mfp=False, mode="rta"):
    """Run phono3py-kaccum for a mesh and save its cumulative-kappa output.

    Cumulative kappa against frequency (or mean free path with ``versus_mfp``) is
    the sharper half of the convergence check: kappa is carried by low-frequency,
    long-mean-free-path modes that live near Gamma, which is exactly what a coarse
    mesh under-samples. A stepped or still-climbing low-frequency tail means the
    mesh is too coarse even when the total looks settled.

    ``mesh`` selects which kappa file to read; when None the densest available
    (most q-points) is used. The raw column output is saved verbatim rather than
    parsed into a tidy CSV - the column layout depends on the flags and phono3py
    version, so it is left as phono3py wrote it. Returns the saved path, or None.
    """
    phon3 = _phon3_folder(opt_folder_path)
    if not phon3.is_dir():
        print(f"ERROR: phono3py folder {phon3} not found.")
        return None

    if mesh is not None:
        if not _valid_disp_values(mesh, context="q-point mesh"):
            return None
        kappa_file = phon3 / _kappa_filename(mesh, mode)
        if not kappa_file.exists():
            print(f"ERROR: {kappa_file} not found - run that mesh first.")
            return None
    else:
        candidates = _kappa_files(phon3, mode)
        if not candidates:
            print(
                f"ERROR: no kappa files in {phon3}. Run a conductivity "
                "calculation first."
            )
            return None

        # densest = most q-points. Name length is NOT a proxy: 11x11x11 and
        # 15x15x15 give names of the same length.
        def _q_points(path):
            found = _mesh_of_kappa_file(path)
            return found[0] * found[1] * found[2] if found else 0

        kappa_file = max(candidates, key=_q_points)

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
