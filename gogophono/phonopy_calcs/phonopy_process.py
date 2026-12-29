import json
import math
import os
import re
import shutil

from pathlib import Path
from gogophono.io_menu.file_validation import validate_file, get_file_path
from gogophono.io_menu.output import wrap
from gogophono.phonopy_calcs import CalcPOP as calc_pop
from gogophono.tools import submission
from gogophono.tools import supersede as supersede_mod
from gogophono.tools import symmetry
from gogophono.tools import tensor_frames
import gogophono.tools.vasp_parse as vp
import gogophono.io_menu.hpc_scripts as hpc
import pandas as pd
import subprocess as sp

from importlib_resources import files

# Cap on how many phonon displacement array tasks run concurrently. The force
# calculations are independent, so they submit as a SLURM job array; this limits
# how many run at once so a large displacement set does not flood the queue with
# whole-node jobs simultaneously.
PHON_ARRAY_MAX_CONCURRENT = 20

# Folder layout under a structure's directory. The numbered folders are the main
# pipeline in order, ending at the thermoelectric figure of merit; QHA is an
# optional side calculation, so it stays unnumbered and out of that sequence.
# Every analysis output lands in the one ANALYSIS_DIR_NAME folder alongside them
# rather than in the calculation folder it came from, grouped by the stage that
# produced it - the stages write similarly named results (mode Grueneisen
# parameters from both the QHA volumes and phono3py, thermal properties from the
# harmonic cell and from each QHA volume), so a single flat folder would make it
# ambiguous which calculation a given file came out of.
#
#   <structure>/0_convergence_test
#               1_structure_optimisation
#               2_phonopy_calcs          harmonic force constants
#               3_phono3py_calcs         anharmonic -> lattice thermal conductivity
#               3_electrical_calcs       elastic, deformation and dielectric
#                                        tensors for AMSET (parallel to phono3py)
#               4_amset_calcs            electronic transport
#               qha_calcs                (optional) thermal expansion
#               analysis/phonons         bands, DOS, thermal properties, irreps
#                       /qha             E-V curve, QHA summary, Grueneisen
#                       /lattice_thermal kappa_lattice
#                       /electrical      elastic / dielectric tensors, AMSET settings
#                       /transport       Seebeck, conductivity, kappa_electronic
#                       /zt              figure of merit
PHON_DIR_NAME = "2_phonopy_calcs"
QHA_DIR_NAME = "qha_calcs"
# QHA folders made before the rename, still read so existing runs are not orphaned
LEGACY_QHA_DIR_NAME = "3_qha_calcs"
# the anharmonic stage, built by gogophono.phono3py_calcs.phono3py_process - it
# inherits this folder's structure, VASP inputs and force constants
PHON3PY_DIR_NAME = "3_phono3py_calcs"
# the electrical property calculations (gogophono.tensors.electrical), Branch B
# of the workflow: numbered 3 as it runs in parallel with phono3py
ELEC_DIR_NAME = "3_electrical_calcs"
# reserved for the stage still to be built out (amset menu)
AMSET_DIR_NAME = "4_amset_calcs"

ANALYSIS_DIR_NAME = "analysis"
# which analysis subfolder each calculation folder's results belong in
ANALYSIS_SUBDIRS = {
    PHON_DIR_NAME: "phonons",
    QHA_DIR_NAME: "qha",
    LEGACY_QHA_DIR_NAME: "qha",
    PHON3PY_DIR_NAME: "lattice_thermal",
    ELEC_DIR_NAME: "electrical",
    AMSET_DIR_NAME: "transport",
}
# the combined figure of merit, which no single calculation folder produces
ZT_SUBDIR = "zt"

## TODO - decide which further phonopy plot flags are worth exposing


def _run_phonopy_setup(cwd, args, action):
    """Run a phonopy setup operation, supporting both phonopy v3 and v4.

    In phonopy v4 the setup operations (displacement generation '-d', symmetry
    analysis '--symmetry', ...) moved from the 'phonopy' command to a dedicated
    'phonopy-init' entry point
    (https://phonopy.github.io/phonopy/migration-v4.html). We try the v4
    'phonopy-init' command first and fall back to the v3 'phonopy' form when
    phonopy-init is not available. ``action`` is a short phrase used in the
    error message. Returns the CompletedProcess on success, or None on failure
    (an error is printed).
    """
    for exe in ("phonopy-init", "phonopy"):
        try:
            return sp.run(
                [exe, *args],
                cwd=cwd,
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            # this entry point isn't installed - try the next one
            continue
        except sp.CalledProcessError as e:
            # phonopy prints its diagnostics to stdout as well as stderr, so
            # combine both - otherwise the real reason for the failure (e.g. a
            # force/displacement count mismatch or an unparseable vasprun.xml)
            # is hidden and only the generic message below is shown.
            output = (e.stdout or "") + (e.stderr or "")
            # a v4 'phonopy' rejects setup operations with a message pointing at
            # phonopy-init; fall through to that rather than reporting failure
            if exe == "phonopy" and "phonopy-init" in output:
                continue
            print(f"ERROR: phonopy failed to {action}.")
            print(output)
            return None
    print(
        f"ERROR: could not {action} - neither 'phonopy-init' (v4) nor "
        "'phonopy' (v3) was found. Is phonopy installed / the anaconda module "
        "loaded?"
    )
    return None


def _valid_disp_values(disp_values, context="supercell"):
    """True when ``disp_values`` is a usable [na, nb, nc] supercell multiplier set.

    Every multiplier must be a positive integer: the k-mesh is divided down by
    these to sample the (larger) supercell equivalently, so a zero raises
    ZeroDivisionError and a negative writes a nonsense KPOINTS file - both before
    phonopy ever sees the bad ``--dim``. Reports the problem and returns False.
    """
    if len(disp_values) != 3 or any(
        not isinstance(n, int) or n < 1 for n in disp_values
    ):
        print(
            f"ERROR: invalid {context} multipliers {list(disp_values)}. "
            "All three axes need a positive whole number (e.g. 2 2 2)."
        )
        return False
    return True


def _run_displacements(cwd, dim_str):
    """Create displaced supercells (setup op; v3/v4 aware, see _run_phonopy_setup)."""
    # --pa=auto, or for an antiferromagnet the magnetic primitive matrix and
    # moments (see symmetry.phonopy_cell_args)
    cell_args = symmetry.phonopy_cell_args(Path(cwd) / "POSCAR")
    args = ["-d", f"--dim={dim_str}", *cell_args, "-c", "POSCAR"]
    return _run_phonopy_setup(cwd, args, "create displaced supercells")


def phonopy_setup(
    disp_values, opt_folder_path, exists, manual_params=None, poscar_path=None
):
    # manual_params is only used on the risky no-optimisation path: a tuple
    # (encut, [ka, kb, kc]) of an un-converged ENCUT and unit-cell KPOINTS mesh
    # supplied by the user. None means the caller has not opted into that path.
    # poscar_path is that path's structure; the menu asks for it before
    # anything is written, and left as None it is asked for here.
    if not _valid_disp_values(disp_values):
        return

    phon_kpoints = []
    parent_folder = Path(opt_folder_path).parent

    # make opt folder
    phon_folder_path = Path(parent_folder / PHON_DIR_NAME)
    os.makedirs(phon_folder_path, exist_ok=True)

    # copy files to simulation folder if optimisation exists
    if exists:
        # copy POSCAR from opt
        opt_poscar_path = Path(opt_folder_path / "POSCAR.Opt")
        phon_poscar_path = Path(phon_folder_path / "POSCAR")
        shutil.copy(opt_poscar_path, phon_poscar_path)
        # copy POTCAR from opt
        potcar_path = Path(opt_folder_path / "POTCAR")
        shutil.copy(potcar_path, phon_folder_path)
        # build the phonon INCAR from the (user-overridable) phonon template
        # rather than inheriting the optimisation INCAR, so force-calc settings
        # can differ from relaxation. The converged ENCUT is carried over from
        # the optimisation; keep the functional in INCAR_phon_* consistent with
        # the optimisation.
        opt_incar_data = vp.parse_incar(opt_folder_path / "INCAR")
        encut = opt_incar_data.get("ENCUT")
        if encut is None:
            # fall back to the POTCAR's recommended cutoff if the opt INCAR
            # somehow lacks ENCUT
            _, encut = vp.get_default_cutoffs_from_potcar(
                phon_folder_path / "POTCAR"
            )
        phon_incar_path = Path(phon_folder_path / "INCAR")
        vp.write_incar(phon_incar_path, encut, "INCAR", "phon")
        # copy KPOINTS from opt - divide by supercell multipliers
        kpoints_path = Path(opt_folder_path / "KPOINTS")
        phon_kpoints_path = Path(phon_folder_path / "KPOINTS")
        # original kpoints
        original_kpoints = vp.parse_k_points(kpoints_path)
        # divide by supercell multipliers (rounded to int)
        for i in range(3):
            k_val = int(original_kpoints[i] / disp_values[i])
            # round to 1 if needed
            if k_val == 0:
                k_val = 1
            # append to list
            phon_kpoints.append(k_val)
        # write new kpoints file
        vp.write_k_points(phon_kpoints_path, phon_kpoints, "KPOINTS")

    else:
        if poscar_path is None:
            print("Choose own POSCAR - risky if not optimised")
            poscar_path = get_file_path("POSCAR for phonopy calc")
        if not validate_file(poscar_path):
            print("POSCAR does not exist. Phonopy setup cannot continue.")
            return
        # place the chosen POSCAR in the phonopy folder - the displacement
        # command below reads it from there
        phon_poscar_path = Path(phon_folder_path / "POSCAR")
        shutil.copy(poscar_path, phon_poscar_path)
        # build a matching POTCAR alongside it in the phonopy folder
        if not vp.create_potcar(phon_poscar_path):
            print("CANNOT CREATE COMPLETE POTCAR. ABORTING")
            return
        # with no prior optimisation there is no INCAR/KPOINTS to inherit
        # (the exists branch copies these from the opt folder). Generate them
        # from user-supplied values if the caller opted in, otherwise leave the
        # folder without them.
        if manual_params is None:
            print(
                "NOTE: no INCAR/KPOINTS generated - add these to "
                f"{phon_folder_path} before submitting force calculations."
            )
        else:
            encut, k_mesh = manual_params
            print(
                "*** WARNING: writing INCAR/KPOINTS from manually supplied "
                "values. These have NOT been convergence tested and the "
                "structure is unrelaxed - phonon frequencies may be unreliable. "
                "***"
            )
            # build the INCAR from the phonon template (already a static
            # single point: IBRION=-1, NSW=0)
            phon_incar_path = Path(phon_folder_path / "INCAR")
            vp.write_incar(phon_incar_path, encut, "INCAR", "phon")
            # the user enters the unit-cell mesh; divide by the supercell
            # multipliers so the (larger) supercell is sampled equivalently,
            # matching the exists branch
            phon_kpoints_path = Path(phon_folder_path / "KPOINTS")
            for i in range(3):
                k_val = int(k_mesh[i] / disp_values[i])
                if k_val == 0:
                    k_val = 1
                phon_kpoints.append(k_val)
            vp.write_k_points(phon_kpoints_path, phon_kpoints, "KPOINTS")

    # NOTE: NCORE in this INCAR still divides the *optimisation* job's rank
    # count. phonopy_forces_submit re-sizes resources from a displacement
    # supercell and resets NCORE accordingly before submitting, so it does not
    # need to be correct here.

    # the displacement command reads POSCAR from the phonopy folder
    phon_poscar_path = Path(phon_folder_path / "POSCAR")
    if not phon_poscar_path.exists():
        print(
            f"ERROR: no POSCAR found in {phon_folder_path}; "
            "cannot create displaced supercells."
        )
        return

    # generate the displaced supercells from the unit cell. --pa=auto lets
    # phonopy determine the primitive axis itself, so this step does not depend
    # on the symmetry/standardisation step having been run first. This writes
    # POSCAR-001..N (one per symmetry-inequivalent displacement) and
    # phonopy_disp.yaml into the phonopy folder.
    dim_str = f"{disp_values[0]} {disp_values[1]} {disp_values[2]}"
    result = _run_displacements(phon_folder_path, dim_str)
    if result is None:
        return

    # phonopy prints the supercell / displacement summary to stdout
    print(result.stdout)

    # count the displacement files produced (POSCAR-001, POSCAR-002, ...)
    disp_files = sorted(
        p
        for p in phon_folder_path.glob("POSCAR-*")
        if p.name.split("-")[-1].isdigit()
    )
    if not disp_files:
        print("ERROR: phonopy did not produce any displaced supercell files.")
        return
    print(
        f"Created {len(disp_files)} displaced supercell(s) in {phon_folder_path}."
    )
    # next: run a VASP single point on each displacement (Force generation,
    # option 2), then collect the forces into FORCE_SETS (option 3)


def supercell_for_target_length(poscar_path, target_length):
    """Supercell multipliers so each axis reaches at least ``target_length`` (A).

    Reads the unit-cell lattice lengths from ``poscar_path`` and returns
    ``[na, nb, nc]`` where ``ni = ceil(target_length / |ai|)`` (never below 1).
    This is the standard way to pick a phonon supercell in high-throughput work:
    a short cell gets a larger multiplier and a long cell a smaller one, so every
    system reaches a comparable real-space force cutoff from a single target. The
    ``--dim`` phonopy uses multiplies the unit cell (the input POSCAR), so sizing
    from the unit-cell lengths gives the supercell's edge lengths directly.

    Returns None if the lattice cannot be read (caller decides how to handle it).
    """
    try:
        lengths = vp.get_lattice_lengths_from_poscar(poscar_path)
    except (OSError, ValueError, StopIteration) as exc:
        print(f"ERROR: could not read lattice from {poscar_path}: {exc}")
        return None
    return [max(1, math.ceil(target_length / length)) for length in lengths]


def reduce_to_primitive(opt_folder_path, exists, tolerance=1e-5, poscar_path=None):
    """Reduce the optimised cell to its primitive cell using phonopy.

    Runs ``phonopy --symmetry`` in the phonopy calc folder. That writes
    ``PPOSCAR`` (the primitive cell) and ``BPOSCAR`` (the standardised
    conventional cell) and prints the detected space group. This should be run
    before creating displaced supercells so the primitive cell / PRIMITIVE_AXIS
    is known when mapping the supercell back.

    Without an optimisation, ``poscar_path`` is the structure to analyse (the
    menu asks for it before anything is written); left as None it is asked for
    here when the phonopy folder has no POSCAR yet.

    Returns the path to the written PPOSCAR, or None on failure.
    """
    # phonopy folder sits alongside the optimisation folder
    parent_folder = Path(opt_folder_path).parent
    phon_folder_path = Path(parent_folder / PHON_DIR_NAME)
    os.makedirs(phon_folder_path, exist_ok=True)

    phon_poscar_path = Path(phon_folder_path / "POSCAR")

    # make sure a POSCAR is in place to analyse
    if exists:
        # copy POSCAR from opt
        opt_poscar_path = Path(opt_folder_path / "POSCAR.Opt")
        shutil.copy(opt_poscar_path, phon_poscar_path)
    elif not phon_poscar_path.exists():
        if poscar_path is None:
            print("Choose own POSCAR - risky if not optimised")
            poscar_path = get_file_path("POSCAR to reduce to primitive")
        if validate_file(poscar_path):
            shutil.copy(poscar_path, phon_poscar_path)
        else:
            print("POSCAR does not exist. Cannot reduce to primitive.")
            return None

    # run phonopy's symmetry finder in the phonopy folder (a v4 setup op); a
    # stored antiferromagnetic order is passed on, so the magnetic symmetry
    # and the magnetic primitive cell are reported
    magmom_args = [
        arg for arg in symmetry.phonopy_cell_args(phon_poscar_path)
        if arg.startswith("--magmom")
    ]
    result = _run_phonopy_setup(
        phon_folder_path,
        ["--symmetry", "-c", "POSCAR", "--tolerance", str(tolerance), *magmom_args],
        "reduce the cell to primitive",
    )
    if result is None:
        return None

    # phonopy prints the space group and cell info to stdout - surface it
    print(result.stdout)

    pposcar_path = Path(phon_folder_path / "PPOSCAR")
    if not pposcar_path.exists():
        print("ERROR: phonopy did not produce a PPOSCAR primitive cell file.")
        return None

    # report the reduction so the user can sanity-check it
    original_atoms = vp.count_atoms(phon_poscar_path)
    primitive_atoms = vp.count_atoms(pposcar_path)
    print(
        f"Primitive cell written to {pposcar_path} "
        f"({original_atoms} -> {primitive_atoms} atoms). "
        "Standardised conventional cell written to BPOSCAR."
    )
    return pposcar_path


def _submit_array_jobs(
    folder, script, job_name, sub_stem, resources, n_tasks, throttle, dry_run
):
    """Write and submit a job array, split into parts if it is too big for one.

    ``script`` is the python driver (it must accept ``--offset=N``, as
    run_phon_sp.py does). When ``n_tasks`` fits in one array (see
    :func:`gogophono.io_menu.hpc_scripts.max_array_size`) this writes the single
    ``<sub_stem>.sub`` it always did; otherwise ``<sub_stem>_partKofN.sub``
    files, each covering its own slice of the tasks and sharing the
    concurrency cap. Returns the list of job-script paths, or None if a script
    could not be written or the scheduler refused one of them (a dry run counts
    as success: the scripts are written and nothing was refused).
    """
    parts = _write_array_scripts(
        folder, script, job_name, sub_stem, resources, n_tasks, throttle
    )
    if parts is None:
        return None
    return _submit_array_parts(parts, dry_run)


def _write_array_scripts(
    folder, script, job_name, sub_stem, resources, n_tasks, throttle
):
    """Write the job-array script(s) for ``n_tasks`` tasks (see
    :func:`_submit_array_jobs`), without submitting them.

    Returns ``[(path, offset, size, throttle), ...]``, one per part - its task
    i handles item ``offset + i`` - or None if a script could not be written.
    """
    limit = hpc.max_array_size()
    chunks = hpc.array_chunks(n_tasks, limit, throttle)
    n_parts = len(chunks)
    parts = []
    for part, (offset, size, chunk_throttle) in enumerate(chunks, 1):
        job_type = script if offset == 0 else f"{script} --offset={offset}"
        name = (
            f"{sub_stem}.sub" if n_parts == 1 else f"{sub_stem}_part{part}of{n_parts}.sub"
        )
        contents = hpc.write_job_script(
            job_type,
            job_name,
            resources.cores,
            resources.time,
            resources.nodes,
            array_size=size,
            array_throttle=chunk_throttle,
        )
        if contents is None:
            # write_job_script already reported why; never submit a "None" script
            return None
        path = Path(folder) / name
        with open(path, "w") as jobscript:
            jobscript.write(contents)
        parts.append((path, offset, size, chunk_throttle))

    if n_parts > 1:
        print(
            f"NOTE: {n_tasks} tasks exceed the {limit}-task array limit, so they "
            f"are split into {n_parts} arrays of ~{chunks[0][1]} (each capped at "
            f"{chunks[0][2]} running, {n_parts * (chunks[0][2] or 0)} in total). "
            "Raise hpc.max_array_size in workflow_config.yaml if this cluster "
            "allows bigger arrays."
        )
    return parts


def _submit_array_parts(parts, dry_run, indices=None):
    """Submit the job-array parts from :func:`_write_array_scripts` (or
    :func:`_existing_array_parts`).

    With ``indices`` (1-based items, counted over the whole set) only those
    tasks run: each part holding some of them is submitted with its array
    range overridden (:func:`hpc.array_override_args`), and the others are
    not submitted. Returns the paths submitted, or None if the scheduler
    refused one.
    """
    submitted, results = [], []
    # every part is submitted even if an earlier one was refused, so the
    # scheduler's reasons are all reported in one go
    for path, offset, size, throttle in parts:
        if indices is None:
            results.append(_submit_or_dry(path, dry_run))
        else:
            local = [i - offset for i in indices if offset < i <= offset + size]
            if not local:
                continue
            extra = hpc.array_override_args(local, throttle)
            results.append(_submit_or_dry(path, dry_run, extra))
        submitted.append(path)
    if any(result is False for result in results):
        return None
    return submitted


def _submit_or_dry(sub_job_path, dry_run, extra_args=()):
    """Submit a job script, or in dry-run mode report it without submitting.

    Dry-run leaves all the prepared inputs (folders, INCAR/KPOINTS, job scripts,
    displacements) in place for inspection but never queues anything, so a setup
    can be validated without spending HPC time. ``extra_args`` go on the submit
    command line (see :func:`hpc.submit_job`). Returns False when a real
    submission was refused, True otherwise.
    """
    # every outcome is recorded beside the script, so a re-run of the batch step
    # can tell a queued job from one that was only prepared (tools/submission.py)
    if dry_run:
        detail = f" (with {' '.join(extra_args)})" if extra_args else ""
        print(f"[DRY RUN] prepared but not submitted: {sub_job_path}{detail}")
        # a dry-run resubmission leaves the record of the real submission alone
        if not extra_args:
            submission.record_submission(sub_job_path, False, dry_run=True)
        return True
    result = (
        hpc.submit_job(sub_job_path, extra_args) if extra_args
        else hpc.submit_job(sub_job_path)
    )
    queued = result is not False
    submission.record_submission(sub_job_path, queued, job_id=hpc.job_id_of(result))
    return queued


def phonopy_forces_submit(
    opt_folder_path, resources=hpc.JobResources(12, "1-0", 1), dry_run=False
):
    """Submit static single-point VASP calculations for every phonopy displacement.

    For each displaced supercell (POSCAR-XXX) produced by :func:`phonopy_setup`,
    VASP is run once at the displaced geometry (forced static with IBRION=-1,
    NSW=0) inside its own disp-XXX subfolder. A single job script drives all of
    them via the run_phon_sp.py template; the forces are collected into
    FORCE_SETS afterwards (Force generation, option 3). Returns True when the
    job(s) were queued (or prepared, in a dry run).
    """
    # phonopy folder sits alongside the optimisation folder
    parent_folder = Path(opt_folder_path).parent
    phon_folder_path = Path(parent_folder / PHON_DIR_NAME)

    if not phon_folder_path.is_dir():
        print(
            f"ERROR: phonopy folder {phon_folder_path} not found. "
            "Create displaced supercells first (Force generation, option 1)."
        )
        return

    # displacement supercells produced by 'phonopy -d'
    disp_files = sorted(
        p
        for p in phon_folder_path.glob("POSCAR-*")
        if p.name.split("-")[-1].isdigit()
    )
    if not disp_files:
        print(
            "ERROR: no displacement files (POSCAR-XXX) in "
            f"{phon_folder_path}. Create displaced supercells first "
            "(Force generation, option 1)."
        )
        return

    # shared VASP inputs must be present
    missing = [
        name
        for name in ("INCAR", "POTCAR", "KPOINTS")
        if not (phon_folder_path / name).exists()
    ]
    if missing:
        print(
            f"ERROR: missing VASP input(s) {missing} in {phon_folder_path}. "
            "Add them before submitting force calculations."
        )
        return

    resources = prepare_force_inputs(phon_folder_path, disp_files, resources)

    # write and submit the job script. Each displacement is an independent
    # static run, so submit them as a SLURM job array (one task per
    # displacement) rather than looping serially in a single allocation: they
    # run concurrently, each needing only a single-displacement walltime, with
    # concurrency capped by PHON_ARRAY_MAX_CONCURRENT.
    # A set larger than the scheduler's array limit is split into several arrays
    # (see _submit_array_jobs).
    n_disp = len(disp_files)
    print(
        f"Submitting {n_disp} displacement single-point calculation(s) as a job "
        f"array (max {PHON_ARRAY_MAX_CONCURRENT} running concurrently)."
    )
    paths = _submit_array_jobs(
        phon_folder_path,
        "run_phon_sp.py",
        PHON_FORCES_JOB_NAME,
        PHON_FORCES_SUB_STEM,
        resources,
        n_disp,
        PHON_ARRAY_MAX_CONCURRENT,
        dry_run,
    )
    return paths is not None


# the harmonic force runs' job name and job-script name stem (the scripts are
# <stem>.sub, or <stem>_partKofN.sub when the set is split)
PHON_FORCES_JOB_NAME = "VASP_phon_sp"
PHON_FORCES_SUB_STEM = "phonopy_forces_VASP"
# the driver every displacement force run uses (harmonic and pair alike)
FORCE_RUN_DRIVER = "run_phon_sp.py"


def displacement_files(folder):
    """The displaced supercells (POSCAR-<digits>) in ``folder``, in the order
    run_phon_sp.py numbers its array tasks: task i runs the i-th of them."""
    return sorted(
        p for p in Path(folder).glob("POSCAR-*") if p.name.split("-")[-1].isdigit()
    )


def prepare_force_inputs(folder, disp_files, resources):
    """Make ``folder``'s shared INCAR right for its displacement force runs,
    and copy in the run_phon_sp.py driver. Returns the resources, sized from a
    displacement supercell when they are auto-configured.
    """
    # force a static single point at the displaced geometry: IBRION=-1 and
    # NSW=0 compute forces without moving any atoms
    incar_path = Path(folder) / "INCAR"
    vp.incar_change(incar_path, ["IBRION", "NSW"], [-1, 0])

    # the shared INCAR's MAGMOM was seeded from the unit cell, but these runs
    # use the larger displaced supercells - a MAGMOM whose entry count does not
    # match the supercell's NIONS makes VASP fall back to defaults (or abort on
    # some builds). Whenever MAGMOM is present it must match the supercell, so
    # rewrite it unconditionally from a displacement supercell (all displacements
    # share the same composition/ordering); check_magnetic returns a full
    # per-atom list regardless of whether it flags the system magnetic.
    if "MAGMOM" in vp.parse_incar(incar_path):
        magmom = vp.supercell_magmom(Path(folder) / "POSCAR", disp_files[0])
        vp.incar_change(incar_path, ["MAGMOM"], [vp.format_magmom(magmom)])

    # size cores/nodes from a displacement supercell (all are the same size) -
    # the supercell is much larger than the unit cell, so inheriting the
    # optimisation's resources would under-provision. No-op unless auto mode.
    resources = hpc.resolve_resources_for_poscar(resources, disp_files[0])

    # keep NCORE consistent with the (possibly auto-sized) total rank count and
    # drop any inherited NPAR (VASP honours only one of the two)
    vp.incar_change(
        incar_path,
        ["NCORE", "NPAR"],
        [hpc.compute_ncore(resources.cores, resources.nodes), None],
    )

    _copy_force_driver(folder)
    return resources


def _copy_force_driver(folder):
    """Copy the python driver that runs VASP for each displacement."""
    template = files("gogophono") / "templates" / "python_jobs" / FORCE_RUN_DRIVER
    shutil.copy(Path(template), folder)


# --- Resubmitting unfinished displacement force runs --------------------------
# A force-run array can stop part way: a walltime or memory kill, a node
# failure, a cancelled job, or a split array whose later part was refused. The
# finished runs are kept and only the others are resubmitted, as the same
# array tasks: run_phon_sp.py maps task i to the i-th displacement and skips
# one whose OUTCAR has already finished.

_QUERY_QUEUE = object()
# a job script's own array range ('#SBATCH --array=1-N%K' or SGE's
# '#$ -t 1-N' and '#$ -tc K'), and the offset a later part's driver is given
_ARRAY_RANGE = re.compile(r"^#(?:SBATCH\s+--array=|\$\s+-t\s+)1-(\d+)(?:%(\d+))?", re.M)
_SGE_THROTTLE = re.compile(r"^#\$\s+-tc\s+(\d+)", re.M)
_DRIVER_OFFSET = re.compile(r"--offset=(\d+)")


def force_run_report(folder):
    """Where the displacement force runs in ``folder`` stand.

    Returns a dict:

        n_disp     number of displaced supercells (POSCAR-<digits>)
        missing    1-based array-task indices (see :func:`displacement_files`)
                   of the runs whose OUTCAR has not finished
        started    those of them with a run folder (disp-<digits>)
        failed     those of them whose run shows a failure
        timed_out  True when a log in ``folder`` says a task ran out of time
    """
    from gogophono.workflow import status_report as sr

    folder = Path(folder)
    disp_files = displacement_files(folder)
    missing, started, failed = [], [], []
    for i, disp in enumerate(disp_files, 1):
        run_dir = folder / f"disp-{disp.name.split('-')[-1]}"
        if vp.outcar_complete(run_dir / "OUTCAR"):
            continue
        missing.append(i)
        if run_dir.is_dir():
            started.append(i)
            if sr.run_state(run_dir) == "failed":
                failed.append(i)
    timed_out = any(
        "due to time limit" in sr._file_tail_lower(log) for log in sr.failure_logs(folder)
    )
    return {
        "n_disp": len(disp_files),
        "missing": missing,
        "started": started,
        "failed": failed,
        "timed_out": timed_out,
    }


def describe_force_runs(report):
    """A line on the unfinished runs of a :func:`force_run_report`."""
    n_missing, n_disp = len(report["missing"]), report["n_disp"]
    n_started, n_failed = len(report["started"]), len(report["failed"])
    detail = []
    if n_failed:
        detail.append(f"{n_failed} failed")
    if n_started - n_failed:
        detail.append(f"{n_started - n_failed} started but unfinished")
    if n_missing - n_started:
        detail.append(f"{n_missing - n_started} never started")
    text = f"{n_disp - n_missing}/{n_disp} finished"
    if detail:
        text += "; " + ", ".join(detail)
    if report["timed_out"]:
        text += "; some ran out of time"
    return text


def force_scripts(folder, sub_stem):
    """The force-run job scripts in ``folder`` (``<sub_stem>*.sub``)."""
    return sorted(Path(folder).glob(f"{sub_stem}*.sub"))


def _existing_array_parts(folder, sub_stem, n_tasks, throttle):
    """The parts of an array already written to ``folder``, read from its job
    scripts as :func:`_write_array_scripts` returns them, or None when they
    cannot be read (none, or overlapping - stale scripts of an earlier split).

    A script with no array range (written before force runs were arrays) runs
    every task from its offset on.
    """
    parts = []
    for path in force_scripts(folder, sub_stem):
        try:
            text = path.read_text(errors="replace")
        except OSError:
            return None
        offset = _DRIVER_OFFSET.search(text)
        offset = int(offset.group(1)) if offset else 0
        span = _ARRAY_RANGE.search(text)
        size = int(span.group(1)) if span else n_tasks - offset
        own = (span and span.group(2)) or (
            (m := _SGE_THROTTLE.search(text)) and m.group(1)
        )
        parts.append((path, offset, size, int(own) if own else throttle))
    parts.sort(key=lambda part: part[1])
    for (_, offset, size, _), (_, next_offset, _, _) in zip(parts, parts[1:]):
        if offset + size > next_offset:
            return None
    return parts or None


def _set_aside_unfinished_runs(folder, run_dirs):
    """Move the unfinished run folders ``run_dirs`` and the failure logs in
    ``folder`` into ``failed_logs/<date-time>/``, so the resubmitted runs
    start clean and the progress report judges them by their own output. The
    old files are kept for reference. Returns that folder, or None when there
    was nothing to move."""
    import datetime
    from gogophono.convergence.conv_process import FAILED_LOGS_DIR_NAME
    from gogophono.workflow import status_report as sr

    folder = Path(folder)
    moving = [d for d in run_dirs if d.is_dir()] + sr.failure_logs(folder)
    if not moving:
        return None
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    target = folder / FAILED_LOGS_DIR_NAME / stamp
    target.mkdir(parents=True, exist_ok=True)
    for path in moving:
        path.rename(target / path.name)
    return target


def resubmit_force_runs(
    folder, job_name, sub_stem, throttle, resources=None, dry_run=False,
    queue=_QUERY_QUEUE,
):
    """Resubmit the displacement force runs in ``folder`` that have not
    finished: failed ones, ones stopped part way and ones that never started.

    Finished runs are kept; only the array tasks of the others are submitted.
    With ``resources`` None the existing job scripts are submitted as they
    are; otherwise they are rewritten for ``resources`` first (more walltime
    after a walltime kill, say), with the INCAR's NCORE to match. Unfinished
    run folders and failure logs are moved into ``failed_logs/`` (not in a dry
    run).

    A folder with a job still in the SLURM queue is left alone. ``queue`` is
    :func:`hpc.queued_jobs`'s answer, for a caller resubmitting many folders;
    by default the queue is asked here. Returns True when the runs were queued
    (or, in a dry run, would have been).
    """
    folder = Path(folder)
    disp_files = displacement_files(folder)
    if not disp_files:
        print(f"No displaced supercells (POSCAR-XXX) in {folder} - nothing to resubmit.")
        return False
    report = force_run_report(folder)
    missing, n_disp = report["missing"], report["n_disp"]
    if not missing:
        print(f"All {n_disp} force runs in {folder} have finished - nothing to resubmit.")
        return False

    if queue is _QUERY_QUEUE:
        queue = hpc.queued_jobs()
    in_queue = hpc.jobs_in(folder, queue)
    if in_queue:
        print(
            f"{folder}: still in the queue (job {', '.join(in_queue)}) - not "
            "resubmitted. Cancel it first (scancel) to resubmit."
        )
        return False

    if resources is not None:
        resources = prepare_force_inputs(folder, disp_files, resources)
        stale = force_scripts(folder, sub_stem)
        parts = _write_array_scripts(
            folder, FORCE_RUN_DRIVER, job_name, sub_stem, resources, n_disp, throttle
        )
        if parts is None:
            return False
        # scripts of an earlier split that this one no longer has would overlap
        written = {part[0] for part in parts}
        for path in stale:
            if path not in written:
                path.unlink()
    else:
        parts = _existing_array_parts(folder, sub_stem, n_disp, throttle)
        if parts is None:
            print(
                f"{folder}: no usable force-run job script ({sub_stem}*.sub) to "
                "resubmit - give job resources to write new ones."
            )
            return False
        uncovered = [
            i for i in missing
            if not any(off < i <= off + size for _, off, size, _ in parts)
        ]
        if uncovered:
            print(
                f"{folder}: the job scripts do not cover task(s) "
                f"{hpc.index_ranges(uncovered)} of {n_disp} - give job resources "
                "to write new ones."
            )
            return False
        _copy_force_driver(folder)

    print(
        f"{folder}: resubmitting {len(missing)} of {n_disp} force runs "
        f"({describe_force_runs(report)}); the finished ones are kept."
    )
    if not dry_run:
        moved = _set_aside_unfinished_runs(
            folder,
            [folder / f"disp-{disp_files[i - 1].name.split('-')[-1]}"
             for i in report["started"]],
        )
        if moved is not None:
            print(f"  Unfinished runs and failure logs moved to {moved}")
    return _submit_array_parts(parts, dry_run, missing) is not None


def phonopy_forces_resubmit(
    phon_folder_path, resources=None, dry_run=False, queue=_QUERY_QUEUE
):
    """Resubmit the harmonic force runs that have not finished (see
    :func:`resubmit_force_runs`)."""
    return resubmit_force_runs(
        phon_folder_path, PHON_FORCES_JOB_NAME, PHON_FORCES_SUB_STEM,
        PHON_ARRAY_MAX_CONCURRENT, resources, dry_run, queue,
    )


def phonopy_force_sets(opt_folder_path):
    """Collect the displacement forces into a FORCE_SETS file.

    Runs ``phonopy -f disp-001/vasprun.xml disp-002/vasprun.xml ...`` in the
    phonopy folder. phonopy reads the displacements from phonopy_disp.yaml and
    the forces from each completed single point, writing FORCE_SETS (the input
    to the force constants / band calculation). It also prints the residual
    drift force per displacement, which is a useful symmetry sanity check.

    Returns the path to FORCE_SETS, or None on failure.
    """
    # phonopy folder sits alongside the optimisation folder
    parent_folder = Path(opt_folder_path).parent
    phon_folder_path = Path(parent_folder / PHON_DIR_NAME)

    if not phon_folder_path.is_dir():
        print(
            f"ERROR: phonopy folder {phon_folder_path} not found. "
            "Create displaced supercells first (Force generation, option 1)."
        )
        return None

    # phonopy needs the displacement dataset it wrote at displacement time
    if not (phon_folder_path / "phonopy_disp.yaml").exists():
        print(
            "ERROR: phonopy_disp.yaml not found in "
            f"{phon_folder_path}. Create displaced supercells first "
            "(Force generation, option 1)."
        )
        return None

    # one vasprun.xml per displacement folder, in displacement order
    disp_dirs = sorted(
        d
        for d in phon_folder_path.glob("disp-*")
        if d.is_dir() and d.name.split("-")[-1].isdigit()
    )
    # use absolute paths: phonopy runs with cwd=phon_folder_path, so a relative
    # path that still contains the '2_phonopy_calcs' prefix (which happens when
    # opt_folder_path is relative) would be resolved inside that folder again and
    # reported as "not found". Resolving decouples the args from phonopy's cwd.
    vasprun_files = [
        str((d / "vasprun.xml").resolve())
        for d in disp_dirs
        if (d / "vasprun.xml").exists()
    ]
    if not vasprun_files:
        print(
            "ERROR: no disp-XXX/vasprun.xml files found in "
            f"{phon_folder_path}. Run the force calculations first "
            "(Force generation, option 2)."
        )
        return None

    # warn if some displacements are missing a result - phonopy will reject a
    # count that does not match phonopy_disp.yaml, but flag it early with context
    n_disp = len(
        [
            p
            for p in phon_folder_path.glob("POSCAR-*")
            if p.name.split("-")[-1].isdigit()
        ]
    )
    if n_disp and len(vasprun_files) != n_disp:
        print(
            f"WARNING: found {len(vasprun_files)} vasprun.xml file(s) but "
            f"{n_disp} displacement(s). Some force calculations may not have "
            "finished - FORCE_SETS will be incomplete or rejected."
        )

    # run the force collection in the phonopy folder. In phonopy v4 the '-f'
    # operation moved from 'phonopy' to 'phonopy-init' (like '-d'/'--symmetry'),
    # so go through the v3/v4-aware helper rather than calling 'phonopy' directly.
    result = _run_phonopy_setup(
        phon_folder_path, ["-f", *vasprun_files], "create FORCE_SETS"
    )
    if result is None:
        return None

    # phonopy prints the per-displacement drift forces to stdout - surface them
    print(result.stdout)

    force_sets_path = Path(phon_folder_path / "FORCE_SETS")
    if not force_sets_path.exists():
        print("ERROR: phonopy did not produce a FORCE_SETS file.")
        return None

    print(
        f"FORCE_SETS written to {force_sets_path} "
        f"from {len(vasprun_files)} displacement(s)."
    )
    return force_sets_path


def _phon_folder(opt_folder_path):
    """The 2_phonopy_calcs folder that sits alongside the optimisation folder."""
    return Path(Path(opt_folder_path).parent / PHON_DIR_NAME)


# Where a structure's first optimisation lives (opt_process.opt_setup).
OPT_DIR_NAME = "1_structure_optimisation"


def working_folder_opt_path(working_folder):
    """Stand-in optimisation path for a structure folder with no optimisation.

    Every stage places its folder alongside the optimisation (opt_path.parent /
    2_phonopy_calcs, ...). With no optimisation the menus used to pass the
    working folder itself, which put those folders one level UP - beside the
    structure folder instead of inside it. Pointing at where the optimisation
    would be (<working>/1_structure_optimisation) puts them inside the working
    folder, next to where the optimisation will go if one is run later. The
    path need not exist: the no-optimisation routes never read from it, and
    the readers that might (band gap, KPOINTS) treat a missing folder as
    "nothing there".
    """
    return Path(working_folder) / OPT_DIR_NAME


def _analysis_folder(opt_folder_path, subfolder=None):
    """The analysis folder that sits alongside the calculation folders.

    One folder per structure holds every analysis output, whichever calculation
    produced it, so results are read from one place instead of being hunted for
    inside 2_phonopy_calcs, qha_calcs and the rest. ``subfolder`` selects the
    stage's group within it (see :data:`ANALYSIS_SUBDIRS`); omit it for the
    analysis folder itself.
    """
    base = Path(Path(opt_folder_path).parent / ANALYSIS_DIR_NAME)
    return base / subfolder if subfolder else base


def _first_existing(*candidates):
    """The first candidate path that exists, or the first one if none do.

    Used to read results written by an earlier layout without losing the new
    path in the error message when nothing is found at all.
    """
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _phonon_thermal_yaml(opt_folder_path):
    """thermal_properties.yaml for a structure, across the layouts that shipped."""
    phon = _phon_folder(opt_folder_path)
    return _first_existing(
        _analysis_folder(opt_folder_path, "phonons") / "thermal_properties.yaml",
        # earlier layouts: a flat analysis folder, analysis/ nested inside the
        # phonopy folder, or the file left in the phonopy folder itself
        _analysis_folder(opt_folder_path) / "thermal_properties.yaml",
        phon / ANALYSIS_DIR_NAME / "thermal_properties.yaml",
        phon / "thermal_properties.yaml",
    )


def _relocate_to_analysis(source_folder, names):
    """Move produced post-processing artifacts into the structure's ``analysis/``.

    phonopy writes its plots and data (band.pdf, total_dos.dat, ...) into the
    folder it runs in, which clutters the calculation folder alongside the inputs.
    ``source_folder`` is that calculation folder (2_phonopy_calcs, qha_calcs, ...);
    the outputs are collected into the ``analysis/`` folder beside it, under the
    subfolder for that stage (:data:`ANALYSIS_SUBDIRS`). Names that were not
    produced are skipped and an existing destination is overwritten. Returns the
    analysis directory. Best-effort: a move failure is reported but never aborts
    the caller.
    """
    source = Path(source_folder)
    analysis_dir = source.parent / ANALYSIS_DIR_NAME
    subfolder = ANALYSIS_SUBDIRS.get(source.name)
    if subfolder:
        analysis_dir = analysis_dir / subfolder
    analysis_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = Path(source_folder) / name
        if not src.exists():
            continue
        dest = analysis_dir / name
        try:
            if dest.exists():
                dest.unlink()
            shutil.move(str(src), str(dest))
        except Exception as exc:
            print(f"(could not move {name} into analysis/: {exc})")
    return analysis_dir


def _require_postprocess_inputs(phon_folder_path):
    """Check the folder, phonopy_disp.yaml and FORCE_SETS are all present.

    These are what phonopy-load needs to rebuild the force constants for any
    post-processing (bands, DOS, thermal properties). Returns True if ready.
    """
    if not phon_folder_path.is_dir():
        print(
            f"ERROR: phonopy folder {phon_folder_path} not found. "
            "Create displaced supercells first (Force generation, option 1)."
        )
        return False
    if not (phon_folder_path / "phonopy_disp.yaml").exists():
        print(
            "ERROR: phonopy_disp.yaml not found in "
            f"{phon_folder_path}. Create displaced supercells first "
            "(Force generation, option 1)."
        )
        return False
    if not (phon_folder_path / "FORCE_SETS").exists():
        print(
            "ERROR: FORCE_SETS not found in "
            f"{phon_folder_path}. Create force sets first "
            "(Force generation, option 3)."
        )
        return False
    return True


# Whether the phonopy-load CLI accepts the '--nac' flag. In phonopy v3 the flag
# is how the non-analytical term correction is switched on; v4 removed it and
# enables NAC automatically whenever a BORN file is present
# (https://phonopy.github.io/phonopy/migration-v4.html), rejecting the flag
# outright - which would otherwise fail every post-processing step the moment a
# BORN file exists. Seeded from the presence of 'phonopy-init' (a v4-only entry
# point) and corrected from phonopy's own error message on first use.
_NAC_FLAG_SUPPORTED = None


def _nac_flag_supported():
    """True when this phonopy's CLI still takes '--nac' (i.e. v3)."""
    global _NAC_FLAG_SUPPORTED
    if _NAC_FLAG_SUPPORTED is None:
        # 'phonopy-init' only exists from v4 on, where '--nac' was removed
        _NAC_FLAG_SUPPORTED = shutil.which("phonopy-init") is None
    return _NAC_FLAG_SUPPORTED


def _phonopy_post_command():
    """The command that post-processes a phonopy_disp.yaml on this install.

    phonopy v4 split its command line: setup moved to 'phonopy-init' and plain
    'phonopy' took over from 'phonopy-load', which v4 keeps only as a deprecated
    alias that warns on every call. Before v4, plain 'phonopy' does not read a
    phonopy_disp.yaml this way, so 'phonopy-load' is the command there. The
    version comes from the same check as the '--nac' flag (v4 removed both).
    """
    return "phonopy-load" if _nac_flag_supported() else "phonopy"


def _run_phonopy_load(phon_folder_path, args, action):
    """Run ``phonopy phonopy_disp.yaml <args>`` (``phonopy-load`` before v4).

    This rebuilds the force constants from phonopy_disp.yaml + FORCE_SETS, so
    the supercell size and primitive axis do not need to be re-specified (see
    :func:`_phonopy_post_command` for which command the install takes). The
    non-analytical term correction is switched on when a BORN file is present:
    explicitly with '--nac' on phonopy v3, automatically (and without the flag,
    which v4 removed) from v4 on. Plotting runs headless (matplotlib Agg backend)
    so it works over SSH without a display. Returns phonopy's stdout, or None on
    failure.
    """
    global _NAC_FLAG_SUPPORTED

    # force a non-interactive matplotlib backend for the -p/-s plotting
    env = dict(os.environ, MPLBACKEND="Agg")
    # LO-TO splitting is applied whenever Born charges / dielectric are available.
    # phonopy v4 reads any BORN in the folder, so a broken one fails every run:
    # say what is wrong with it rather than leave phonopy's traceback to explain
    problem = born_problem(phon_folder_path / "BORN")
    if problem not in (None, "not found"):
        print(
            f"ERROR: cannot {action}: the BORN file in {phon_folder_path} is "
            f"unreadable ({problem}). Build it again from the dielectric run "
            "(Workflow 4 > 2, or the BORN menu, option 3)."
        )
        return None
    born_exists = problem is None

    while True:
        cmd = [_phonopy_post_command(), "phonopy_disp.yaml"]
        if born_exists and _nac_flag_supported():
            cmd.append("--nac")
        cmd += args

        try:
            result = sp.run(
                cmd,
                cwd=phon_folder_path,
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
        except FileNotFoundError:
            if cmd[0] == "phonopy-load":
                # no phonopy-load: a phonopy newer than the guess (one that has
                # dropped the alias) - use plain 'phonopy', as v4 does
                _NAC_FLAG_SUPPORTED = False
                continue
            print(
                f"ERROR: '{cmd[0]}' command not found. "
                "Is phonopy installed / the anaconda module loaded?"
            )
            return None
        except sp.CalledProcessError as e:
            # phonopy writes its diagnostics to stdout as well as stderr, so
            # combine both - otherwise the real reason for the failure is hidden.
            output = (e.stdout or "") + (e.stderr or "")
            # a phonopy that rejects '--nac' is newer than the seed guess made:
            # record that and retry without it (NAC still applies, automatically)
            if "--nac" in cmd and "'--nac' was removed" in output:
                _NAC_FLAG_SUPPORTED = False
                continue
            print(f"ERROR: phonopy failed to {action}.")
            print(output)
            return None

        print(result.stdout)
        return result.stdout


def phonopy_force_constants(opt_folder_path):
    """Write the force constants from FORCE_SETS as FORCE_CONSTANTS and hdf5.

    Runs ``phonopy-load phonopy_disp.yaml --writefc`` (text ``FORCE_CONSTANTS``)
    and ``phonopy-load phonopy_disp.yaml --writefc --hdf5``
    (``force_constants.hdf5``). phonopy-load rebuilds the force constants from
    phonopy_disp.yaml + FORCE_SETS, so both files hold the same data in the two
    formats that phonopy and downstream tools accept (the HDF5 form is faster to
    read for large supercells). Returns the ``(FORCE_CONSTANTS,
    force_constants.hdf5)`` paths, or None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    # text FORCE_CONSTANTS (default format)
    if _run_phonopy_load(phon, ["--writefc"], "write FORCE_CONSTANTS") is None:
        return None
    fc_text = Path(phon / "FORCE_CONSTANTS")
    if not fc_text.exists():
        print("ERROR: phonopy did not produce FORCE_CONSTANTS.")
        return None

    # HDF5 force_constants.hdf5 (--hdf5 switches the force-constants I/O format)
    if _run_phonopy_load(
        phon, ["--writefc", "--hdf5"], "write force_constants.hdf5"
    ) is None:
        return None
    fc_hdf5 = Path(phon / "force_constants.hdf5")
    if not fc_hdf5.exists():
        print("ERROR: phonopy did not produce force_constants.hdf5.")
        return None

    print(f"Force constants written to {fc_text} (text) and {fc_hdf5} (HDF5).")
    return fc_text, fc_hdf5


def _mesh_args(mesh):
    """phonopy-load --mesh arguments (nargs='+').

    ``mesh`` is either an explicit 3-element mesh (e.g. ``(20, 20, 20)``) or a
    single number, which phonopy interprets as a mesh-density *length* l and
    expands per structure from its own reciprocal lattice (n_i ~ l * |b_i|).
    The single-number form lets one density suit a batch of differently sized
    cells; the explicit form applies the same mesh regardless of cell size.
    """
    if isinstance(mesh, (int, float)):
        return ["--mesh", str(mesh)]
    return ["--mesh", str(mesh[0]), str(mesh[1]), str(mesh[2])]


def _dat_to_csv(dat_path):
    """Convert a phonopy whitespace ``.dat`` file (DOS/PDOS) to a sibling CSV.

    phonopy writes total_dos.dat / projected_dos.dat as space-separated columns
    with an optional ``#`` header. The first column is the frequency; the rest
    are DOS values (one column for the total DOS, one per atom group for the
    PDOS). Returns the csv path, or None on failure. Best-effort: a failure here
    never blocks the plot that produced the .dat file.
    """
    dat_path = Path(dat_path)
    try:
        rows = []
        with open(dat_path, "r") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                rows.append([float(tok) for tok in stripped.split()])
        if not rows:
            return None
        n_cols = len(rows[0])
        columns = ["frequency_THz"] + (
            ["dos"]
            if n_cols == 2
            else [f"pdos_{i}" for i in range(1, n_cols)]
        )
        df = pd.DataFrame(rows, columns=columns)
        csv_path = dat_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path
    except Exception as exc:
        print(f"(could not write CSV for {dat_path.name}: {exc})")
        return None


def _thermal_yaml_to_csv(yaml_path):
    """Convert thermal_properties.yaml to a CSV of the T-dependent quantities.

    Columns: temperature (K), Helmholtz free energy (kJ/mol), entropy (J/K/mol)
    and constant-volume heat capacity (J/K/mol). Returns the csv path, or None.
    """
    yaml_path = Path(yaml_path)
    try:
        import yaml

        with open(yaml_path, "r") as handle:
            data = yaml.safe_load(handle)
        entries = data.get("thermal_properties", [])
        if not entries:
            return None
        # phonopy reports the free energy in kJ/mol; also give it in eV (per the
        # same cell) so it plots directly in the units the lattice energy uses
        from gogophono.tools.lattice_energy import EV_TO_KJ_MOL

        free_kjmol = [e["free_energy"] for e in entries]
        df = pd.DataFrame(
            {
                "temperature_K": [e["temperature"] for e in entries],
                "free_energy_kJ_per_mol": free_kjmol,
                "free_energy_eV": [f / EV_TO_KJ_MOL for f in free_kjmol],
                "entropy_J_per_K_per_mol": [e["entropy"] for e in entries],
                "heat_capacity_J_per_K_per_mol": [e["heat_capacity"] for e in entries],
            }
        )
        csv_path = yaml_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path
    except Exception as exc:
        print(f"(could not write CSV for {yaml_path.name}: {exc})")
        return None


def _band_yaml_to_csv(yaml_path):
    """Convert band.yaml to a CSV of frequencies along the band path.

    One row per q-point: the path distance followed by every band frequency
    (THz). Returns the csv path, or None on failure.
    """
    yaml_path = Path(yaml_path)
    try:
        import yaml

        with open(yaml_path, "r") as handle:
            data = yaml.safe_load(handle)
        phonons = data.get("phonon", [])
        if not phonons:
            return None
        rows = []
        for point in phonons:
            freqs = [band["frequency"] for band in point.get("band", [])]
            rows.append([point.get("distance")] + freqs)
        n_bands = max(len(r) - 1 for r in rows)
        columns = ["distance"] + [f"band_{i}_THz" for i in range(1, n_bands + 1)]
        df = pd.DataFrame(rows, columns=columns)
        csv_path = yaml_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path
    except Exception as exc:
        print(f"(could not write CSV for {yaml_path.name}: {exc})")
        return None


# Below this (THz) a mode is called imaginary. The three acoustic branches sit at
# ~0 at Gamma and dip marginally negative purely from numerics, so zero itself
# would flag every structure.
IMAGINARY_TOL_THZ = 0.05

# Density of the automatic stability mesh, in phonopy's length convention: about
# length * |b_i| points along reciprocal axis i (|b_i| without the 2*pi). 60 A
# gives ~15 points per axis on a 4 A cubic cell and ~6 on a 10 A one. The check is
# a Fourier interpolation (no DFT), so this only sets how finely the zone is
# scanned - the supercell sets how trustworthy each frequency is.
STABILITY_MESH_LENGTH = 60.0

# A soft mode near (not at) Gamma shallower than this (THz) is most likely the
# acoustic branches dipping from numerical noise rather than a real instability.
SMALL_DIP_THZ = 0.3

# How close to Gamma (in reduced coordinates, every axis) counts as "near Gamma".
NEAR_GAMMA_Q = 0.15


def _supercell_in_primitive(primitive_lattice, supercell_lattice):
    """The supercell's lattice vectors in units of the primitive cell's (rows).

    Both lattices are row-vector matrices (phonopy's ``cell``). Works for any
    primitive/supercell pair, including a conventional supercell of an fcc/bcc
    primitive cell, whose supercell matrix is not diagonal in the primitive basis.
    """
    import numpy as np

    smat = np.asarray(supercell_lattice) @ np.linalg.inv(np.asarray(primitive_lattice))
    rounded = np.rint(smat)
    if not np.allclose(smat, rounded, atol=1e-4):
        raise ValueError("supercell is not a lattice multiple of the primitive cell")
    return rounded.astype(int)


def _commensurate_multiples(smat):
    """Per-axis grid multiples that contain every q-point commensurate with ``smat``.

    The supercell computes the dynamical matrix exactly only at q-points where
    every supercell vector R gives exp(2 pi i q.R) = 1, i.e. ``smat @ q`` is
    integer, so q = inv(smat) @ k for integer k. A Gamma-centred grid of N_i points
    on axis i holds all of them when N_i * inv(smat)[i, j] is an integer for every
    j - so N_i is the lcm of that row's denominators. For a diagonal supercell
    this is just the supercell multiplier on each axis.
    """
    from fractions import Fraction
    import numpy as np

    det = abs(int(round(np.linalg.det(smat))))
    inv = np.linalg.inv(smat)
    multiples = []
    for row in inv:
        lcm = 1
        for x in row:
            denom = Fraction(float(x)).limit_denominator(max(det, 1)).denominator
            lcm = lcm * denom // math.gcd(lcm, denom)
        multiples.append(lcm)
    return multiples


def auto_stability_mesh(primitive_lattice, multiples, length=STABILITY_MESH_LENGTH):
    """The automatic stability mesh for a primitive cell and its supercell multiples.

    Each axis gets about ``length * |b_i|`` points (so the scan has the same
    q-spacing whatever the cell shape), rounded up to a multiple of the
    supercell's commensurate multiple on that axis - so every q-point the
    supercell computes exactly is on the grid - and at least two of those, so the
    points between them are sampled too.
    """
    import numpy as np

    recip_lengths = np.linalg.norm(np.linalg.inv(np.asarray(primitive_lattice)), axis=0)
    mesh = []
    for b, m in zip(recip_lengths, multiples):
        base = max(1, int(round(length * b)))
        mesh.append(int(m * max(2, math.ceil(base / m))))
    return mesh


# The latest stability verdict, written into the phonopy folder by every check
# (single structure, batch, or the phono3py gate) so the progress report can show
# it without recomputing phonons. Stamped with FORCE_SETS's modification time, so
# a verdict on forces that have since been recomputed is reported as stale.
PHONON_STABILITY_RECORD = "phonon_stability.json"


def harmonic_stability(opt_folder_path, mesh=None):
    """Sample the harmonic phonons and count the imaginary modes; see
    :func:`_compute_harmonic_stability`. Each successful check also records its
    verdict in :data:`PHONON_STABILITY_RECORD` for the progress report."""
    result = _compute_harmonic_stability(opt_folder_path, mesh)
    if result is not None:
        _write_stability_record(_phon_folder(opt_folder_path), result)
    return result


def _write_stability_record(phon, result):
    """Save a stability result (plus its assessment) for the progress report."""
    import datetime

    force_sets = phon / "FORCE_SETS"
    record = {
        **result,
        "assessment": assess_stability(result)[0],
        "checked": datetime.datetime.now().isoformat(timespec="seconds"),
        "force_sets_mtime": (
            force_sets.stat().st_mtime if force_sets.is_file() else None
        ),
    }
    try:
        with open(phon / PHONON_STABILITY_RECORD, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
    except (OSError, TypeError, ValueError) as exc:
        # the record is a convenience; never let it break the check itself
        print(f"(could not record the stability verdict in {phon}: {exc})")


def read_stability_record(phon):
    """The recorded stability verdict for a phonopy folder, or None.

    Adds ``stale`` (True when FORCE_SETS changed after the check). An unreadable
    record counts as no record.
    """
    path = Path(phon) / PHONON_STABILITY_RECORD
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or "n_imaginary" not in record:
        return None
    force_sets = Path(phon) / "FORCE_SETS"
    stamp = record.get("force_sets_mtime")
    record["stale"] = bool(
        force_sets.is_file()
        and stamp is not None
        and abs(force_sets.stat().st_mtime - stamp) > 1e-3
    )
    return record


def _compute_harmonic_stability(opt_folder_path, mesh=None):
    """Sample the harmonic phonons on ``mesh`` and count the imaginary modes.

    The quiet half of :func:`phonopy_stability_check`, for callers that act on
    the answer rather than print it - the phono3py stage, which should not spend
    hundreds of pair-displacement single points on a structure whose harmonic
    spectrum is already unstable. Rebuilds the force constants from
    ``phonopy_disp.yaml`` + ``FORCE_SETS`` with the phonopy API (NAC switched on
    when a BORN file is present, as phonopy-load does).

    ``mesh`` None (the default) picks one from the cell and supercell (see
    :func:`auto_stability_mesh`); an explicit three-integer mesh is used as given.
    Either way the grid is Gamma-centred: phonopy's default Monkhorst-Pack grid
    shifts an even mesh off Gamma and off the zone boundary, which are exactly
    where instabilities tend to sit.

    Returns a dict, or None when the harmonic data is not there yet or phonopy
    fails - the caller decides whether "could not check" is fatal:

    - ``min_freq``, ``mesh``, ``auto_mesh``
    - ``n_imaginary`` / ``n_modes``: imaginary and total (q-point, band) values on
      the symmetry-reduced mesh. Only "zero or not" is meaningful; use the next
      two for how widespread it is (see :func:`describe_imaginary_extent`)
    - ``n_bands``, ``imaginary_bands``: bands per q-point, and the most of them
      imaginary at any one q-point
    - ``imaginary_zone_fraction``: share of the Brillouin zone (symmetry-weighted)
      with at least one imaginary band
    - ``min_qpoint``: reduced q-point of the softest mode (primitive basis)
    - ``exact_soft_freq`` / ``exact_soft_qpoint``: the softest mode over the
      exactly computed q-points away from Gamma (None when unknown or there are
      none) - a real soft mode the headline minimum can hide
    - ``gamma_min_freq``: lowest frequency at Gamma itself
    - ``supercell_multiples``: per-axis grid multiples holding the supercell's
      exact q-points (None if the supercell could not be related to the cell)
    - ``min_commensurate``: whether the softest mode sits on one of those exact
      q-points (True/False), or None when unknown
    - ``commensurate_min_freq``: lowest frequency over the exact q-points on the
      grid, or None when unknown
    - ``refined_from``: present only when the first pass was borderline (see
      :data:`REFINE_ASSESSMENTS`) and the mesh was re-sampled at double density;
      the coarse pass's ``mesh``, ``min_freq``, ``min_qpoint``, ``assessment``
      and ``mesh_has_exact_points``. Everything else then describes the finer
      pass, whose grid contains every coarse point, so it can only find the same
      minimum or a deeper one.

    All frequencies are in THz; see :func:`assess_stability` for what they mean.
    """
    phon = _phon_folder(opt_folder_path)
    if not (
        (phon / "phonopy_disp.yaml").exists() and (phon / "FORCE_SETS").exists()
    ):
        return None

    try:
        import numpy as np
        import phonopy
    except ImportError as exc:
        print(f"ERROR: phonopy/numpy required for the stability check ({exc}).")
        return None

    try:
        ph = _load_harmonic(phonopy, phon)
        # how the supercell relates to the primitive cell the mesh is built on:
        # needed for the automatic mesh and to tell exact q-points from
        # interpolated ones. Not fatal for an explicit mesh if it fails.
        try:
            prim = np.asarray(ph.primitive.cell, dtype=float)
            smat = _supercell_in_primitive(prim, np.asarray(ph.supercell.cell, dtype=float))
            multiples = _commensurate_multiples(smat)
        except Exception:
            prim = smat = multiples = None

        auto = mesh is None
        if auto:
            if multiples is None:
                print(
                    "WARNING: could not relate the supercell to the primitive cell; "
                    "falling back to a 20x20x20 mesh."
                )
                mesh = (20, 20, 20)
            else:
                mesh = auto_stability_mesh(prim, multiples)

        result = _sample_stability_mesh(ph, mesh, smat, multiples)
    except Exception as exc:
        print(f"ERROR: could not compute the phonon mesh ({exc}).")
        return None
    result["auto_mesh"] = auto

    # a borderline verdict gets a second, finer look. Doubling every axis keeps
    # the coarse grid (and its exact q-points) inside the fine one, so the fine
    # pass only adds points: it can catch a narrow pocket between coarse points,
    # or show a shallow dip by Gamma deepening as it is sampled closer.
    label, _ = assess_stability(result)
    if label in REFINE_ASSESSMENTS:
        fine_mesh = [2 * n for n in result["mesh"]]
        try:
            fine = _sample_stability_mesh(ph, fine_mesh, smat, multiples)
        except Exception as exc:
            print(
                f"WARNING: could not re-sample on a finer {_format_mesh(fine_mesh)} "
                f"mesh ({exc}); reporting the {_format_mesh(result['mesh'])} pass."
            )
            return result
        fine["auto_mesh"] = auto
        fine["refined_from"] = {
            "mesh": result["mesh"],
            "min_freq": result["min_freq"],
            "min_qpoint": result["min_qpoint"],
            "assessment": label,
            "mesh_has_exact_points": result["mesh_has_exact_points"],
        }
        result = fine
    return result


def _load_harmonic(phonopy, phon):
    """The harmonic phonopy object from a phonopy folder (NAC when BORN is there).

    Raises ValueError for a BORN file phonopy cannot read, rather than leave
    the polar correction out without a word.
    """
    problem = born_problem(phon / "BORN")
    if problem not in (None, "not found"):
        raise ValueError(
            f"the BORN file is unreadable ({problem}); build it again from the "
            "dielectric run"
        )
    return phonopy.load(
        str(phon / "phonopy_disp.yaml"),
        force_sets_filename=str(phon / "FORCE_SETS"),
        is_nac=problem is None,
    )


def _sample_stability_mesh(ph, mesh, smat, multiples):
    """Run one Gamma-centred mesh and summarise it (see :func:`harmonic_stability`)."""
    import numpy as np

    ph.run_mesh(list(mesh), is_gamma_center=True)
    frequencies = np.asarray(ph.mesh.frequencies)
    qpoints = np.asarray(ph.mesh.qpoints)

    # frequencies is (n_q, n_bands); the row of the minimum is its q-point
    min_row = int(np.unravel_index(frequencies.argmin(), frequencies.shape)[0])

    at_gamma = np.all(np.abs(qpoints) < 1e-6, axis=1)
    gamma_min = float(frequencies[at_gamma].min()) if at_gamma.any() else None

    # how widespread the instability is. phonopy reduces the mesh by symmetry,
    # so raw counts are over irreducible q-points; the weights give each one's
    # share of the full zone.
    imaginary = frequencies < -IMAGINARY_TOL_THZ
    try:
        weights = np.asarray(ph.mesh.weights, dtype=float)
        if weights.shape != (len(qpoints),) or weights.sum() <= 0:
            raise ValueError
    except (AttributeError, TypeError, ValueError):
        weights = np.ones(len(qpoints))  # no usable weights: count points evenly
    zone_fraction = float(weights[imaginary.any(axis=1)].sum() / weights.sum())

    min_commensurate = commensurate_min = None
    exact_soft_freq = exact_soft_q = None
    if smat is not None:
        kq = qpoints @ smat.T  # smat @ q for every row
        exact = np.all(np.abs(kq - np.rint(kq)) < 1e-6, axis=1)
        min_commensurate = bool(exact[min_row])
        if exact.any():
            commensurate_min = float(frequencies[exact].min())
        # the softest exactly computed mode away from Gamma: a real soft mode
        # there can hide behind a deeper (noise or interpolated) headline minimum
        rows = np.flatnonzero(exact & ~at_gamma)
        if rows.size:
            row_min = frequencies[rows].min(axis=1)
            best = int(rows[row_min.argmin()])
            exact_soft_freq = float(frequencies[best].min())
            exact_soft_q = [round(float(x), 4) for x in qpoints[best]]

    return {
        "min_freq": float(frequencies.min()),
        "n_imaginary": int(imaginary.sum()),
        "n_modes": int(frequencies.size),
        "n_bands": int(frequencies.shape[1]),
        "imaginary_bands": int(imaginary.sum(axis=1).max()),
        "imaginary_zone_fraction": zone_fraction,
        "exact_soft_freq": exact_soft_freq,
        "exact_soft_qpoint": exact_soft_q,
        "mesh": [int(n) for n in mesh],
        "min_qpoint": [round(float(x), 4) for x in qpoints[min_row]],
        "gamma_min_freq": gamma_min,
        "supercell_multiples": multiples,
        "min_commensurate": min_commensurate,
        "commensurate_min_freq": commensurate_min,
        "mesh_has_exact_points": (
            None
            if multiples is None
            else all(int(n) % m == 0 for n, m in zip(mesh, multiples))
        ),
    }


def zone_percent(fraction):
    """A Brillouin-zone fraction as a short percentage ("<1%" for a sliver)."""
    pct = 100.0 * fraction
    if pct == 0:
        return "0%"
    if pct < 1:
        return "<1%"
    return f"{pct:.0f}%"


def describe_imaginary_extent(result):
    """How widespread the imaginary modes are, e.g. "2 of 15 bands imaginary,
    over 12% of the Brillouin zone".

    Records from before the band / zone counts were kept fall back to the raw
    count, labelled as (q-point, band) values so it is not read as a band count.
    """
    bands = result.get("imaginary_bands")
    fraction = result.get("imaginary_zone_fraction")
    if bands is None or fraction is None:
        return (
            f"{result.get('n_imaginary', 0)} imaginary (q-point, band) values on "
            "the mesh"
        )
    n_bands = result.get("n_bands")
    of = f" of {n_bands}" if n_bands else ""
    return (
        f"up to {bands}{of} band(s) imaginary, over {zone_percent(fraction)} of "
        "the Brillouin zone"
    )


def _thz(x):
    """Format a frequency, without printing -0.000 for numerical zeros."""
    return f"{round(x, 3) + 0.0:.3f}"


def _format_q(qpoint):
    """A reduced q-point for the log, naming Gamma explicitly."""
    if all(abs(x) < 1e-6 for x in qpoint):
        return "Gamma (0, 0, 0)"
    return "(" + ", ".join(f"{x:g}" for x in qpoint) + ")"


def _format_mesh(mesh):
    return "x".join(str(n) for n in mesh)


# The verdicts assess_stability gives, with what each one means in general. The
# batch table prints the ones that appear as its key; the single-structure
# check prints the specific explanation instead.
STABILITY_NOTES = {
    "stable": "No imaginary modes beyond numerical tolerance.",
    "Gamma optical": (
        "An optical mode is imaginary at Gamma itself. The acoustic modes there are "
        "pinned to zero by the acoustic sum rule, so this is a real zone-centre "
        "instability (often a polar / ferroelectric-type distortion): the "
        "structure is at a saddle point. Displace along the mode within the same "
        "cell and re-optimise."
    ),
    "noise near Gamma?": (
        "A shallow dip of the acoustic branches close to Gamma - most often "
        "numerical: a supercell too small for the force constants to decay, loose "
        "force convergence (EDIFF), or a small acoustic-sum-rule violation. "
        "Usually harmless; tighten EDIFF or enlarge the supercell to make it go away."
    ),
    "acoustic near Gamma": (
        "The acoustic branches are strongly imaginary close to Gamma. That is a "
        "long-wavelength (elastic) instability: usually the cell is not at its "
        "relaxed minimum (residual stress - check the optimisation converged with "
        "ISIF=3) or the forces are badly converged, rarely a genuine elastic "
        "instability."
    ),
    "soft mode": (
        "Imaginary at a q-point the supercell computes exactly, away from Gamma - "
        "a genuine instability of these force constants. The structure is at a "
        "saddle point; the distortion that lowers the energy needs a cell "
        "commensurate with that q (e.g. doubled where q = 1/2), e.g. octahedral "
        "tilts at zone-boundary points."
    ),
    "weak soft mode": (
        "Slightly imaginary at a q-point the supercell computes exactly. Could be a "
        "shallow double well or numerical noise - tighten EDIFF and check a "
        "larger supercell before following it."
    ),
    "interpolation?": (
        "Imaginary only between the q-points the supercell computes exactly, so the "
        "frequency there is a Fourier interpolation. It may be an artefact of "
        "force constants truncated by the supercell, or a real long-wavelength "
        "instability; a larger supercell decides which."
    ),
    "unstable": "Imaginary modes found; rerun the stability check for details.",
}

# Verdicts that hinge on what the grid happened to sample, so harmonic_stability
# re-samples them at double density: a pocket between grid points ("interpolation?",
# "weak soft mode") or a dip whose depth depends on how close to Gamma the grid
# gets ("noise near Gamma?"). Clean spectra and clear instabilities skip it.
REFINE_ASSESSMENTS = ("interpolation?", "weak soft mode", "noise near Gamma?")


def _near_gamma(q):
    return all(abs(x) <= NEAR_GAMMA_Q for x in q)


def _repeat_for_q(q):
    """Primitive-cell repeats a distortion with wavevector q needs on each axis."""
    from fractions import Fraction

    return [Fraction(float(x)).limit_denominator(24).denominator for x in q]


def assess_stability(result):
    """Classify a :func:`harmonic_stability` result and explain it.

    Returns ``(label, lines)``: ``label`` is a key of :data:`STABILITY_NOTES`,
    ``lines`` the explanation for this structure (empty when stable). Keys that
    an older or partial result lacks are treated as unknown.
    """
    if not result["n_imaginary"]:
        return "stable", []

    min_freq = result["min_freq"]
    q = result.get("min_qpoint")
    if q is None:
        return "unstable", [
            f"Minimum {min_freq:.3f} THz; the q-point of the softest mode was not "
            "recorded, so rerun the stability check for a full assessment."
        ]
    at_gamma = all(abs(x) < 1e-6 for x in q)
    gamma_min = result.get("gamma_min_freq")
    if gamma_min is None and at_gamma:
        gamma_min = min_freq
    exact = result.get("min_commensurate")
    exact_min = result.get("commensurate_min_freq")
    tol = IMAGINARY_TOL_THZ
    qs = _format_q(q)

    if gamma_min is not None and gamma_min < -tol:
        label = "Gamma optical"
        lines = [
            f"An optical mode is imaginary at Gamma ({gamma_min:.3f} THz). The "
            "acoustic sum rule pins the acoustic modes there to zero, so this is "
            "a real zone-centre instability (often a polar / ferroelectric-type "
            "distortion), not numerical noise.",
            "The structure is at a saddle point: displace along this mode in the "
            "same cell and re-optimise to reach the lower-symmetry minimum.",
        ]
        if not at_gamma:
            lines.append(
                f"(The softest mode overall is at q = {qs}, {min_freq:.3f} THz, so "
                "the instability also extends away from Gamma.)"
            )
    elif _near_gamma(q) and abs(min_freq) < SMALL_DIP_THZ:
        label = "noise near Gamma?"
        lines = [
            f"The only dip is shallow ({min_freq:.3f} THz) and close to Gamma "
            f"(q = {qs}), on the acoustic branches - Gamma itself is clean.",
            "That is most often numerical: a supercell too small for the force "
            "constants to decay, loose force convergence (EDIFF), or a small "
            "acoustic-sum-rule violation. Usually harmless for thermal properties; "
            "tighten EDIFF or enlarge the supercell to confirm it goes away.",
        ]
    elif _near_gamma(q):
        label = "acoustic near Gamma"
        lines = [
            f"The acoustic branches are strongly imaginary near Gamma "
            f"({min_freq:.3f} THz at q = {qs}) while Gamma itself is clean.",
            "That is a long-wavelength (elastic) instability. Most often the cell "
            "is not at its relaxed minimum (residual stress - check the "
            "optimisation converged with ISIF=3) or the forces are badly "
            "converged; only rarely is the material genuinely elastically unstable.",
        ]
    elif exact is False:
        label = "interpolation?"
        lines = [
            f"The softest mode ({min_freq:.3f} THz at q = {qs}) lies between the "
            "q-points the supercell computes exactly, so its frequency is a "
            "Fourier interpolation.",
        ]
        multiples = result.get("supercell_multiples")
        if result.get("mesh_has_exact_points") is False:
            lines.append(
                f"But this {_format_mesh(result['mesh'])} mesh is not a multiple of "
                f"{_format_mesh(multiples)}, so it skips some of the exactly "
                "computed q-points - the real minimum may sit on one of them (e.g. "
                "the zone boundary, q = 1/2). Rerun with the automatic mesh before "
                "reading anything into this."
            )
        elif exact_min is not None and exact_min >= -tol:
            lines.append(
                "Every exactly computed q-point is stable (lowest "
                f"{_thz(exact_min)} THz), so this may be an interpolation artefact "
                "of force constants truncated by the supercell - or a real "
                "instability with a wavelength longer than the supercell. A larger "
                "supercell decides which."
            )
        else:
            lines.append(
                "Exactly computed q-points are imaginary too (lowest "
                f"{_thz(exact_min)} THz), so the instability is real; the interpolated "
                "minimum just marks where it is deepest."
                if exact_min is not None
                else "Check with a larger supercell before acting on it."
            )
    else:
        label, lines = _soft_mode_lines(q, min_freq, exact)

    # the label above follows the softest mode overall; a real soft mode at an
    # exactly computed q-point can sit behind it
    masked = masked_soft_mode(result)
    if masked is not None:
        mq, mfreq = masked
        if label in ("noise near Gamma?", "interpolation?"):
            headline = label
            label, lines = _soft_mode_lines(mq, mfreq, True)
            lines.append(
                f"The softest mode overall ({min_freq:.3f} THz at q = {qs}) is "
                + (
                    "a shallow dip near Gamma, most likely numerical noise"
                    if headline == "noise near Gamma?"
                    else "between the exactly computed q-points (an interpolation)"
                )
                + f", so on its own it would read as '{headline}'. The exactly "
                "computed mode above is the one that matters."
            )
        else:
            lines.append(
                f"Also: an imaginary mode at a q-point the supercell computes "
                f"exactly, {mfreq:.3f} THz at q = {_format_q(mq)}. It is a separate "
                "instability; after following the mode above and re-optimising, "
                "check whether it is still there."
            )

    refined = result.get("refined_from")
    if refined:
        lines.append(_refinement_line(refined, result, label))
    return label, lines


def _soft_mode_lines(q, freq, exact):
    """Label and explanation for an imaginary mode at ``q`` away from Gamma."""
    repeat = _repeat_for_q(q)
    weak = abs(freq) < SMALL_DIP_THZ
    label = "weak soft mode" if weak else "soft mode"
    where = "a q-point the supercell computes exactly" if exact else "a q-point"
    lines = [
        f"Imaginary mode at {where}: {freq:.3f} THz at q = {_format_q(q)}, away "
        "from Gamma.",
    ]
    if weak:
        lines.append(
            "It is shallow, so it could be a weak double well or numerical "
            "noise - tighten EDIFF and check a larger supercell before "
            "following it."
        )
    else:
        lines.append(
            "This is a genuine instability of these force constants: the "
            "structure is at a saddle point (zone-boundary modes like this are "
            "typically octahedral tilts or antiferro-distortions)."
        )
    lines.append(
        "Following it needs a cell repeating every "
        f"{repeat[0]}x{repeat[1]}x{repeat[2]} primitive cells (q is in reduced "
        "coordinates of the primitive reciprocal lattice): displace along the "
        "mode in that cell and re-optimise."
    )
    return label, lines


def masked_soft_mode(result):
    """An imaginary mode at an exactly computed q-point that is not the headline.

    Returns ``(q, freq)`` for the softest exactly computed mode away from Gamma
    when it is imaginary, is not the overall minimum itself, and is not just
    another near-Gamma dip (those are judged by the headline rules). Otherwise
    None - including for results recorded before this was tracked.
    """
    freq = result.get("exact_soft_freq")
    q = result.get("exact_soft_qpoint")
    if freq is None or q is None or freq >= -IMAGINARY_TOL_THZ:
        return None
    if freq <= result["min_freq"] + 1e-6:
        return None  # it is the overall minimum: the headline already covers it
    if _near_gamma(q):
        return None
    return [float(x) for x in q], float(freq)


def _refinement_line(refined, result, label):
    """What the finer pass of a borderline result showed."""
    coarse, fine = _format_mesh(refined["mesh"]), _format_mesh(result["mesh"])
    q = result["min_qpoint"]
    unmoved = (
        abs(refined["min_freq"] - result["min_freq"]) < 0.01
        and all(abs(a - b) < 1e-3 for a, b in zip(refined["min_qpoint"], q))
    )
    start = f"Borderline on the {coarse} mesh, so re-checked on a finer {fine} one: "
    if unmoved:
        return start + (
            f"the minimum did not move ({result['min_freq']:.3f} THz at the same q), "
            "so it is not an artefact of where the coarse grid happened to sample."
        )
    text = start + (
        f"the minimum went from {refined['min_freq']:.3f} THz at q = "
        f"{_format_q(refined['min_qpoint'])} to {result['min_freq']:.3f} THz at "
        f"q = {_format_q(q)}"
    )
    if label != refined["assessment"]:
        text += f", changing the assessment from '{refined['assessment']}'"
    elif label == "noise near Gamma?":
        text += (
            " - it stays shallow even sampled closer to Gamma, consistent with "
            "numerical noise"
        )
    return text + ". The report above uses the finer mesh."


def describe_stability_mesh(result):
    """Which mesh was used and why, plus any borderline re-sampling."""
    # describe the first pass's mesh; a refinement is appended after it
    first = result.get("refined_from") or result
    mesh = _format_mesh(first["mesh"])
    multiples = result.get("supercell_multiples")
    if not result.get("auto_mesh"):
        text = f"Mesh {mesh} (Gamma-centred, as requested)."
        if first.get("mesh_has_exact_points") is False:
            text += (
                f" NOTE: not a multiple of the supercell's {_format_mesh(multiples)}, "
                "so some q-points the supercell computes exactly (often the zone "
                "boundary) are skipped - leave the mesh blank for an automatic one "
                "that has them."
            )
    else:
        why = (
            f"; a multiple of {_format_mesh(multiples)} so every q-point the "
            "supercell computes exactly is on the grid"
            if multiples
            else ""
        )
        text = (
            f"Mesh {mesh} (automatic, Gamma-centred: ~{STABILITY_MESH_LENGTH:g} A "
            f"density{why})."
        )
    if result.get("refined_from"):
        text += (
            f" The result was borderline ('{first['assessment']}'), so it was "
            f"re-sampled on a finer {_format_mesh(result['mesh'])} mesh."
        )
    return text


def print_stability_report(result, indent=""):
    """Print the verdict and explanation for one :func:`harmonic_stability` result.

    Laid out in blank-line separated blocks - the mesh, the verdict, what it
    means, how to confirm it - so the long explanation lines stay readable.
    """
    tol = IMAGINARY_TOL_THZ
    print(f"{indent}{describe_stability_mesh(result)}")
    where = (
        f" at q = {_format_q(result['min_qpoint'])}" if result.get("min_qpoint") else ""
    )
    print(f"\n{indent}Minimum frequency: {result['min_freq']:.4f} THz{where}")
    label, lines = assess_stability(result)
    if label == "stable":
        print(
            f"{indent}No imaginary modes beyond -{tol} THz - the structure looks "
            "dynamically STABLE."
        )
        return label
    print(
        f"{indent}*** {describe_imaginary_extent(result)} (below -{tol} THz) - "
        f"assessment: {label} ***"
    )
    print()
    for line in lines:
        print(wrap(line, f"{indent}  - "))
    print()
    print(wrap(CONFIRM_ADVICE, f"{indent}  - "))
    return label


# How to confirm a verdict. A different q-mesh cannot: every mesh reads the same
# force constants, so it only changes which q-points are looked at. Whether an
# interpolated or near-Gamma dip is real is settled by a larger supercell.
CONFIRM_ADVICE = (
    "To confirm: look at the band structure (Analysis menu) to see whether a whole "
    "branch goes soft or only a spike near Gamma. Anything not on a q-point the "
    "supercell computes exactly is settled by a larger supercell (new forces), "
    "not by a different mesh - every mesh reads the same force constants."
)


def phonopy_stability_check(opt_folder_path, mesh=None):
    """Check the phonon spectrum for imaginary (unstable) modes.

    Rebuilds the force constants from ``phonopy_disp.yaml`` + ``FORCE_SETS`` with
    the phonopy Python API, samples the frequencies on ``mesh`` (automatic from
    the cell and supercell when None) and reports the minimum frequency, how many
    modes fall below the tolerance, and what the pattern of imaginary modes most
    likely means (see :func:`assess_stability`). Returns the minimum frequency in
    THz, or None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    result = harmonic_stability(opt_folder_path, mesh)
    if result is None:
        return None

    print()
    label = print_stability_report(result)
    if label in FOLLOWABLE_ASSESSMENTS:
        print(wrap(
            "To build the distorted structure automatically: Phonopy -> Checks "
            "-> Follow the soft mode (or Workflow -> Batch phonons -> Follow soft "
            "modes for a whole folder).",
            "  - ",
        ))
    return result["min_freq"]


# ---------------------------------------------------------------------------
# Following a soft mode to a lower-symmetry structure
# ---------------------------------------------------------------------------

# Largest single-atom displacement (A) of the distorted structure. Big enough
# that the optimiser sees a clear force down the soft mode, small enough to stay
# in the basin the harmonic mode describes; the optimisation sets the final size.
SOFT_MODE_AMPLITUDE = 0.1

# The verdicts worth following: a soft mode at a q-point the force constants
# describe properly. Noise near Gamma and an acoustic dip call for better
# numerics or a better relaxation instead, and an interpolated minimum may not
# be real - following any of those would chase an artefact.
FOLLOWABLE_ASSESSMENTS = ("Gamma optical", "soft mode", "weak soft mode")

# Written into each distorted structure's folder: where it came from.
SOFT_MODE_RECORD = "soft_mode_origin.json"

# Most primitive-cell repeats a followed q-point may need per axis.
_MAX_REPEAT = 12

NOT_FOLLOWABLE_ADVICE = {
    "stable": "the spectrum is stable - nothing to follow.",
    "noise near Gamma?": (
        "the dip looks numerical, so a distortion would chase noise. Tighten "
        "EDIFF or enlarge the supercell and recompute the forces instead."
    ),
    "acoustic near Gamma": (
        "an acoustic instability near Gamma usually means the cell is not fully "
        "relaxed. Re-optimise (ISIF=3, tighter EDIFFG) and recompute the phonons."
    ),
    "interpolation?": (
        "the softest mode is only interpolated and may not be real. Confirm it "
        "with a larger supercell before following it."
    ),
    "unstable": "the softest q-point is unknown - rerun the stability check.",
}


def _soft_mode_q(result, label):
    """The q-point to follow: the softest mode; Gamma for a zone-centre one whose
    overall minimum sits at an interpolated point; or, for a soft mode hidden
    behind a noise / interpolated minimum (:func:`masked_soft_mode`), that one."""
    q = result["min_qpoint"]
    if label == "Gamma optical" and result.get("min_commensurate") is False:
        return [0.0, 0.0, 0.0]
    masked = masked_soft_mode(result)
    if label in ("soft mode", "weak soft mode") and masked is not None:
        return masked[0]
    return [float(x) for x in q]


def _soft_mode_tag(q):
    """Folder suffix for a followed q-point: Gamma, or the q-point folded to [0, 1)."""
    folded = [round(x % 1.0, 4) % 1.0 for x in q]
    if all(abs(x) < 1e-6 for x in folded):
        return "Gamma"
    return "q" + "_".join(f"{x:g}" for x in folded)


def soft_mode_distortion(ph, q, amplitude=SOFT_MODE_AMPLITUDE):
    """Displace the unit cell along the softest mode at ``q``.

    ``q`` is in reduced coordinates of the primitive reciprocal lattice (as
    phonopy reports it). The distorted cell repeats the unit cell ``repeat``
    times per axis, the smallest diagonal repeat in which the mode's phase
    exp(2 pi i q.r) is periodic. Each atom moves by Re[e_k exp(2 pi i q.r)] /
    sqrt(m) (phonopy's convention: e_k the eigenvector on the matching primitive
    atom, r its Cartesian position), with the global phase picked so the largest
    component is real, scaled so the largest displacement is ``amplitude`` A.

    A degenerate mode (e.g. the three partners of a cubic soft mode) comes out of
    the eigensolver as an arbitrary mix, which would give a needlessly triclinic
    structure. So the degenerate subspace is searched instead: each atom-axis
    unit displacement is projected onto it, and the resulting direction with the
    most symmetry operations is taken - the single-axis polarisation or tilt.

    Returns ``(atoms, info)``: the distorted PhonopyAtoms and a dict with the
    mode's ``frequency`` (THz), its ``degeneracy``, the ``repeat`` and the
    distorted structure's ``space_group``.
    """
    from fractions import Fraction

    import numpy as np
    import spglib
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.structure.cells import get_supercell

    q = np.asarray(q, dtype=float)
    ph.run_qpoints([q], with_eigenvectors=True)
    freqs = np.asarray(ph.qpoints.frequencies[0])
    eigvecs = np.asarray(ph.qpoints.eigenvectors[0])
    freq = float(freqs.min())
    partners = np.abs(freqs - freq) < 0.01
    degeneracy = int(partners.sum())
    subspace = eigvecs[:, partners]  # (3 n_prim, degeneracy)

    prim_lat = np.asarray(ph.primitive.cell, dtype=float)
    unit = ph.unitcell
    unit_lat = np.asarray(unit.cell, dtype=float)
    q_cart = q @ np.linalg.inv(prim_lat).T  # sum_i q_i b_i, without the 2*pi
    q_unit = unit_lat @ q_cart  # q in the unit cell's reduced coordinates
    repeat = [
        Fraction(float(x)).limit_denominator(_MAX_REPEAT).denominator for x in q_unit
    ]
    if not np.allclose(q_unit * repeat, np.rint(q_unit * repeat), atol=1e-3):
        raise ValueError(
            f"q = {q.tolist()} needs more than {_MAX_REPEAT} unit cells per axis"
        )

    cell = get_supercell(unit, np.diag(repeat))
    positions = np.asarray(cell.positions, dtype=float)
    masses = np.asarray(cell.masses, dtype=float)
    symbols = list(cell.symbols)

    # each atom's primitive-cell counterpart (same species, a lattice vector away)
    inv_prim = np.linalg.inv(prim_lat)
    prim_frac = np.asarray(ph.primitive.scaled_positions, dtype=float)
    prim_symbols = list(ph.primitive.symbols)
    prim_index = []
    for j, r in enumerate(positions):
        diff = r @ inv_prim - prim_frac
        offsets = np.abs(diff - np.rint(diff)).max(axis=1)
        matches = [
            k for k in np.argsort(offsets)
            if offsets[k] < 1e-3 and prim_symbols[k] == symbols[j]
        ]
        if not matches:
            raise ValueError(f"atom {j} ({symbols[j]}) has no primitive-cell match")
        prim_index.append(int(matches[0]))
    # per-atom Bloch phase and mass weighting, shared by every candidate
    weight = np.exp(2j * np.pi * (positions @ q_cart)) / np.sqrt(masses)
    lattice = np.asarray(cell.cell, dtype=float)
    numbers = np.asarray(cell.numbers)

    def displacements(vec):
        disp = np.array(
            [vec[3 * k: 3 * k + 3] for k in prim_index]
        ) * weight[:, None]
        flat = disp.ravel()
        biggest = flat[np.abs(flat).argmax()]
        real = (disp * np.conj(biggest) / abs(biggest)).real
        largest = np.linalg.norm(real, axis=1).max()
        if largest < 1e-8:
            return None
        return real * (amplitude / largest)

    def n_symmetry_ops(new_positions):
        frac = new_positions @ np.linalg.inv(lattice)
        data = spglib.get_symmetry_dataset((lattice, frac, numbers), symprec=1e-3)
        if data is None:
            return 1, "P1"
        return len(data.rotations), data.international

    if degeneracy == 1:
        candidates = [subspace[:, 0]]
    else:
        # project every atom-axis unit displacement onto the degenerate subspace;
        # keep each distinct direction once (up to an overall phase)
        projector = subspace @ subspace.conj().T
        candidates = []
        for column in projector.T:
            norm = np.linalg.norm(column)
            if norm < 1e-6:
                continue
            vec = column / norm
            if any(abs(np.vdot(c, vec)) > 1 - 1e-6 for c in candidates):
                continue
            candidates.append(vec)

    best = None
    for vec in candidates:
        real = displacements(vec)
        if real is None:
            continue
        n_ops, symbol = n_symmetry_ops(positions + real)
        if best is None or n_ops > best[0]:
            best = (n_ops, symbol, real)
    if best is None:
        raise ValueError("the soft mode has no real displacement pattern")
    _, space_group, real = best

    distorted = PhonopyAtoms(
        symbols=symbols, cell=lattice, positions=positions + real, masses=masses
    )
    return distorted, {
        "frequency": freq,
        "degeneracy": degeneracy,
        "repeat": repeat,
        "space_group": space_group,
    }


def follow_soft_mode(
    opt_folder_path,
    stability=None,
    amplitude=SOFT_MODE_AMPLITUDE,
    supersede=False,
    inherit_convergence=True,
):
    """Write a structure displaced along the softest imaginary mode.

    Takes the :func:`harmonic_stability` result (computed here when not given),
    and when its assessment is worth following (see
    :data:`FOLLOWABLE_ASSESSMENTS`) displaces the optimised cell along that mode
    (:func:`soft_mode_distortion`) and writes it as a new structure folder beside
    the original - ``<structure>_soft_<q>/POSCAR``, with the provenance in
    :data:`SOFT_MODE_RECORD` - where the batch workflow picks it up as a new
    structure (convergence, optimisation, phonons). The relaxed result is the
    lower-symmetry phase the soft mode points to, or a step towards it.

    With ``supersede`` the original is marked as replaced by the new structure
    (:mod:`gogophono.tools.supersede`), so the batch stages skip it from then on.

    With ``inherit_convergence`` (the default) the new structure also gets the
    original's converged ENCUT and k-point spacing as a ready
    ``0_convergence_test`` (:func:`gogophono.convergence.inherit.inherit_convergence`),
    so it goes straight to batch optimisation without a convergence test of its
    own; without it, it starts from the convergence test like any new structure.

    Never overwrites: an existing folder is reported and reused. Returns the new
    POSCAR's path, or None when there was nothing to follow or it failed.
    """
    new_poscar = _write_soft_mode_structure(opt_folder_path, stability, amplitude)
    struct_dir = _phon_folder(opt_folder_path).parent
    if new_poscar is not None and inherit_convergence:
        from gogophono.convergence import inherit

        inherit.inherit_convergence(struct_dir, new_poscar.parent)
    if new_poscar is not None and supersede:
        supersede_mod.mark_superseded(
            struct_dir, new_poscar.parent, "unstable: soft mode followed"
        )
        print(
            f"\n  {struct_dir.name} is now marked as superseded by "
            f"{new_poscar.parent.name}: later batch stages skip it (delete "
            f"{supersede_mod.SUPERSEDED_MARKER} in it, or use Batch phonons -> "
            "Superseded structures, to bring it back)."
        )
    return new_poscar


def _write_soft_mode_structure(opt_folder_path, stability, amplitude):
    """The body of :func:`follow_soft_mode`, without the superseding."""
    phon = _phon_folder(opt_folder_path)
    if stability is None:
        stability = harmonic_stability(opt_folder_path)
    if stability is None:
        print(f"Cannot follow a soft mode: no harmonic phonons in {phon} yet.")
        return None

    label, _ = assess_stability(stability)
    if label not in FOLLOWABLE_ASSESSMENTS:
        print(f"Not following a soft mode ({label}): {NOT_FOLLOWABLE_ADVICE[label]}")
        return None

    struct_dir = phon.parent
    q = _soft_mode_q(stability, label)
    new_dir = struct_dir.parent / f"{struct_dir.name}_soft_{_soft_mode_tag(q)}"
    new_poscar = new_dir / "POSCAR"
    if new_poscar.exists():
        print(
            f"{new_poscar} already exists (this soft mode was followed before) - "
            "left as it is."
        )
        return new_poscar

    try:
        import phonopy
        from phonopy.interface.vasp import write_vasp

        ph = _load_harmonic(phonopy, phon)
        distorted, info = soft_mode_distortion(ph, q, amplitude)
        new_dir.mkdir(parents=True, exist_ok=True)
        write_vasp(str(new_poscar), distorted)
    except Exception as exc:
        print(f"ERROR: could not build the distorted structure ({exc}).")
        return None

    record = {
        "parent_structure": str(struct_dir),
        "assessment": label,
        "q_point": q,
        "frequency_THz": round(info["frequency"], 4),
        "degeneracy": info["degeneracy"],
        "cell_repeat": info["repeat"],
        "space_group": info["space_group"],
        "max_displacement_A": amplitude,
        "n_atoms": len(distorted.symbols),
    }
    with open(new_dir / SOFT_MODE_RECORD, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)

    rep = "x".join(str(n) for n in info["repeat"])
    print(
        f"Followed the {info['frequency']:.3f} THz mode at q = {_format_q(q)}: "
        f"{rep} unit cells ({len(distorted.symbols)} atoms, space group "
        f"{info['space_group']}), largest displacement {amplitude:g} A."
    )
    print(f"  Written to {new_poscar}")
    if info["degeneracy"] > 1:
        print(
            f"\n  The mode is {info['degeneracy']}-fold degenerate: of its "
            "combinations, the most symmetric was taken (typically polarisation "
            "or tilt about one axis). Lower-symmetry combinations (about two or "
            "three axes) are separate candidates if the ground state matters."
        )
    return new_poscar


def phonopy_band_plot(opt_folder_path):
    """Plot the phonon band structure along an automatic high-symmetry path.

    Runs ``phonopy-load phonopy_disp.yaml --band auto -p -s``, which writes
    band.yaml and saves band.pdf. The automatic path uses seekpath. Returns the
    band.yaml path, or None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    if _run_phonopy_load(
        phon, ["--band", "auto", "-p", "-s"], "generate the band structure"
    ) is None:
        return None

    if not (phon / "band.yaml").exists():
        print("ERROR: phonopy did not produce band.yaml.")
        return None

    # tuck the outputs (and the CSV built from them) into analysis/
    analysis_dir = _relocate_to_analysis(phon, ["band.yaml", "band.pdf"])
    band_yaml = analysis_dir / "band.yaml"
    band_pdf = analysis_dir / "band.pdf"
    plot_note = f" Plot saved to {band_pdf}." if band_pdf.exists() else ""
    csv_path = _band_yaml_to_csv(band_yaml)
    csv_note = f" CSV written to {csv_path}." if csv_path else ""
    print(f"Band structure written to {band_yaml}.{plot_note}{csv_note}")
    return band_yaml


def phonopy_dos_plot(opt_folder_path, mesh=(20, 20, 20)):
    """Plot the total phonon density of states.

    Runs ``phonopy-load phonopy_disp.yaml --mesh <m> --dos -p -s``, which writes
    total_dos.dat and saves total_dos.pdf. Returns the total_dos.dat path, or
    None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    if _run_phonopy_load(
        phon, [*_mesh_args(mesh), "--dos", "-p", "-s"], "plot the phonon DOS"
    ) is None:
        return None

    if not (phon / "total_dos.dat").exists():
        print("ERROR: phonopy did not produce total_dos.dat.")
        return None

    analysis_dir = _relocate_to_analysis(phon, ["total_dos.dat", "total_dos.pdf"])
    dos_dat = analysis_dir / "total_dos.dat"
    dos_pdf = analysis_dir / "total_dos.pdf"
    plot_note = f" Plot saved to {dos_pdf}." if dos_pdf.exists() else ""
    csv_path = _dat_to_csv(dos_dat)
    csv_note = f" CSV written to {csv_path}." if csv_path else ""
    print(f"Total DOS written to {dos_dat}.{plot_note}{csv_note}")
    return dos_dat


def phonopy_pdos_plot(opt_folder_path, mesh=(20, 20, 20)):
    """Plot the projected (atom-resolved) phonon density of states.

    Runs ``phonopy-load phonopy_disp.yaml --mesh <m> --pdos auto -p -s``. The
    ``auto`` grouping projects onto symmetry-equivalent atom sets. Writes
    projected_dos.dat and a plot pdf. Returns the projected_dos.dat path, or
    None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    if _run_phonopy_load(
        phon, [*_mesh_args(mesh), "--pdos", "auto", "-p", "-s"], "plot the projected DOS"
    ) is None:
        return None

    if not (phon / "projected_dos.dat").exists():
        print("ERROR: phonopy did not produce projected_dos.dat.")
        return None

    # the projected-DOS plot is projected_dos.pdf from phonopy v4 on; older
    # versions named it partial_dos.pdf. Collect whichever one was produced,
    # otherwise the plot is left behind in the calculation folder and the user
    # is told nothing about where it went.
    analysis_dir = _relocate_to_analysis(
        phon, ["projected_dos.dat", "projected_dos.pdf", "partial_dos.pdf"]
    )
    pdos_dat = analysis_dir / "projected_dos.dat"
    pdos_pdf = next(
        (
            analysis_dir / name
            for name in ("projected_dos.pdf", "partial_dos.pdf")
            if (analysis_dir / name).exists()
        ),
        None,
    )
    plot_note = f" Plot saved to {pdos_pdf}." if pdos_pdf else ""
    csv_path = _dat_to_csv(pdos_dat)
    csv_note = f" CSV written to {csv_path}." if csv_path else ""
    print(f"Projected DOS written to {pdos_dat}.{plot_note}{csv_note}")
    return pdos_dat


def phonopy_band_dos_plot(opt_folder_path, mesh=(20, 20, 20), projected=False):
    """Plot the phonon band structure and DOS/PDOS side by side.

    Runs ``phonopy-load phonopy_disp.yaml --band auto --mesh <m> --dos -p -s``
    (or ``--pdos auto`` when ``projected`` is True), which phonopy renders as a
    single figure with the bands on the left and the DOS aligned to the shared
    frequency axis on the right, saved to band_dos.pdf. It also writes band.yaml
    and total_dos.dat (or projected_dos.dat). Returns the band_dos.pdf path, or
    None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    if projected:
        dos_args = ["--pdos", "auto"]
        action = "plot the band structure with projected DOS"
    else:
        dos_args = ["--dos"]
        action = "plot the band structure with DOS"

    if _run_phonopy_load(
        phon,
        ["--band", "auto", *_mesh_args(mesh), *dos_args, "-p", "-s"],
        action,
    ) is None:
        return None

    if not (phon / "band_dos.pdf").exists():
        print("ERROR: phonopy did not produce band_dos.pdf.")
        return None

    # collect the combined plot and whichever data files phonopy produced, then
    # export the CSVs from their new home in analysis/
    dos_name = "projected_dos.dat" if projected else "total_dos.dat"
    analysis_dir = _relocate_to_analysis(
        phon, ["band_dos.pdf", "band.yaml", dos_name]
    )
    band_dos_pdf = analysis_dir / "band_dos.pdf"
    if (analysis_dir / "band.yaml").exists():
        _band_yaml_to_csv(analysis_dir / "band.yaml")
    if (analysis_dir / dos_name).exists():
        _dat_to_csv(analysis_dir / dos_name)

    print(f"Combined band structure + DOS plot saved to {band_dos_pdf}. CSVs written.")
    return band_dos_pdf


def phonopy_thermal_properties(opt_folder_path, mesh=(20, 20, 20)):
    """Compute the thermal properties (free energy, entropy, heat capacity).

    Runs ``phonopy-load phonopy_disp.yaml --mesh <m> -t -p -s``, which writes
    thermal_properties.yaml (Helmholtz free energy, entropy and constant-volume
    heat capacity vs temperature over phonopy's default 0-1000 K range) and
    saves thermal_properties.pdf. Returns the yaml path, or None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    if _run_phonopy_load(
        phon, [*_mesh_args(mesh), "-t", "-p", "-s"], "compute thermal properties"
    ) is None:
        return None

    if not (phon / "thermal_properties.yaml").exists():
        print("ERROR: phonopy did not produce thermal_properties.yaml.")
        return None

    analysis_dir = _relocate_to_analysis(
        phon, ["thermal_properties.yaml", "thermal_properties.pdf"]
    )
    thermal_yaml = analysis_dir / "thermal_properties.yaml"
    thermal_pdf = analysis_dir / "thermal_properties.pdf"
    plot_note = f" Plot saved to {thermal_pdf}." if thermal_pdf.exists() else ""
    csv_path = _thermal_yaml_to_csv(thermal_yaml)
    csv_note = f" CSV written to {csv_path}." if csv_path else ""
    print(f"Thermal properties written to {thermal_yaml}.{plot_note}{csv_note}")
    return thermal_yaml


def _read_thermal_properties(thermal_yaml):
    """Read ``(temperatures, free_energies_kJ_per_mol, natom)`` from a phonopy
    ``thermal_properties.yaml``.

    The free energy is per the cell of ``natom`` atoms that phonopy normalised
    to. Returns ``(None, None, None)`` on failure.
    """
    try:
        import yaml

        with open(thermal_yaml, "r") as handle:
            data = yaml.safe_load(handle)
        entries = data.get("thermal_properties", [])
        natom = data.get("natom")
        if not entries or not natom:
            return None, None, None
        temps = [e["temperature"] for e in entries]
        free = [e["free_energy"] for e in entries]
        return temps, free, int(natom)
    except Exception as exc:
        print(f"(could not read {Path(thermal_yaml).name}: {exc})")
        return None, None, None


def plot_lattice_free_energy(opt_folder_path):
    """Plot total free energy vs temperature = lattice energy + vibrational F(T).

    Combines the static lattice energy per formula unit (from the gas/crystal
    optimisations, see :mod:`gogophono.tools.lattice_energy`) with the harmonic
    vibrational Helmholtz free energy ``F_vib(T)`` from the phonon calculation::

        F(T) = E_lattice + F_vib(T)

    Both are expressed per formula unit in eV. ``F_vib`` is extensive, so
    phonopy's per-cell value is rescaled to the formula unit using its own
    ``natom`` and the crystal's atoms-per-formula-unit - this avoids any
    primitive/unit-cell ambiguity. The vibrational term includes the zero-point
    energy (``F_vib`` at ``T=0``), so the curve starts above the static lattice
    energy and the two diverge with temperature. Note this adds the *crystal's*
    vibrational contribution and does not subtract a gas-phase vibrational term.

    Needs both the thermal properties (analysis -> thermodynamics -> thermal
    properties) and a computable lattice energy (a molecular crystal with
    completed gas references). Writes ``lattice_free_energy.csv`` and ``.pdf`` into
    ``analysis/``. Returns the csv path, or None.
    """
    analysis_dir = _analysis_folder(opt_folder_path, "phonons")
    thermal_yaml = _phonon_thermal_yaml(opt_folder_path)
    if not thermal_yaml.exists():
        print(
            "No thermal_properties.yaml found. Run 'Thermal properties' in the "
            "analysis thermodynamics menu first."
        )
        return None

    temps, free_kjmol, natom = _read_thermal_properties(thermal_yaml)
    if temps is None:
        return None

    from gogophono.tools import lattice_energy as le
    from gogophono.tools.lattice_energy import EV_TO_KJ_MOL

    struct_dir = Path(opt_folder_path).parent
    res = le.lattice_energy_for_structure(struct_dir)
    if res.get("error"):
        print(
            f"Cannot combine: the lattice energy is not available "
            f"({res['error']}). This plot needs a molecular crystal with "
            "completed gas-phase reference optimisations."
        )
        return None
    if res.get("critical_mismatches"):
        print(
            "WARNING: energy-critical INCAR parameters differ between the crystal "
            "and its gas references, so the lattice energy - and this combined "
            "free energy - is UNRELIABLE. See 'Compute lattice energies' for the "
            "specific mismatches."
        )

    import numpy as np

    fu_atoms = res["n_atoms_cell"] / res["z_fu"]
    e_latt = res["e_latt_ev"]  # eV per formula unit
    # per-formula-unit vibrational free energy (F_vib is extensive in atoms, so
    # scale phonopy's natom-atom cell down to one formula unit)
    f_vib_ev = (np.asarray(free_kjmol) / EV_TO_KJ_MOL) * (fu_atoms / natom)
    f_total = e_latt + f_vib_ev

    analysis_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "temperature_K": temps,
            "E_lattice_eV_per_fu": e_latt,
            "F_vib_eV_per_fu": f_vib_ev,
            "F_total_eV_per_fu": f_total,
            "F_total_kJ_per_mol_per_fu": f_total * EV_TO_KJ_MOL,
        }
    )
    csv_path = analysis_dir / "lattice_free_energy.csv"
    df.to_csv(csv_path, index=False)

    # plot F_total(T), with the static lattice energy drawn in for reference
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(temps, f_total, "-", color="C0", label="E_lattice + F_vib(T)")
    ax.axhline(e_latt, color="grey", ls="--", lw=0.9, label="E_lattice (static)")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Free energy (eV / formula unit)")
    ax.set_title(f"Lattice free energy: {struct_dir.name}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    pdf_path = analysis_dir / "lattice_free_energy.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    zpe = float(f_vib_ev[0]) if len(f_vib_ev) else 0.0
    print(
        f"Lattice free energy vs T written to {csv_path} and {pdf_path}.\n"
        f"  E_lattice = {e_latt:.4f} eV/fu; ZPE (F_vib at T=0) = {zpe:.4f} eV/fu; "
        f"F(0 K) = {e_latt + zpe:.4f} eV/fu.\n"
        f"  (F_vib rescaled from phonopy's {natom}-atom cell to "
        f"{fu_atoms:.3g} atoms/formula unit.)"
    )
    return csv_path


def _crystal_static_energy_and_natoms(opt_folder_path):
    """``(final static energy in eV, atom count)`` for a completed crystal opt.

    The energy is read from the OUTCAR of the last restart cycle (``Opt-NNN``),
    the atom count from ``POSCAR.Opt``. Either element is ``None`` if unavailable.
    """
    opt = Path(opt_folder_path)
    outcar = None
    for cycle in sorted(opt.glob("Opt-*"), reverse=True):
        candidate = cycle / "OUTCAR"
        if candidate.is_file():
            outcar = candidate
            break
    if outcar is None and (opt / "OUTCAR").is_file():
        outcar = opt / "OUTCAR"
    energy = vp.read_outcar_energy(outcar) if outcar else None

    poscar = opt / "POSCAR.Opt"
    if not poscar.is_file():
        poscar = opt / "POSCAR"
    natoms = None
    if poscar.is_file():
        try:
            # VASP5 line 7 (0-indexed 6) holds the per-species atom counts
            lines = poscar.read_text().splitlines()
            natoms = sum(int(tok) for tok in lines[6].split())
        except Exception:
            natoms = None
    return energy, natoms


def compare_polymorph_free_energies(opt_folder_paths, output_dir=None):
    """Compare F(T) = E_crystal + F_vib(T) across polymorphs and find the
    stability crossover (transition) temperature(s).

    For polymorphs of one compound the gas reference is identical and cancels in
    the difference, so this deliberately does NOT use the lattice energy: it adds
    each crystal's static electronic energy to its own harmonic vibrational free
    energy and works entirely *per atom*. Per-atom (rather than per formula unit)
    needs no stoichiometry, and because both polymorphs are the same compound the
    crossover temperature is unchanged by the choice of normalisation.

    A crossover in the overlapping temperature range means the pair/set is
    enantiotropic (the stability order reverses); none means monotropic. Writes
    ``polymorph_free_energy.csv`` and ``.pdf`` to ``output_dir`` (default
    ``./polymorph_comparison``). Returns the csv path, or None.

    Each path is an optimised crystal folder whose phonon thermal properties have
    already been computed (analysis -> thermodynamics -> thermal properties).
    """
    import numpy as np
    from gogophono.tools.lattice_energy import EV_TO_KJ_MOL, ENERGY_CRITICAL_TAGS

    data = []
    for opt in opt_folder_paths:
        opt = Path(opt)
        label = opt.parent.name  # the structure folder name
        energy, natoms = _crystal_static_energy_and_natoms(opt)
        if energy is None or not natoms:
            print(f"Skipping {label}: no completed crystal energy/atom count in {opt}.")
            continue
        thermal_yaml = _phonon_thermal_yaml(opt)
        if not thermal_yaml.exists():
            print(
                f"Skipping {label}: no thermal_properties.yaml "
                "(run thermal properties for it first)."
            )
            continue
        temps, free_kjmol, natom = _read_thermal_properties(thermal_yaml)
        if temps is None:
            print(f"Skipping {label}: could not read its thermal properties.")
            continue
        # per-atom Helmholtz free energy in eV: electronic (per crystal-cell atom)
        # plus vibrational (per phonopy-cell atom); both are per atom of the same
        # material, so the sum is consistent regardless of any primitive reduction
        f_per_atom = energy / natoms + (
            np.asarray(free_kjmol) / EV_TO_KJ_MOL
        ) / natom
        incar = {}
        if (opt / "INCAR").is_file():
            try:
                incar = vp.parse_incar(opt / "INCAR")
            except Exception:
                incar = {}
        data.append(
            {"label": label, "T": np.asarray(temps, float), "F": f_per_atom, "incar": incar}
        )

    if len(data) < 2:
        print(
            "Need at least two structures with both a crystal energy and thermal "
            "properties to compare."
        )
        return None

    # make legend/column labels unique if two folders share a name
    seen = {}
    for d in data:
        base = d["label"]
        n = seen.get(base, 0)
        seen[base] = n + 1
        if n:
            d["label"] = f"{base}#{n + 1}"
    labels = [d["label"] for d in data]

    # energy-critical INCAR consistency: a static-energy difference between
    # polymorphs is only meaningful if these match (see the lattice-energy tags)
    ref_incar = data[0]["incar"]
    for d in data[1:]:
        diffs = [
            tag
            for tag in ENERGY_CRITICAL_TAGS
            if ref_incar.get(tag) != d["incar"].get(tag)
        ]
        if diffs:
            print(
                f"WARNING: {d['label']} differs from {labels[0]} in energy-critical "
                f"INCAR tag(s): {', '.join(diffs)}. The static energy difference "
                "between polymorphs is only meaningful if these match."
            )

    # common temperature window and grid (phonopy's own T points within overlap)
    t_min = max(d["T"][0] for d in data)
    t_max = min(d["T"][-1] for d in data)
    if t_max <= t_min:
        print("The thermal-property temperature ranges do not overlap; cannot compare.")
        return None
    t0 = data[0]["T"]
    grid = t0[(t0 >= t_min) & (t0 <= t_max)]
    if grid.size < 2:
        print("Too few overlapping temperature points to compare.")
        return None
    free = np.vstack([np.interp(grid, d["T"], d["F"]) for d in data])  # (n, nT) eV/atom

    # most stable (lowest F) at each temperature, and the switch temperatures
    winner = np.argmin(free, axis=0)
    ref = int(winner[0])  # most stable at the lowest temperature
    switches = []
    for i in range(grid.size - 1):
        a, b = int(winner[i]), int(winner[i + 1])
        if a == b:
            continue
        d0 = free[a, i] - free[b, i]
        d1 = free[a, i + 1] - free[b, i + 1]
        t_cross = (
            grid[i]
            if d1 == d0
            else grid[i] + (grid[i + 1] - grid[i]) * (-d0) / (d1 - d0)
        )
        switches.append((float(t_cross), labels[a], labels[b]))

    # delta F relative to the low-T most stable structure, in meV/atom
    d_free_mev = (free - free[ref]) * 1000.0

    # ---- CSV ----
    out_dir = Path(output_dir) if output_dir else Path.cwd() / "polymorph_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = {"temperature_K": grid}
    for i, lab in enumerate(labels):
        table[f"F_{lab}_eV_per_atom"] = free[i]
    for i, lab in enumerate(labels):
        table[f"dF_{lab}_meV_per_atom"] = d_free_mev[i]
    csv_path = out_dir / "polymorph_free_energy.csv"
    pd.DataFrame(table).to_csv(csv_path, index=False)

    # ---- plot: absolute F/atom (top) and dF vs reference (bottom) ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    for i, lab in enumerate(labels):
        ax1.plot(grid, free[i], label=lab)
    ax1.set_ylabel("F = E_crystal + F_vib  (eV / atom)")
    ax1.set_title("Polymorph free energy vs temperature")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    for i, lab in enumerate(labels):
        ax2.plot(grid, d_free_mev[i], label=lab)
    ax2.axhline(0.0, color="grey", ls="--", lw=0.9)
    y_top = ax2.get_ylim()[1]
    for t_cross, _, _ in switches:
        ax2.axvline(t_cross, color="k", ls=":", lw=0.8)
        ax2.text(t_cross, y_top, f" {t_cross:.0f} K", rotation=90, va="top",
                 ha="left", fontsize=8)
    ax2.set_xlabel("Temperature (K)")
    ax2.set_ylabel(f"delta F vs {labels[ref]}  (meV / atom)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    pdf_path = out_dir / "polymorph_free_energy.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    # ---- report ----
    print(f"\n--- Polymorph free-energy comparison ({len(data)} structures) ---")
    print("Per atom, F(T) = E_crystal + F_vib(T) (gas-independent - valid for")
    print("relative stability; not an absolute free energy).")
    print(f"Most stable at {grid[0]:.0f} K: {labels[ref]}")
    if not switches:
        print(
            f"No stability crossover between {grid[0]:.0f} and {grid[-1]:.0f} K: "
            "MONOTROPIC over this range (the order does not reverse)."
        )
    else:
        print("Stability crossover(s) found -> ENANTIOTROPIC:")
        for t_cross, a, b in switches:
            print(
                f"  T ~ {t_cross:.1f} K: {b} becomes more stable than {a} above "
                "this temperature."
            )
    print(f"Data written to {csv_path}")
    print(f"Plot written to {pdf_path}")
    return csv_path


def phonopy_irreps(opt_folder_path, qpoint=(0, 0, 0)):
    """Label the phonon modes at a q-point by their irreducible representation.

    Runs ``phonopy-load phonopy_disp.yaml --irreps "qx qy qz"`` (Gamma by
    default), which assigns each mode a symmetry label and writes irreps.yaml -
    useful for mode assignment and IR/Raman activity. Returns the irreps.yaml
    path, or None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    # phonopy takes the q-point as a single space-separated string ("0 0 0")
    q_str = f"{qpoint[0]} {qpoint[1]} {qpoint[2]}"
    if _run_phonopy_load(
        phon,
        ["--irreps", q_str],
        f"determine irreducible representations at q=({q_str})",
    ) is None:
        return None

    if not (phon / "irreps.yaml").exists():
        print("ERROR: phonopy did not produce irreps.yaml.")
        return None

    analysis_dir = _relocate_to_analysis(phon, ["irreps.yaml"])
    irreps_yaml = analysis_dir / "irreps.yaml"
    print(f"Irreducible representations written to {irreps_yaml}.")
    return irreps_yaml


# How the dielectric tensor and Born effective charges are computed. Both write
# the same quantities to vasprun.xml, so the BORN step that follows is unchanged.
#
#   lepsilon  DFPT (density functional perturbation theory) - the default, and the
#             cheaper of the two.
#   lcalceps  finite electric field (PEAD). The fallback for the cases DFPT will
#             not do - VASP's DFPT is limited to LDA/GGA, so hybrids (LHFCALC)
#             and meta-GGAs (METAGGA) - or where its linear-response solver fails.
#
# VASP's DFPT only treats q = 0 (Gamma) perturbations. That is all this run
# needs: the Born charges, epsilon_inf and the ionic dielectric/piezo terms are
# Gamma-point quantities. Phonons at finite q come from phonopy's supercells.
#   auto      choose per structure from its INCAR (see :func:`born_auto_method`).
#
# The band gap is deliberately NOT a reason to switch to lcalceps: the finite
# field must satisfy e|E . a_i| < E_gap / (10 N_i) or the electrons tunnel
# across the gap (Zener breakdown; see safe_efield_pead), so a small gap makes
# PEAD *more* fragile, not less. The small-gap remedy is a denser k-mesh (see
# SMALL_GAP_KMESH_FACTOR). When lcalceps is used, the mesh is Gamma-centred and
# EFIELD_PEAD sized to the gap automatically (see _prepare_pead).
#
# VASP rejects having both switched on at once, so the chosen tag is set to .TRUE.
# and the other forced to .FALSE.
BORN_METHODS = ("lepsilon", "lcalceps")
BORN_METHOD_AUTO = "auto"

# This one run is the structure's ONLY dielectric calculation, so the ions are
# moved as well (IBRION 5-8): that adds the ionic contribution to the dielectric
# tensor (and the ionic piezoelectric tensor), which AMSET's static_dielectric
# needs and an IBRION = -1 run does not produce. The BORN file is unaffected -
# phonopy-vasp-born reads only the electronic epsilon and the Born charges.
#
#   IBRION 8  DFPT for the ions too - the default with LEPSILON
#   IBRION 6  finite differences - the route for LCALCEPS, and for LEPSILON
#             whenever DFPT's ionic response is unavailable: VASP does not
#             support IBRION 7/8 with van der Waals corrections (IVDW) or
#             hybrid functionals (LHFCALC)
BORN_IBRION_DFPT = 8
BORN_IBRION_FINITE_DIFF = 6
# finite-difference settings for IBRION 6: central differences, 0.015 A steps
BORN_FINITE_DIFF_TAGS = {"NFREE": 2, "POTIM": 0.015}


def born_ibrion(method, incar):
    """The IBRION for the dielectric run, and why (for the log).

    ``incar`` is the parsed INCAR the run will use; it decides whether DFPT's
    ionic response is available (see the notes above).
    """
    if method == "lcalceps":
        return BORN_IBRION_FINITE_DIFF, "finite differences (LCALCEPS)"
    ivdw = str(incar.get("IVDW", "0")).strip()
    if ivdw not in ("0", ""):
        return (
            BORN_IBRION_FINITE_DIFF,
            f"finite differences - DFPT ionic response is not available with "
            f"IVDW = {ivdw}",
        )
    beyond_gga = _beyond_gga_functional(incar)
    if beyond_gga:
        return (
            BORN_IBRION_FINITE_DIFF,
            f"finite differences - DFPT is limited to LDA/GGA ({beyond_gga})",
        )
    return BORN_IBRION_DFPT, "DFPT"


def _beyond_gga_functional(incar):
    """Name the functional in the parsed INCAR that VASP's DFPT cannot handle.

    VASP's DFPT routines are limited to LDA and GGA functionals (VASP manual,
    linear response), so a hybrid (LHFCALC) or a meta-GGA (METAGGA) rules them
    out - for the electronic response (LEPSILON) and the ionic one (IBRION 7/8)
    alike. Returns a short description for the log, or None for LDA/GGA.
    """
    if str(incar.get("LHFCALC", ".FALSE.")).upper().strip(".") in ("TRUE", "T"):
        return "hybrid functional, LHFCALC"
    metagga = str(incar.get("METAGGA", "")).strip().upper()
    if metagga not in ("", "NONE", "--"):
        return f"meta-GGA, METAGGA = {metagga}"
    return None


def born_auto_method(incar):
    """The dielectric method ``auto`` resolves to, and why (for the log).

    DFPT (LEPSILON) for LDA/GGA; the finite-field route (LCALCEPS) for a hybrid
    or meta-GGA, which VASP's DFPT does not support. The band gap is not
    consulted: see the note above BORN_METHODS.
    """
    beyond_gga = _beyond_gga_functional(incar)
    if beyond_gga:
        return "lcalceps", f"{beyond_gga} - DFPT is limited to LDA/GGA"
    return "lepsilon", "LDA/GGA functional - DFPT is the cheaper, standard route"

# Gaps (eV) that decide whether Born charges are meaningful at all. Both the
# dielectric tensor and the Born charges are defined for an insulator; in a metal
# the electrons screen the field completely and neither quantity exists. A small
# but finite gap is computable yet delicate - the linear response is stiff, and a
# k-mesh that was fine for the total energy usually is not.
METALLIC_GAP = 0.05
NEAR_METALLIC_GAP = 0.5

# For a small gap the dielectric run's k-mesh is scaled up from the optimisation's
# by this factor per axis (about 3.4x the k-points): the electronic response
# converges much more slowly with k than the total energy the optimisation mesh
# was converged for.
SMALL_GAP_KMESH_FACTOR = 1.5


def densify_kmesh(mesh, factor=SMALL_GAP_KMESH_FACTOR):
    """Scale a k-mesh up by ``factor``, keeping each axis's parity.

    Odd meshes contain Gamma and even Monkhorst-Pack ones are shifted off it;
    flipping parity would change which points (and, on hexagonal cells, which
    symmetry) the mesh samples, so a parity change is rounded up to the next
    matching size. Axes with a single point (vacuum directions) stay at 1.
    """
    dense = []
    for n in mesh:
        if n <= 1:
            dense.append(n)
            continue
        m = math.ceil(n * factor)
        if m % 2 != n % 2:
            m += 1
        dense.append(m)
    return dense


def _densify_kpoints_file(kpoints_path, factor=SMALL_GAP_KMESH_FACTOR):
    """Scale an automatic-mesh KPOINTS file in place; return (old, new) or None.

    Only the subdivisions line changes - the comment, scheme (Gamma or
    Monkhorst-Pack) and shift are kept. Returns None, leaving the file alone,
    for anything other than an automatic three-integer mesh (an explicit
    k-list, or the fully-automatic length mode).
    """
    parsed = _automatic_mesh(kpoints_path)
    if parsed is None:
        return None
    lines, old = parsed
    new = densify_kmesh(old, factor)
    lines[3] = f"{new[0]}  {new[1]}  {new[2]}\n"
    Path(kpoints_path).write_text("".join(lines))
    return old, new


def _automatic_mesh(kpoints_path):
    """(lines, mesh) for an automatic three-integer KPOINTS mesh, else None."""
    lines = Path(kpoints_path).read_text().splitlines(keepends=True)
    try:
        if len(lines) < 4 or int(lines[1].split()[0]) != 0:
            return None
        mesh = [int(x) for x in lines[3].split()[:3]]
    except (ValueError, IndexError):
        return None
    return (lines, mesh) if len(mesh) == 3 else None


def _gamma_centre_kpoints(kpoints_path):
    """Make an automatic mesh Gamma-centred in place; True if it was changed.

    Applied to every dielectric/Born run. VASP's PEAD (LCALCEPS) routines "only
    work for regular meshes of k-points that include the Gamma-point" (VASP
    wiki, EFIELD_PEAD), and for DFPT an even Monkhorst-Pack mesh, shifted off
    Gamma, breaks the symmetry of hexagonal and fcc lattices. The workflow now
    writes Gamma meshes, but optimisations set up before that carry MP ones.
    The subdivisions and shift line are kept; only the scheme line changes.
    """
    parsed = _automatic_mesh(kpoints_path)
    if parsed is None:
        return False
    lines, _ = parsed
    if lines[2].strip()[:1].upper() == "G":
        return False
    lines[2] = "Gamma\n"
    Path(kpoints_path).write_text("".join(lines))
    return True


# VASP's EFIELD_PEAD default (eV/Angstrom per Cartesian direction) with
# LCALCEPS; values below EFIELD_PEAD_MIN are reset to the default by VASP.
EFIELD_PEAD_DEFAULT = 0.01
EFIELD_PEAD_MIN = 1e-5

# EDIFF (eV) for a finite-field run. VASP converges the field-polarised ground
# state to EDIFF/100, which "may be very costly and in rare cases even
# impossible" (VASP wiki, EFIELD_PEAD) - the phonon template's 1E-08 would ask
# for 1E-10. 1E-06 is the wiki's own PEAD example, and also meets the
# finite-difference forces' need for EDIFF <= 1E-06 (VASP wiki, IBRION).
PEAD_EDIFF = 1e-6


def safe_efield_pead(gap, lattice_lengths, mesh):
    """Largest finite field (eV/A) that keeps PEAD clear of Zener breakdown.

    VASP warns - and past it the electric enthalpy loses its minimum - unless
    e|E . a_i| < E_gap / (10 N_i) for every lattice vector a_i, with N_i the
    k-points along b_i (VASP wiki, EFIELD_PEAD). The field is applied along
    each Cartesian axis in turn, so |E . a_i| <= E |a_i| is the worst case,
    giving E < E_gap / (10 max_i |a_i| N_i).
    """
    worst = max(a * n for a, n in zip(lattice_lengths, mesh))
    return gap / (10.0 * worst)


def _floor_2sf(x):
    """Round a positive number down to two significant figures."""
    step = 10.0 ** (math.floor(math.log10(x)) - 1)
    return math.floor(x / step) * step


def _set_pead_ediff(incar_path):
    """Set EDIFF to PEAD_EDIFF for a finite-field run, logging any change.

    Set both ways: a tighter value makes the EDIFF/100 field-polarised
    convergence impractical, a looser one is too coarse for the
    finite-difference forces (IBRION 6) the same run computes.
    """
    current = vp.parse_incar(incar_path).get("EDIFF")
    try:
        if current is not None and math.isclose(float(current), PEAD_EDIFF):
            return
    except (TypeError, ValueError):
        pass
    vp.incar_change(incar_path, ["EDIFF"], [f"{PEAD_EDIFF:.0E}"], add_missing=True)
    print(
        f"EDIFF set to {PEAD_EDIFF:.0E} (was {current}) for the finite-field run: "
        "VASP converges the field-polarised state to EDIFF/100."
    )


def _prepare_pead(born_folder_path, gap):
    """Check a finite-field (LCALCEPS) run's mesh; return a field to set or None.

    The caller has already Gamma-centred the KPOINTS (PEAD needs Gamma in the
    mesh). Checks VASP's default field against the gap condition (see
    safe_efield_pead) and returns a smaller EFIELD_PEAD (eV/A) when the default
    would break down, or None when the default is safe or the check cannot be
    made.
    """
    kpoints_path = born_folder_path / "KPOINTS"
    parsed = _automatic_mesh(kpoints_path)
    if parsed is None:
        print(
            "WARNING: KPOINTS is not an automatic mesh - check it is regular and "
            "includes Gamma, as VASP's finite-field (PEAD) routines require."
        )
        return None
    if gap is None or gap <= METALLIC_GAP:
        print(
            "WARNING: no band gap to size EFIELD_PEAD against; VASP's default "
            f"({EFIELD_PEAD_DEFAULT} eV/A) is used - watch the OUTCAR for its "
            "field-too-large warning."
        )
        return None
    try:
        lengths = vp.get_lattice_lengths_from_poscar(born_folder_path / "POSCAR")
    except (OSError, ValueError, StopIteration):
        print("WARNING: could not read the lattice to size EFIELD_PEAD.")
        return None

    _, mesh = parsed
    limit = safe_efield_pead(gap, lengths, mesh)
    if limit >= EFIELD_PEAD_DEFAULT:
        return None
    field = _floor_2sf(limit)
    if field < EFIELD_PEAD_MIN:
        print(
            f"WARNING: the gap ({gap:.3f} eV) and k-mesh "
            f"{'x'.join(map(str, mesh))} only allow a field below "
            f"{EFIELD_PEAD_MIN} eV/A, which VASP resets to its default - the "
            "finite-field run is likely to break down. Prefer DFPT (LEPSILON) "
            "if the functional allows it."
        )
        return None
    print(
        f"EFIELD_PEAD set to {field:.2g} eV/A (VASP default "
        f"{EFIELD_PEAD_DEFAULT}): the largest field below the Zener limit "
        f"E_gap/(10 |a_i| N_i) for a {gap:.3f} eV gap on a "
        f"{'x'.join(map(str, mesh))} mesh."
    )
    return field


# Semi-local functionals (PBE) close small gaps, so a narrow-gap semiconductor
# can look metallic in the optimisation's bands - and a "metal" gets no BORN,
# no NAC in phono3py and no POP frequency for AMSET. Either of these says it is
# a semiconductor after all: an HSE06 gap from Branch B (band_gap.yaml), or an
# empty file with this name in the structure's folder, made by the user.
SEMICONDUCTOR_MARKER = "treat_as_semiconductor"


def _hybrid_gap(opt_folder_path):
    """The HSE06 gap Branch B recorded (band_gap.yaml), or None."""
    import yaml

    path = _analysis_folder(opt_folder_path, ANALYSIS_SUBDIRS[ELEC_DIR_NAME]) / (
        "band_gap.yaml"
    )
    try:
        record = yaml.safe_load(path.read_text()) or {}
        return float(record["hybrid_gap"]["gap"])
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        return None


def semiconductor_reason(opt_folder_path):
    """Why a structure whose semi-local bands have no gap is still treated as
    a semiconductor - the marker file or an HSE06 gap - or None."""
    if (Path(opt_folder_path).parent / SEMICONDUCTOR_MARKER).exists():
        return f"marked as a semiconductor (the {SEMICONDUCTOR_MARKER} file)"
    hybrid = _hybrid_gap(opt_folder_path)
    if hybrid is not None and hybrid > METALLIC_GAP:
        return f"HSE06 gap {hybrid:.3f} eV"
    return None


def born_status(opt_folder_path):
    """Whether this structure has the BORN file its later stages need.

    There is ONE dielectric/Born-charge calculation per structure
    (2_phonopy_calcs/born_calc) and ONE BORN file built from it
    (2_phonopy_calcs/BORN). The phonopy NAC, the phono3py NAC and the POP
    frequency all read that file - the phono3py folder only ever holds a copy -
    so this is the single place the "is it there, and does it need to be" answer
    comes from. Returns ``(status, gap_eV)`` with status one of:

        "present"  a BORN file phonopy can read is in the harmonic folder
        "metal"    no BORN, and none is defined (gap <= METALLIC_GAP)
        "missing"  no BORN, but the material is gapped - NAC would be skipped
        "unknown"  no BORN, and the band gap could not be read to judge

    A gap at or below METALLIC_GAP still counts as gapped ("missing") when
    :func:`semiconductor_reason` gives a reason. ``gap_eV`` is the semi-local
    gap, None when it was not read (it is not needed when present). An
    unreadable BORN file counts as no BORN file.
    """
    if born_ok(_phon_folder(opt_folder_path) / "BORN"):
        return "present", None
    gap_result = vp.get_band_gap_from_dir(opt_folder_path)
    if gap_result is None:
        return "unknown", None
    gap = gap_result[0]
    if gap <= METALLIC_GAP and not semiconductor_reason(opt_folder_path):
        return "metal", gap
    return "missing", gap


def _gapless_semiconductor_warning(gap, reason):
    """The caveat for a dielectric run on bands with no gap, for a structure
    treated as a semiconductor all the same."""
    return (
        f"WARNING: the semi-local bands have no gap ({gap:.3f} eV), but this "
        f"structure is treated as a semiconductor ({reason}). A dielectric run on "
        "gapless bands can fail or give a very large epsilon_inf: check the "
        "result before using it, or set the run up with a functional that opens "
        "the gap (+U or a hybrid INCAR in born_calc)."
    )


def report_band_gap(opt_folder_path):
    """Report the band gap of the optimised calculation, and what it means for BORN.

    Reads the eigenvalue occupancies from the last completed run in the
    optimisation folder (see :func:`gogophono.tools.vasp_parse.get_band_gap`) and
    says whether the dielectric/Born-charge calculation is worth attempting: the
    quantities it produces only exist for an insulator. Returns the gap in eV, or
    None if no readable EIGENVAL was found.
    """
    result = vp.get_band_gap_from_dir(opt_folder_path)
    if result is None:
        print(
            f"ERROR: no readable EIGENVAL in {opt_folder_path} (or its Opt-XXX "
            "subfolders); cannot determine the band gap."
        )
        return None

    gap, vbm, cbm = result
    print(f"Band gap: {gap:.3f} eV  (VBM {vbm:.3f} eV, CBM {cbm:.3f} eV)")

    reason = semiconductor_reason(opt_folder_path) if gap <= METALLIC_GAP else None
    if reason:
        print(_gapless_semiconductor_warning(gap, reason))
    elif gap <= METALLIC_GAP:
        print(
            "*** METALLIC. The dielectric tensor and Born effective charges are "
            "not defined for a metal - the conduction electrons screen the field "
            "completely - so there is no BORN file to compute and no LO-TO "
            "splitting to correct for. Run the band/DOS steps without one. ***\n"
            "If it is a semiconductor whose gap PBE closes, run the HSE06 gap "
            f"(Branch B) or create an empty file named {SEMICONDUCTOR_MARKER} in "
            "the structure's folder, then submit this run again."
        )
    elif gap < NEAR_METALLIC_GAP:
        print(
            f"WARNING: small gap ({gap:.3f} eV). The Born charges are defined but "
            "the dielectric response converges slowly with k-points, so the BORN "
            f"run's k-mesh is scaled up {SMALL_GAP_KMESH_FACTOR}x per axis from "
            "the optimisation's automatically (keep ISMEAR = 0 with a small "
            "SIGMA). Stay with DFPT (LEPSILON): the finite-field (LCALCEPS) "
            "method is more fragile at small gaps, where its field can drive "
            "Zener breakdown across the gap."
        )
    else:
        print(
            "Insulating: DFPT (LEPSILON) is appropriate for the dielectric "
            "tensor and Born charges."
        )
    return gap


def phonopy_born_submit(
    opt_folder_path,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
    method=BORN_METHOD_AUTO,
):
    """Submit the calculation that yields the dielectric tensor and Born charges.

    Sets up a ``born_calc`` subfolder with the phonon unit cell and an INCAR that
    makes VASP compute the macroscopic dielectric tensor and Born effective
    charges, by DFPT or by finite electric field depending on ``method`` (see
    :data:`BORN_METHODS`; ``"auto"`` picks per structure via
    :func:`born_auto_method`), with the ions moved (IBRION 8, or 6 - see
    :func:`born_ibrion`) so the same run also gives the ionic dielectric and
    piezoelectric contributions AMSET needs. This is the structure's only
    dielectric calculation: BORN, the POP frequency and the AMSET dielectric
    settings all come from it. The BORN file is
    generated from the result afterwards (BORN menu, option 3). Only needed for
    polar/insulating systems where LO-TO splitting matters - the band gap is
    reported first, since neither quantity exists for a metal. For a small gap
    the k-mesh is densified (see :data:`SMALL_GAP_KMESH_FACTOR`).
    """
    if method not in (*BORN_METHODS, BORN_METHOD_AUTO):
        print(
            f"ERROR: unknown BORN method '{method}'; expected one of "
            f"{(*BORN_METHODS, BORN_METHOD_AUTO)}."
        )
        return

    python_template_dir = files("gogophono") / "templates" / "python_jobs"

    phon_folder_path = _phon_folder(opt_folder_path)
    if not phon_folder_path.is_dir():
        print(
            f"ERROR: phonopy folder {phon_folder_path} not found. "
            "Create displaced supercells first (Force generation, option 1)."
        )
        return

    # the DFPT run needs the same unit-cell inputs as the force calculations
    missing = [
        name
        for name in ("POSCAR", "POTCAR", "INCAR", "KPOINTS")
        if not (phon_folder_path / name).exists()
    ]
    if missing:
        print(
            f"ERROR: missing VASP input(s) {missing} in {phon_folder_path}. "
            "Set up the displaced supercells first (Force generation, option 1)."
        )
        return

    born_folder_path = Path(phon_folder_path / "born_calc")
    os.makedirs(born_folder_path, exist_ok=True)

    # copy the unit-cell inputs across
    for name in ("POSCAR", "POTCAR", "INCAR"):
        shutil.copy(phon_folder_path / name, born_folder_path / name)

    # re-seed MAGMOM from the unit cell. The shared phonon INCAR is rewritten by
    # phonopy_forces_submit to carry one MAGMOM entry per *supercell* atom, and
    # the force calculations are normally run before this one - so the INCAR just
    # copied would carry (na*nb*nc) times too many entries for the unit cell this
    # run uses. A MAGMOM whose count does not match NIONS makes VASP fall back to
    # defaults or abort, silently costing the Born charges this run exists for.
    born_incar_path = Path(born_folder_path / "INCAR")
    if "MAGMOM" in vp.parse_incar(born_incar_path):
        # the stored magnetic order when there is one (the unit cell maps
        # onto itself), else the composition heuristic
        magmom = vp.supercell_magmom(
            born_folder_path / "POSCAR", born_folder_path / "POSCAR"
        )
        vp.incar_change(born_incar_path, ["MAGMOM"], [vp.format_magmom(magmom)])

    # KPOINTS is the exception: the phonopy folder's mesh was divided down by the
    # supercell multipliers for the (much larger) displaced supercells, but this
    # run is on the unit cell, so that mesh would under-sample it badly - and the
    # dielectric tensor / Born charges are sensitive to k-sampling. Take the
    # converged unit-cell mesh straight from the optimisation instead, falling
    # back to the phonopy folder's only when there is no optimisation to inherit.
    opt_kpoints = Path(opt_folder_path) / "KPOINTS"
    src_kpoints = opt_kpoints if opt_kpoints.exists() else phon_folder_path / "KPOINTS"
    shutil.copy(src_kpoints, born_folder_path / "KPOINTS")

    # Gamma-centre it whatever the method: PEAD needs Gamma in the mesh, and for
    # DFPT an even Monkhorst-Pack mesh (optimisations set up before the workflow
    # switched to Gamma meshes) breaks hexagonal/fcc symmetry - see
    # _gamma_centre_kpoints. Done before densifying, which keeps the scheme.
    if _gamma_centre_kpoints(born_folder_path / "KPOINTS"):
        print(
            "KPOINTS switched from Monkhorst-Pack to Gamma-centred for the "
            "dielectric run (same subdivisions)."
        )

    # warn (but carry on - the user asked for this run) when the bands say the
    # quantities this computes do not exist
    gap_result = vp.get_band_gap_from_dir(opt_folder_path)
    gap = gap_result[0] if gap_result is not None else None
    reason = (
        semiconductor_reason(opt_folder_path)
        if gap is not None and gap <= METALLIC_GAP else None
    )
    if reason:
        print(_gapless_semiconductor_warning(gap, reason))
    elif gap is not None and gap <= METALLIC_GAP:
        print(
            f"*** WARNING: the optimisation has no band gap ({gap:.3f} eV). "
            "The dielectric tensor and Born charges are not defined for a metal, "
            "so this run will not give a usable BORN file. ***"
        )
    elif gap is not None and gap < NEAR_METALLIC_GAP:
        # the response converges far more slowly with k than the total energy
        # the optimisation mesh was converged for. The KPOINTS was copied fresh
        # just above, so a re-submission never compounds the scaling.
        scaled = _densify_kpoints_file(born_folder_path / "KPOINTS")
        if scaled is None:
            print(
                f"WARNING: small gap ({gap:.3f} eV) but KPOINTS is not an "
                "automatic mesh, so it was left as is - check it is dense enough "
                "for the dielectric response."
            )
        else:
            old, new = scaled
            print(
                f"Small gap ({gap:.3f} eV): k-mesh densified "
                f"{'x'.join(map(str, old))} -> {'x'.join(map(str, new))} for the "
                "dielectric response."
            )

    # resolve "auto" from the functional in the INCAR this run will use
    if method == BORN_METHOD_AUTO:
        method, reason = born_auto_method(vp.parse_incar(born_incar_path))
        print(f"Dielectric method (auto): {method.upper()} - {reason}.")
    efield = None
    if method == "lcalceps":
        efield = _prepare_pead(born_folder_path, gap)

    # switch the INCAR to a dielectric + Born-charge calculation, by the chosen
    # method, with the ions moved too so the ionic dielectric contribution comes
    # out of the same run (see born_ibrion). NSW = 1 is what VASP expects for
    # IBRION 5-8. ISIF depends on the route: DFPT (IBRION 8) has no strain
    # perturbation (VASP wiki, phonons from DFPT), so ISIF = 3 strains nothing -
    # the SrTiO3 reference run at IBRION 8 / ISIF 3 printed the internal-strain
    # tensor and the IONIC piezoelectric contribution with no strained cells.
    # Under finite differences (IBRION 6) ISIF >= 3 would add strained cells,
    # i.e. a full elastic calculation, so ISIF = 2 there. Should a run print no
    # ionic piezo table, vasp_tensors reports the piezo tensor as missing rather
    # than passing the clamped-ion part to AMSET. LREAL = .FALSE. for the response.
    # The method not chosen is forced off - VASP refuses both at once. These are
    # added if absent: a user's template copy in ~/.config is never refreshed, so
    # one made before LCALCEPS was shipped lacks it, and a replace-only change
    # would leave the chosen method unset (an ordinary static run, empty BORN).
    chosen, other = (
        ("LEPSILON", "LCALCEPS")
        if method == "lepsilon"
        else ("LCALCEPS", "LEPSILON")
    )
    ibrion, ibrion_reason = born_ibrion(method, vp.parse_incar(born_incar_path))
    vp.incar_change(
        born_incar_path,
        [chosen, other, "LREAL"],
        [".TRUE.", ".FALSE.", ".FALSE."],
        add_missing=True,
    )
    isif = 3 if ibrion == BORN_IBRION_DFPT else 2
    vp.incar_change(
        born_incar_path, ["IBRION", "NSW", "ISIF"], [ibrion, 1, isif], add_missing=True
    )
    if ibrion == BORN_IBRION_FINITE_DIFF:
        vp.incar_change(
            born_incar_path,
            list(BORN_FINITE_DIFF_TAGS),
            list(BORN_FINITE_DIFF_TAGS.values()),
            add_missing=True,
        )
    if efield is not None:
        vp.incar_change(
            born_incar_path,
            ["EFIELD_PEAD"],
            [f"{efield:.2g} {efield:.2g} {efield:.2g}"],
            add_missing=True,
        )
    if method == "lcalceps":
        _set_pead_ediff(born_incar_path)
    print(f"Ionic contribution by {ibrion_reason} (IBRION = {ibrion}).")

    # size cores/nodes from the unit cell (no-op unless auto mode)
    resources = hpc.resolve_resources_for_poscar(
        resources, born_folder_path / "POSCAR"
    )

    # strip NCORE *and* NPAR, unlike every other run here. VASP's linear-response
    # routines change the k-point set part-way through, which it only permits when
    # NPAR equals the number of nodes - otherwise it aborts with "I REFUSE TO
    # CONTINUE WITH THIS SICK JOB". NCORE is not a way out: VASP converts it to
    # NPAR = (total ranks) / NCORE internally, so setting it trips the same check.
    # With neither tag VASP defaults to NPAR = number of ranks, which is accepted;
    # the band-level parallelism this gives up costs little on a unit cell.
    vp.incar_change(born_incar_path, ["NCORE", "NPAR"], [None, None])

    # copy the single-run driver and submit
    python_template_path = Path(python_template_dir / "run_phon_born.py")
    shutil.copy(python_template_path, born_folder_path)

    sub_job_path = Path(born_folder_path / "phonopy_born_VASP.sub")
    script_contents = hpc.write_job_script(
        "run_phon_born.py",
        "VASP_phon_born",
        resources.cores,
        resources.time,
        resources.nodes,
    )
    with open(sub_job_path, "w") as jobscript:
        jobscript.write(script_contents)

    method_name = "DFPT" if method == "lepsilon" else "finite-field (PEAD)"
    print(
        f"Submitting {method_name} dielectric/Born-charge calculation "
        f"({chosen} = .TRUE.) in {born_folder_path}."
    )
    _submit_or_dry(sub_job_path, dry_run)


def _primitive_matrix(disp_yaml_path):
    """The 3x3 primitive matrix phonopy recorded in phonopy_disp.yaml, or None.

    None (no key - the displacements used the unit cell as the primitive cell -
    or an unreadable file) means phonopy-vasp-born's own default, the identity.
    """
    import yaml

    try:
        with open(disp_yaml_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        matrix = data.get("primitive_matrix")
        rows = [[float(v) for v in row] for row in matrix]
    except Exception:
        return None
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        return None
    return rows


# which run the BORN file was last built from, beside it in the phonopy folder
BORN_SOURCE_RECORD = "born_source.json"

# the first line of the BORN block phonopy-vasp-born prints
_BORN_HEADER = "# epsilon and Z* of atoms"


def born_problem(born_path):
    """Why phonopy could not read the BORN file at ``born_path``, or None.

    "not found" when there is no file; otherwise what is wrong with its shape
    (see :func:`tensor_frames.parse_born_text`). A file that is there but
    unreadable stops every phonopy run in its folder, since phonopy v4 reads
    any BORN beside phonopy_disp.yaml.
    """
    born_path = Path(born_path)
    if not born_path.is_file():
        return "not found"
    try:
        tensor_frames.parse_born_text(born_path.read_text())
    except (OSError, ValueError) as exc:
        return str(exc)
    return None


def born_ok(born_path):
    """True when ``born_path`` is a BORN file phonopy can read."""
    return born_problem(born_path) is None


def born_unreadable(born_path):
    """True when a BORN file is there but phonopy could not read it."""
    problem = born_problem(born_path)
    return problem is not None and problem != "not found"


def _born_from_stdout(stdout):
    """``(born_text, other_lines)`` from phonopy-vasp-born's stdout.

    phonopy also prints notes to stdout (for example "Hint: vaspout.h5 found
    alongside vasprun.xml" when VASP wrote both), so the BORN block is taken
    from its header line on, and the rest returned apart. ``born_text`` is None
    when there is no BORN block.
    """
    lines = stdout.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(_BORN_HEADER):
            return "\n".join(lines[index:]).rstrip() + "\n", lines[:index]
    return None, lines


def read_born_source(opt_folder_path):
    """The folder the BORN file was built from, or None when not recorded
    (BORN files made before the record was kept came from born_calc)."""
    struct = Path(opt_folder_path).parent
    try:
        data = json.loads((_phon_folder(opt_folder_path) / BORN_SOURCE_RECORD).read_text())
        return (struct / data["folder"]).resolve()
    except (OSError, ValueError, KeyError, TypeError):
        return None


def phonopy_born_generate(opt_folder_path, source=None):
    """Generate the BORN file from a completed dielectric/Born-charge calculation.

    Runs ``phonopy-vasp-born`` on born_calc/vasprun.xml (with the primitive
    matrix recorded in phonopy_disp.yaml, to match the primitive cell used for
    the displacements) and writes the result to a
    BORN file in the phonopy folder, where phonopy-load picks it up for the
    non-analytical term correction. Works for either method the run was set up
    with (LEPSILON or LCALCEPS). ``source`` reads another finished run with the
    same inputs instead - one of Branch B's denser dielectric meshes, when the
    BORN run's own mesh is not converged. Which run was used is recorded in
    :data:`BORN_SOURCE_RECORD`. Returns the BORN path, or None on failure.
    """
    phon_folder_path = _phon_folder(opt_folder_path)
    born_folder_path = Path(source) if source else Path(phon_folder_path / "born_calc")

    vasprun_path = Path(born_folder_path / "vasprun.xml")
    if not vasprun_path.exists():
        print(
            f"ERROR: {vasprun_path} not found. Run the dielectric/Born-charge "
            "calculation first (BORN menu, option 2)."
        )
        return None

    # confirm the run actually finished before trusting its output
    if vp.check_complete(born_folder_path / "OUTCAR") == -1:
        print(
            "ERROR: the dielectric/Born-charge calculation in "
            f"{born_folder_path} did not complete cleanly; not generating BORN."
        )
        return None

    # phonopy-vasp-born reads vasprun.xml and prints the BORN file to stdout.
    # The Born charges it lists are those of the independent atoms of the
    # PRIMITIVE cell, so it must be told the primitive matrix the displacements
    # were built with. It only accepts numbers ('--pa=auto' makes it crash), so
    # the matrix phonopy recorded in phonopy_disp.yaml is passed explicitly.
    born_args = ["phonopy-vasp-born"]
    primitive = _primitive_matrix(phon_folder_path / "phonopy_disp.yaml")
    if primitive is not None:
        born_args.append("--pa=" + " ".join(f"{v:.12g}" for row in primitive for v in row))
    born_args.append("vasprun.xml")
    try:
        result = sp.run(
            born_args,
            cwd=born_folder_path,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        print(
            "ERROR: 'phonopy-vasp-born' command not found. "
            "Is phonopy installed / the anaconda module loaded?"
        )
        return None
    except sp.CalledProcessError as e:
        # phonopy-vasp-born writes its diagnostics to stdout as well as stderr,
        # so combine both - otherwise the real reason for the failure is hidden.
        print("ERROR: phonopy-vasp-born failed to generate the BORN data.")
        print((e.stdout or "") + (e.stderr or ""))
        return None

    # keep only the BORN block, and check it reads before replacing any BORN
    # already there: a broken file would stop every later phonopy run here
    born_text, other = _born_from_stdout(result.stdout)
    problem = None
    if born_text is None:
        problem = "no BORN block in its output"
        if any(line.startswith("# Symmetry broken") for line in other):
            problem = (
                "the Born charges break the crystal's symmetry (check the "
                "dielectric run's k-mesh and that it used the phonon POSCAR)"
            )
    else:
        try:
            tensor_frames.parse_born_text(born_text)
        except ValueError as exc:
            problem = str(exc)
    if problem:
        print(f"ERROR: phonopy-vasp-born gave no usable BORN data: {problem}.")
        print(result.stdout + (result.stderr or ""))
        return None

    born_path = Path(phon_folder_path / "BORN")
    with open(born_path, "w") as born_file:
        born_file.write(born_text)
    struct = Path(opt_folder_path).parent
    try:
        relative = Path(os.path.relpath(born_folder_path.resolve(), struct.resolve()))
        (phon_folder_path / BORN_SOURCE_RECORD).write_text(
            json.dumps({"folder": relative.as_posix()}, indent=2)
        )
    except (OSError, ValueError):
        pass

    print(
        f"BORN file written to {born_path}. It will be used automatically for "
        "LO-TO splitting in the band/DOS steps."
    )
    # the dielectric tensor and Born charges also in the IEEE frame and the
    # input's axes, for reading and comparison (BORN itself stays as phonopy
    # needs it, in the calculation frame)
    try:
        tables = tensor_frames.write_born_frames(born_path, phon_folder_path / "POSCAR")
    except Exception as exc:
        tables = None
        print(f"WARNING: BORN tensors not rotated into the IEEE/input frames ({exc}).")
    if tables:
        print(f"  Dielectric tensor and Born charges in every frame: {tables}")

    # this is the single source of BORN: the phono3py folder only holds a copy,
    # so refresh that copy now rather than leave a stale (or absent) one for the
    # conductivity runs to pick up
    phon3_folder_path = Path(opt_folder_path).parent / PHON3PY_DIR_NAME
    if phon3_folder_path.is_dir():
        shutil.copy(born_path, phon3_folder_path / "BORN")
        print(f"  ...and copied to {phon3_folder_path} for the phono3py stage.")
    return born_path


def phonopy_pop_frequency(opt_folder_path):
    """Compute the effective polar optical phonon (POP) frequency.

    Writes the Gamma-point modes (with eigenvectors) to mesh.yaml, then averages
    their frequencies weighted by how strongly each mode couples to the electric
    field - once with AMSET's own weighting and once by IR activity (see
    :mod:`gogophono.phonopy_calcs.CalcPOP`). The AMSET value is what its
    ``pop_frequency`` setting expects. They are written to pop_frequency.yaml in
    the structure's analysis/phonons folder, with the same AMSET weighting by
    AMSET's own Lebedev quadrature alongside for comparison.

    Needs the Born effective charges, so the DFPT run and the BORN file must be
    done first. Returns the pop_frequency.yaml path, or None on failure.
    """
    phon = _phon_folder(opt_folder_path)
    if not _require_postprocess_inputs(phon):
        return None

    born_path = Path(phon / "BORN")
    if not born_path.exists():
        print(
            f"ERROR: BORN not found in {phon}. The POP frequency needs the Born "
            "effective charges - submit the DFPT calculation and generate the "
            "BORN file first (BORN menu, options 2 and 3)."
        )
        return None

    # a 1x1x1 mesh samples Gamma alone, which is all the POP average uses; a
    # denser mesh would write every q-point's eigenvectors into mesh.yaml and the
    # file would be enormous for no benefit
    if _run_phonopy_load(
        phon,
        ["--mesh", "1", "1", "1", "--eigvecs"],
        "write the Gamma-point modes (mesh.yaml)",
    ) is None:
        return None

    mesh_yaml = Path(phon / "mesh.yaml")
    if not mesh_yaml.exists():
        print("ERROR: phonopy did not produce mesh.yaml.")
        return None

    try:
        results = calc_pop.calculate_pop_frequencies(mesh_yaml, born_path)
    except ImportError as exc:
        print(f"ERROR: {exc}")
        return None
    if results is None:
        return None

    def _fmt(value):
        return "null" if value is None else f"{value:.4f}"

    # mesh.yaml stays in the calculation folder: phonopy rewrites it on every
    # mesh run (a later DOS would leave a newer one behind), so it is an
    # intermediate like phonopy.yaml rather than a result. Only the summary is
    # an analysis product.
    # grouped with the phonon results: it is computed here from the Gamma modes
    # and Born charges, even though AMSET is what consumes it
    analysis_dir = _analysis_folder(opt_folder_path, "phonons")
    analysis_dir.mkdir(parents=True, exist_ok=True)
    pop_path = analysis_dir / "pop_frequency.yaml"
    with open(pop_path, "w") as pop_file:
        pop_file.write(
            "# Effective polar optical phonon frequency (THz), averaged over the\n"
            "# Gamma-point modes. 'pop_frequency' uses AMSET's own weighting, with\n"
            "# its spherical average done exactly, and is the value for AMSET's\n"
            "# pop_frequency setting. For comparison only:\n"
            "#   pop_frequency_amset_lebedev - the same weighting by the Lebedev\n"
            "#     quadrature AMSET's phonon_frequency.py tool uses (pymatgen's\n"
            "#     quad_data.json), i.e. AMSET's tool to the last digit\n"
            "#   pop_frequency_ir_weighted - weighted by IR intensity instead\n"
            f"pop_frequency: {_fmt(results['amset'])}\n"
            f"pop_frequency_amset_lebedev: {_fmt(results.get('amset_lebedev'))}\n"
            f"pop_frequency_ir_weighted: {_fmt(results['ir'])}\n"
        )

    print(
        f"POP frequency (AMSET weighting): {_fmt(results['amset'])} THz\n"
        f"  AMSET tool (Lebedev quadrature): "
        f"{_fmt(results.get('amset_lebedev'))} THz\n"
        f"POP frequency (IR-weighted):     {_fmt(results['ir'])} THz\n"
        f"Written to {pop_path}."
    )
    return pop_path


# --- Quasi-harmonic approximation (QHA) ------------------------------------
# The QHA needs phonons at several lattice volumes. The three stages below map
# to the QHA sub-menu: (1) scale the optimised cell to each volume and submit
# its energy calculation, (2) build displacements and submit force calcs per
# volume, (3) collect FORCE_SETS + thermal properties, assemble the E-V curve
# and run phonopy-qha.


def _qha_folder(opt_folder_path):
    """The QHA folder that sits alongside the optimisation folder.

    QHA is optional and off the numbered pipeline, so it is plain ``qha_calcs``.
    A folder from before that rename (``3_qha_calcs``, which would now collide
    with the phono3py slot) is still returned when it is the only one present, so
    runs made under the old name keep working.
    """
    parent = Path(opt_folder_path).parent
    current = Path(parent / QHA_DIR_NAME)
    if not current.exists():
        legacy = Path(parent / LEGACY_QHA_DIR_NAME)
        if legacy.is_dir():
            return legacy
    return current


def _qha_vol_dirs(qha_folder):
    """Volume folders in strain order (the vol_NN_ index prefix sorts them)."""
    return sorted(d for d in qha_folder.glob("vol_*") if d.is_dir())


def _qha_volume_energy(vol_dir):
    """Final static/relaxed energy (eV) for a QHA volume, or None if incomplete.

    A static single point (run_single.py) leaves OUTCAR in the volume folder; a
    fixed-volume relaxation (run_opt.py) runs in Opt-XXX subfolders, so the last
    one holds the converged energy.
    """
    energy = vp.read_outcar_energy(vol_dir / "OUTCAR")
    if energy is not None:
        return energy
    opt_dirs = sorted(d for d in vol_dir.glob("Opt-*") if d.is_dir())
    for d in reversed(opt_dirs):
        energy = vp.read_outcar_energy(d / "OUTCAR")
        if energy is not None:
            return energy
    return None


def phonopy_qha_setup(
    opt_folder_path,
    strains,
    relax,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
):
    """QHA stage 1: create volume-scaled cells and submit their energy calcs.

    Each strain (percent volume change about the optimised cell) gets a vol_NN
    folder. With relax=True a fixed-volume ISIF=4 relaxation is submitted (ions +
    cell shape relax, volume held) - appropriate for low-symmetry/molecular
    systems; with relax=False a static single point is submitted - fine for
    high-symmetry metals/ionic solids. The optimised POSCAR/POTCAR/KPOINTS and
    converged ENCUT are reused.
    """
    try:
        from ase.io import read as ase_read, write as ase_write
    except ImportError:
        print("ERROR: ASE is required for QHA volume scaling but is not installed.")
        return

    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    parent = Path(opt_folder_path).parent
    qha_folder = _qha_folder(opt_folder_path)
    os.makedirs(qha_folder, exist_ok=True)

    # source optimised structure + inputs
    src_poscar = Path(opt_folder_path / "POSCAR.Opt")
    if not src_poscar.exists():
        src_poscar = Path(parent / PHON_DIR_NAME / "POSCAR")
    src_potcar = Path(opt_folder_path / "POTCAR")
    src_kpoints = Path(opt_folder_path / "KPOINTS")
    if not src_poscar.exists() or not src_potcar.exists():
        print(
            "ERROR: need an optimised POSCAR (POSCAR.Opt) and POTCAR in "
            f"{opt_folder_path}. Run the optimisation first."
        )
        return

    # converged plane-wave cutoff (fall back to the POTCAR recommendation)
    encut = vp.parse_incar(opt_folder_path / "INCAR").get("ENCUT")
    if encut is None:
        _, encut = vp.get_default_cutoffs_from_potcar(src_potcar)

    base_atoms = ase_read(str(src_poscar), format="vasp")
    driver = "run_opt.py" if relax else "run_single.py"

    for i, strain in enumerate(strains):
        vol_dir = Path(qha_folder / f"vol_{i:02d}_{strain:+.2f}")
        os.makedirs(vol_dir, exist_ok=True)

        # isotropic scaling to the target volume strain. A strain at or below
        # -100% would collapse the cell to zero volume, which ASE rejects with a
        # bare RuntimeError - catch it rather than let it end the session.
        if strain <= -100:
            print(
                f"WARNING: skipping {vol_dir.name}: a {strain}% volume strain "
                "leaves no cell to calculate."
            )
            continue
        f_lin = (1.0 + strain / 100.0) ** (1.0 / 3.0)
        atoms = base_atoms.copy()
        atoms.set_cell(base_atoms.cell * f_lin, scale_atoms=True)
        try:
            ase_write(
                str(vol_dir / "POSCAR"), atoms, format="vasp", direct=True, sort=False
            )
        except (RuntimeError, ValueError) as exc:
            print(f"WARNING: skipping {vol_dir.name}: could not scale cell ({exc}).")
            continue

        shutil.copy(src_potcar, vol_dir / "POTCAR")
        if src_kpoints.exists():
            shutil.copy(src_kpoints, vol_dir / "KPOINTS")

        # INCAR: fixed-volume relaxation or static single point
        incar_path = Path(vol_dir / "INCAR")
        if relax:
            vp.write_incar(incar_path, encut, "INCAR", "opt")
            # ISIF=4 relaxes ions and cell shape at fixed volume
            vp.incar_change(incar_path, ["ISIF", "IBRION", "NSW"], [4, 2, 60])
        else:
            vp.write_incar(incar_path, encut, "INCAR", "phon")

        res = hpc.resolve_resources_for_poscar(resources, vol_dir / "POSCAR")
        vp.incar_change(
            incar_path,
            ["NCORE", "NPAR"],
            [hpc.compute_ncore(res.cores, res.nodes), None],
        )

        shutil.copy(python_template_dir / driver, vol_dir)
        sub_job_path = Path(vol_dir / "qha_vol_VASP.sub")
        script_contents = hpc.write_job_script(
            driver, f"QHA_vol_{i:02d}", res.cores, res.time, res.nodes
        )
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        _submit_or_dry(sub_job_path, dry_run)

    verb = "Prepared" if dry_run else "Submitted"
    mode_str = "fixed-volume relaxation" if relax else "static single point"
    n_done = len(_qha_vol_dirs(qha_folder))
    print(
        f"{verb} {n_done} QHA volume calculation(s) ({mode_str}) in "
        f"{qha_folder}."
    )


def phonopy_qha_phonons(
    opt_folder_path,
    disp_values,
    resources=hpc.JobResources(12, "1-0", 1),
    dry_run=False,
):
    """QHA stage 2: build displacements per volume and submit the force calcs.

    Uses the relaxed cell (POSCAR.Opt) if a relaxation produced one, else the
    scaled POSCAR. Displacements are built in a vol_NN/phonon subfolder with
    --pa=auto and a static phonon INCAR, and the force single points are
    submitted (one job per volume).
    """
    qha_folder = _qha_folder(opt_folder_path)
    if not qha_folder.is_dir():
        print(f"ERROR: {qha_folder} not found. Run QHA stage 1 first.")
        return
    vol_dirs = _qha_vol_dirs(qha_folder)
    if not vol_dirs:
        print(f"ERROR: no vol_NN folders in {qha_folder}. Run QHA stage 1 first.")
        return
    if not _valid_disp_values(disp_values):
        return

    python_template_dir = files("gogophono") / "templates" / "python_jobs"
    dim_str = f"{disp_values[0]} {disp_values[1]} {disp_values[2]}"

    submitted = 0
    for vol_dir in vol_dirs:
        # prefer the relaxed structure; fall back to the scaled cell
        source_poscar = Path(vol_dir / "POSCAR.Opt")
        if not source_poscar.exists():
            source_poscar = Path(vol_dir / "POSCAR")
        if not source_poscar.exists():
            print(f"WARNING: no POSCAR in {vol_dir.name}, skipping.")
            continue

        phon_dir = Path(vol_dir / "phonon")
        os.makedirs(phon_dir, exist_ok=True)
        shutil.copy(source_poscar, phon_dir / "POSCAR")
        shutil.copy(vol_dir / "POTCAR", phon_dir / "POTCAR")
        # supercell KPOINTS: divide the unit-cell mesh by the supercell size
        if (vol_dir / "KPOINTS").exists():
            unit_kpoints = vp.parse_k_points(vol_dir / "KPOINTS")
            phon_kpoints = []
            for j in range(3):
                k_val = int(unit_kpoints[j] / disp_values[j])
                phon_kpoints.append(max(1, k_val))
            vp.write_k_points(Path(phon_dir / "KPOINTS"), phon_kpoints, "KPOINTS")

        # static phonon INCAR at the same ENCUT
        encut = vp.parse_incar(vol_dir / "INCAR").get("ENCUT")
        if encut is None:
            _, encut = vp.get_default_cutoffs_from_potcar(phon_dir / "POTCAR")
        phon_incar_path = Path(phon_dir / "INCAR")
        vp.write_incar(phon_incar_path, encut, "INCAR", "phon")

        # create displacements
        if _run_displacements(phon_dir, dim_str) is None:
            print(f"Skipping {vol_dir.name}: displacement creation failed.")
            continue

        disp_files = sorted(
            p for p in phon_dir.glob("POSCAR-*") if p.name.split("-")[-1].isdigit()
        )
        if not disp_files:
            print(f"ERROR: no displacements produced in {vol_dir.name}, skipping.")
            continue

        # re-seed MAGMOM for the supercell (the INCAR was written against the
        # unit cell, so its MAGMOM count would not match the supercell NIONS).
        # Rewrite unconditionally when present - the count must match regardless
        # of whether check_magnetic re-flags the system as magnetic.
        if "MAGMOM" in vp.parse_incar(phon_incar_path):
            magmom = vp.supercell_magmom(phon_dir / "POSCAR", disp_files[0])
            vp.incar_change(
                phon_incar_path, ["MAGMOM"], [vp.format_magmom(magmom)]
            )

        res = hpc.resolve_resources_for_poscar(resources, disp_files[0])
        vp.incar_change(
            phon_incar_path,
            ["NCORE", "NPAR"],
            [hpc.compute_ncore(res.cores, res.nodes), None],
        )

        shutil.copy(python_template_dir / "run_phon_sp.py", phon_dir)
        sub_job_path = Path(phon_dir / "qha_forces_VASP.sub")
        script_contents = hpc.write_job_script(
            "run_phon_sp.py", f"QHA_ph_{vol_dir.name}", res.cores, res.time, res.nodes
        )
        with open(sub_job_path, "w") as jobscript:
            jobscript.write(script_contents)
        print(f"{vol_dir.name}: {len(disp_files)} displacement(s).")
        _submit_or_dry(sub_job_path, dry_run)
        submitted += 1

    verb = "Prepared" if dry_run else "Submitted"
    print(f"{verb} phonon force jobs for {submitted} volume(s).")


def phonopy_qha_process(opt_folder_path, mesh=(20, 20, 20)):
    """QHA stage 3: collect per-volume thermal properties and run phonopy-qha.

    For each volume: collects the displacement forces into FORCE_SETS, computes
    thermal_properties.yaml on the given mesh, and records the cell volume and
    static/relaxed energy. Then assembles e-v.dat and runs phonopy-qha, which
    fits the equation of state and writes thermal expansion, bulk modulus, Gibbs
    free energy and Cp vs temperature (with plots). Returns the QHA folder.
    """
    try:
        from ase.io import read as ase_read
    except ImportError:
        print("ERROR: ASE is required for QHA but is not installed.")
        return None

    qha_folder = _qha_folder(opt_folder_path)
    vol_dirs = _qha_vol_dirs(qha_folder)
    if not vol_dirs:
        print(f"ERROR: no vol_NN folders in {qha_folder}. Run QHA stages 1-2 first.")
        return None

    ev_rows = []  # (volume, energy) in volume-folder order
    thermal_files = []  # thermal_properties.yaml paths, same order as ev_rows

    for vol_dir in vol_dirs:
        phon_dir = Path(vol_dir / "phonon")
        if not (phon_dir / "phonopy_disp.yaml").exists():
            print(f"WARNING: {vol_dir.name} has no phonon displacements; skipping.")
            continue

        # 1) FORCE_SETS from the displacement runs
        disp_dirs = sorted(
            d
            for d in phon_dir.glob("disp-*")
            if d.is_dir() and d.name.split("-")[-1].isdigit()
        )
        # absolute paths - phonopy runs with cwd=phon_dir, so a relative path
        # containing the folder prefix would be resolved inside it again (see
        # phonopy_force_sets).
        vaspruns = [
            str((d / "vasprun.xml").resolve())
            for d in disp_dirs
            if (d / "vasprun.xml").exists()
        ]
        if not vaspruns:
            print(f"WARNING: {vol_dir.name} has no completed force runs; skipping.")
            continue
        # '-f' (FORCE_SETS) is a phonopy-init operation in v4 - use the
        # v3/v4-aware helper; skip this volume if collection fails.
        if (
            _run_phonopy_setup(
                phon_dir, ["-f", *vaspruns], f"create FORCE_SETS for {vol_dir.name}"
            )
            is None
        ):
            continue

        # 2) thermal properties on the mesh
        if (
            _run_phonopy_load(
                phon_dir,
                [*_mesh_args(mesh), "-t"],
                f"compute thermal properties for {vol_dir.name}",
            )
            is None
        ):
            continue
        thermal_yaml = Path(phon_dir / "thermal_properties.yaml")
        if not thermal_yaml.exists():
            print(f"WARNING: no thermal_properties.yaml for {vol_dir.name}; skipping.")
            continue

        # 3) E-V point: the phonon cell's volume + its completed energy
        energy = _qha_volume_energy(vol_dir)
        if energy is None:
            print(
                f"WARNING: no completed energy for {vol_dir.name} "
                "(volume calc unfinished?); skipping."
            )
            continue
        volume = ase_read(str(phon_dir / "POSCAR"), format="vasp").get_volume()

        ev_rows.append((volume, energy))
        thermal_files.append(str(thermal_yaml))

    if len(ev_rows) < 5:
        print(
            f"ERROR: only {len(ev_rows)} usable volume(s); phonopy-qha needs at "
            "least ~5 for a stable equation-of-state fit. Check the volume and "
            "force calculations completed."
        )
        return None

    # e-v.dat: one 'volume energy' row per volume, in the same order as the
    # thermal_properties.yaml arguments below
    ev_path = Path(qha_folder / "e-v.dat")
    with open(ev_path, "w") as ev_file:
        for volume, energy in ev_rows:
            ev_file.write(f"{volume:.8f} {energy:.8f}\n")
    # also as CSV for downstream analysis. The .dat stays in the QHA folder
    # because phonopy-qha reads it as an input; only the CSV export is an
    # analysis product, so that is what goes to analysis/.
    analysis_dir = _analysis_folder(opt_folder_path, "qha")
    analysis_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ev_rows, columns=["volume_Ang3", "energy_eV"]).to_csv(
        analysis_dir / "e-v.csv", index=False
    )

    cmd = [
        "phonopy-qha",
        "-p",
        "-s",
        "e-v.dat",
        *[os.path.relpath(t, qha_folder) for t in thermal_files],
    ]
    env = dict(os.environ, MPLBACKEND="Agg")
    try:
        result = sp.run(
            cmd, cwd=qha_folder, check=True, capture_output=True, text=True, env=env
        )
    except FileNotFoundError:
        print(
            "ERROR: 'phonopy-qha' command not found. "
            "Is phonopy installed / the anaconda module loaded?"
        )
        return None
    except sp.CalledProcessError as e:
        # phonopy-qha writes its diagnostics to stdout as well as stderr, so
        # combine both - otherwise the real reason for the failure is hidden.
        print("ERROR: phonopy-qha failed.")
        print((e.stdout or "") + (e.stderr or ""))
        return None

    print(result.stdout)

    # phonopy-qha drops its property tables and plots into the folder it ran in;
    # collect them into analysis/ with everything else. e-v.dat is deliberately
    # left behind - it is this command's input, not one of its results.
    produced = sorted(
        f.name
        for f in qha_folder.iterdir()
        if f.is_file() and f.suffix in (".dat", ".pdf") and f.name != "e-v.dat"
    )
    analysis_dir = _relocate_to_analysis(qha_folder, produced)
    print(
        f"QHA complete from {len(ev_rows)} volume(s): thermal expansion, bulk "
        "modulus, Gibbs energy and Cp vs temperature written (with plots) to "
        f"{analysis_dir}."
    )
    return qha_folder


def report_qha_results(opt_folder_path):
    """Collate the temperature-dependent QHA outputs into a single CSV.

    ``phonopy-qha`` (QHA stage 3) writes one file per property
    (``*-temperature.dat`` etc.) in the QHA folder. This merges every
    temperature-indexed file on the shared temperature axis and writes
    ``qha_summary.csv``, so the thermal expansion, bulk modulus, Gibbs energy and
    heat capacity can be read together for downstream analysis. It reads existing
    output only - run QHA stage 3 first. Returns the csv path, or None.
    """
    qha_folder = _qha_folder(opt_folder_path)
    analysis_dir = _analysis_folder(opt_folder_path, "qha")
    if not qha_folder.is_dir() and not analysis_dir.is_dir():
        print(
            f"No QHA folder ({qha_folder}). Run the quasi-harmonic approximation "
            "(phonopy menu) first."
        )
        return None

    # phonopy-qha's temperature-indexed outputs: 2-column 'temperature value'.
    # They live in analysis/ now; a run processed before the move left them in
    # the QHA folder, so fall back to that.
    dat_files = sorted(analysis_dir.glob("*-temperature.dat"))
    if not dat_files:
        # a flat analysis folder, then the QHA folder itself (pre-move runs)
        dat_files = sorted(
            _analysis_folder(opt_folder_path).glob("*-temperature.dat")
        ) or sorted(qha_folder.glob("*-temperature.dat"))
    if not dat_files:
        print(
            f"No QHA temperature outputs (*-temperature.dat) in {analysis_dir}. "
            "Run 'Process results & run QHA analysis' (QHA stage 3) first."
        )
        return None

    merged = None
    for dat in dat_files:
        # column name from the file stem, e.g. 'thermal_expansion-temperature'
        prop = dat.stem.replace("-temperature", "")
        try:
            frame = pd.read_csv(
                dat,
                sep=r"\s+",
                comment="#",
                header=None,
                names=["temperature_K", prop],
            )
        except Exception as exc:
            print(f"(skipping {dat.name}: {exc})")
            continue
        merged = frame if merged is None else merged.merge(
            frame, on="temperature_K", how="outer"
        )

    if merged is None or merged.empty:
        print("No readable QHA temperature data found.")
        return None

    merged = merged.sort_values("temperature_K")
    analysis_dir.mkdir(parents=True, exist_ok=True)
    csv_path = analysis_dir / "qha_summary.csv"
    merged.to_csv(csv_path, index=False)
    print(f"QHA properties collated to {csv_path}:")
    print("  columns: " + ", ".join(merged.columns))
    print(f"  plots (PDF) are in {analysis_dir}.")
    return csv_path


def phonopy_gruneisen(opt_folder_path, mesh=(20, 20, 20)):
    """Compute mode Grueneisen parameters from the QHA volume phonons.

    The mode Grueneisen parameters measure how each phonon frequency shifts with
    volume, so they need phonons at three volumes: the equilibrium cell and a
    smaller and larger one. This reuses the QHA phonon calculations (stage 2),
    picking the central volume and its two neighbours, and runs
    ``phonopy-gruneisen`` over them to write ``gruneisen.yaml`` and a plot.
    Run the QHA stages first. Returns the QHA folder, or None on failure.
    """
    try:
        from ase.io import read as ase_read
    except ImportError:
        print("ERROR: ASE is required to order the QHA volumes but is not installed.")
        return None

    qha_folder = _qha_folder(opt_folder_path)
    vol_dirs = _qha_vol_dirs(qha_folder)
    if len(vol_dirs) < 3:
        print(
            f"Need at least 3 QHA volumes with phonons in {qha_folder}; found "
            f"{len(vol_dirs)}. Run the QHA stages (phonopy menu) first."
        )
        return None

    # keep only volumes whose phonon calc has FORCE_SETS, ordered by cell volume
    usable = []
    for vol_dir in vol_dirs:
        phon_dir = vol_dir / "phonon"
        if (phon_dir / "FORCE_SETS").is_file() and (phon_dir / "POSCAR").is_file():
            try:
                volume = ase_read(str(phon_dir / "POSCAR"), format="vasp").get_volume()
            except Exception:
                continue
            usable.append((volume, phon_dir))
    if len(usable) < 3:
        print(
            f"Only {len(usable)} QHA volume(s) have FORCE_SETS. Run QHA stage 3 "
            "(which builds the per-volume FORCE_SETS) first."
        )
        return None

    usable.sort(key=lambda item: item[0])
    # equilibrium = central volume, with its smaller/larger neighbours
    mid = len(usable) // 2
    eq_dir = usable[mid][1]
    minus_dir = usable[mid - 1][1]
    plus_dir = usable[mid + 1][1] if mid + 1 < len(usable) else usable[-1][1]

    # phonopy-gruneisen takes the three phonon directories (equilibrium, minus,
    # plus) and reads each one's phonopy_disp.yaml + FORCE_SETS
    cmd = [
        "phonopy-gruneisen",
        os.path.relpath(eq_dir, qha_folder),
        os.path.relpath(minus_dir, qha_folder),
        os.path.relpath(plus_dir, qha_folder),
        *_mesh_args(mesh),
        "-p",
        "-s",
        "-c",
        str(eq_dir / "POSCAR"),
    ]
    env = dict(os.environ, MPLBACKEND="Agg")
    try:
        result = sp.run(
            cmd, cwd=qha_folder, check=True, capture_output=True, text=True, env=env
        )
    except FileNotFoundError:
        print(
            "ERROR: 'phonopy-gruneisen' command not found. "
            "Is phonopy installed / the anaconda module loaded?"
        )
        return None
    except sp.CalledProcessError as e:
        print("ERROR: phonopy-gruneisen failed.")
        print((e.stdout or "") + (e.stderr or ""))
        return None

    print(result.stdout)

    # phonopy-gruneisen writes gruneisen.yaml and its plot into the folder it ran
    # in; collect them into analysis/ alongside the other results
    analysis_dir = _relocate_to_analysis(
        qha_folder, ["gruneisen.yaml", "gruneisen.pdf", "gruneisen_band.pdf"]
    )
    print(
        f"Mode Grueneisen parameters written to {analysis_dir} "
        "(gruneisen.yaml + plot), using volumes "
        f"{usable[mid - 1][0]:.1f}/{usable[mid][0]:.1f}/{usable[mid + 1][0]:.1f} "
        "Ang^3."
    )
    return analysis_dir
