from pathlib import Path
from gogophono.tools import common_file_conversion
from gogophono.tools.file_search import find_files
from gogophono.convergence import conv_process
from gogophono.optimisation import opt_process
from gogophono.phonopy_calcs import phonopy_process
from gogophono.io_menu.file_validation import (
    validate_conv_dir,
    validate_opt_dir,
    find_opt_final,
)
from gogophono.io_menu.output import say, progress
from gogophono.tools import housekeeping
import gogophono.tools.vasp_parse as vp
import csv
import os
import shutil

# structure folders produced for gas-phase reference molecules; these only ever
# run an optimisation to provide a baseline energy, so the phonon batch skips
# them (they carry a POSCAR.Opt but phonons of an isolated molecule are not the
# high-throughput target).
GAS_DIR_NAME = "Gas_mols"

# the phonopy calculation folder that sits alongside each optimisation folder
PHON_DIR_NAME = "2_phonopy_calcs"

# find_files is re-exported here so existing ``workflow.find_files`` references
# keep working; it lives in tools.file_search to avoid a circular import with
# common_file_conversion.
__all__ = ["find_files"]


def cif_convert_batch(CIF_dir):
    # search for cifs
    say("scanning all CIFs")
    file_list = find_files(CIF_dir, "cif")
    if not file_list:
        return

    success, failed = 0, 0
    for src in progress(file_list):
        # skip copies made on a previous run: those already live inside a
        # folder named after the cif, so re-scanning would nest them further
        if src.parent.name == src.stem:
            continue
        say(f"Running path {src}")
        try:
            # structure folder sits next to the source cif so cifs with the
            # same name in different subfolders don't collide
            dir_path = src.parent / src.stem
            # path to copy cif into its own folder
            dest_name = dir_path / src.name
            # make folder
            os.makedirs(dir_path, exist_ok=True)
            # copy the cif that was actually found (not a reconstructed path)
            shutil.copy(src, dest_name)
            common_file_conversion.conversion(
                batch=True, file_path=dest_name, fmt_in="cif", fmt_out="vasp"
            )
            # remove the copied cif now the POSCAR has been generated, so a
            # rerun doesn't find a stray cif in the subfolder and process it a
            # second time (the original in the parent directory is untouched).
            # If the conversion above raised, this is skipped and the copy is
            # left for the rerun guard to skip instead.
            dest_name.unlink(missing_ok=True)
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {src}: {exc}")
    say(f"CIF conversion complete: {success} succeeded, {failed} failed.")


def POSCAR_convert_batch(POSCAR_dir, resources):
    # search for POSCARS
    say("Scanning for POSCARs")
    file_list = find_files(POSCAR_dir, "poscar")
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
            print(f"ERROR processing {poscar_path}: {exc}")
    print(f"Convergence setup complete: {success} succeeded, {failed} failed.")


def batch_convergence_param_calc(parent_dir, safe_mode, threshold_cut, threshold_k):
    say("Convergence calculation batch")
    conv_file_list = find_files(parent_dir, "converge")
    if not conv_file_list:
        return
    say("Processing converged simulations")
    success, failed = 0, 0
    for conv_file_path in progress(conv_file_list):
        say(f"Running path {conv_file_path}")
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
            print(f"ERROR processing {conv_file_path}: {exc}")
    print(f"Convergence processing complete: {success} succeeded, {failed} failed.")


def batch_optimise_calc(parent_dir, override, conv_values, resources):
    say("Running batch optimisation calculation")
    conv_file_list = find_files(parent_dir, "converge_full")
    if not conv_file_list:
        return
    say("Setting up optimisation simulations")
    success, failed, skipped = 0, 0, 0
    for conv_file_path in progress(conv_file_list):
        conv_file_path = Path(conv_file_path)
        say(f"Running path {conv_file_path}")
        # parent folder
        conv_parent = conv_file_path.parent

        if not validate_conv_dir(conv_parent):
            skipped += 1
            print(f"NO CONVERGENCE DATA FOR {conv_file_path}! SKIPPING FILE")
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
            print(f"ERROR processing {conv_file_path}: {exc}")
    print(
        f"Optimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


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
            opt_process.reopt_setup(
                opt_path,
                incar_tag_change,
                incar_value_change,
                resources,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {opt_path}: {exc}")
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
            opt_process.reopt_setup(
                opt_path,
                incar_tag_change,
                incar_value_change,
                resources,
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {opt_path}: {exc}")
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
            print(f"ERROR processing {gas_file_path}: {exc}")
    print(
        f"Gas optimisation setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


def _optimised_structure_dirs(parent_dir):
    """Structure folders under ``parent_dir`` that hold a completed optimisation.

    ``POSCAR.Opt`` lives at ``<struct>/<label>_structure_optimisation/POSCAR.Opt``,
    so its grandparent is the structure folder. Deduplicated (a structure may
    carry reoptimisation folders 1A, 1B, ... all pointing at the same structure)
    and sorted for a stable batch order. Gas-phase reference molecules
    (``Gas_mols``) are excluded - phonons of an isolated molecule are not the
    high-throughput target and they are reported separately elsewhere.
    """
    opt_file_list = find_files(parent_dir, "opt")
    struct_dirs = {Path(f).parent.parent for f in opt_file_list}
    return sorted(d for d in struct_dirs if d.name != GAS_DIR_NAME)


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
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        # pick the latest optimisation folder exactly as the phonopy menu does,
        # so reoptimisations (1A, 1B, ...) are carried forward correctly
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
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
            print(f"ERROR processing {struct_dir}: {exc}")
    print(
        f"Phonopy setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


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
            print(f"ERROR processing {struct_dir}: {exc}")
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
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        if not (struct_dir / PHON_DIR_NAME).is_dir():
            skipped += 1
            print(
                f"NO PHONOPY FOLDER FOR {struct_dir}! Run 'Batch phonopy setup "
                "+ force calcs' first. SKIPPING"
            )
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
            print(f"ERROR processing {struct_dir}: {exc}")
    print(
        f"Force constants complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


def batch_born_submit(parent_dir, resources, dry_run=False, method="lepsilon"):
    """Batch BORN/dielectric submission for every optimised structure.

    Submits the static dielectric/Born-effective-charge calculation (the input
    the BORN file and POP frequency are built from) for each optimised structure
    under ``parent_dir`` that has a phonopy folder. Only meaningful for
    polar/insulating systems; a structure's band gap is reported first so metals
    are easy to spot and skip afterwards. The BORN file itself is generated, and
    POP frequencies computed, by the batch analysis stage once these jobs finish.
    In dry-run mode the inputs are prepared but nothing is submitted.
    """
    say("Running batch BORN/dielectric submission")
    struct_dirs = _optimised_structure_dirs(parent_dir)
    if not struct_dirs:
        return

    success, failed, skipped = 0, 0, 0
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
        try:
            # report the gap so metals (no Born charges) are visible in the log
            phonopy_process.report_band_gap(opt_path)
            phonopy_process.phonopy_born_submit(opt_path, resources, dry_run, method)
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {exc}")
    print(
        f"Batch BORN submission complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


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
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
            continue
        try:
            phonopy_process.phonopy_qha_setup(
                opt_path, strains, relax, resources, dry_run
            )
            success += 1
        except Exception as exc:
            failed += 1
            print(f"ERROR processing {struct_dir}: {exc}")
    print(
        f"Batch QHA setup complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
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
    for struct_dir in progress(struct_dirs):
        say(f"Running path {struct_dir}")
        opt_path = find_opt_final(struct_dir)
        if not validate_opt_dir(opt_path):
            skipped += 1
            print(f"NO OPTIMISATION DATA FOR {struct_dir}! SKIPPING")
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
            print(f"ERROR processing {struct_dir}: {exc}")
    print(
        f"Batch QHA phonons complete: {success} succeeded, "
        f"{skipped} skipped, {failed} failed."
    )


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
            print(f"ERROR processing {struct_dir}: {exc}")
    print(f"Batch QHA processing complete: {success} succeeded, {failed} failed.")


def batch_results_summary(parent_dir, check_stability=False):
    """Collate a one-row-per-structure results CSV across a whole batch.

    Walks every crystal structure under ``parent_dir`` and records, where
    available: the chosen convergence parameters (k-mesh, ENCUT), the relaxed
    cell volume and final energy, whether phonons are ready (FORCE_SETS) and -
    optionally - the minimum phonon frequency (a dynamic-stability flag), and the
    molecular-crystal lattice energy. Writes ``batch_results_summary.csv`` in
    ``parent_dir``. The stability check recomputes a phonon mesh per structure, so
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
