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


def load_supercell_overrides(csv_path):
    """Load per-structure supercell overrides from a CSV.

    The file maps a structure folder name to an explicit supercell, one row per
    structure, with an optional header::

        structure,na,nb,nc
        MOF-5,1,1,1
        quartz,3,3,2

    Returns ``{name: [na, nb, nc]}``. Blank lines, a ``structure``/``name``
    header row and any row without three integer multipliers are skipped so a
    hand-written file with a stray line still loads. The name is matched against
    each structure folder's name in :func:`batch_phonopy_setup`.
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
                na, nb, nc = int(row[1]), int(row[2]), int(row[3])
            except ValueError:
                continue
            overrides[name] = [na, nb, nc]
    return overrides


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
