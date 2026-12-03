# gogophono

An interactive command-line tool for setting up, submitting and analysing VASP
phonon calculations on HPC clusters. It covers k-point/ENCUT convergence,
structure optimisation, harmonic phonons (phonopy), lattice thermal conductivity
(phono3py), and the Born-charge/dielectric run that both need for polar
materials. Every stage runs as a batch from the Workflow menu, over one
structure or a folder of many; per-structure menus cover inspection and fixes.

The end goal is the thermoelectric figure of merit, zT: lattice thermal
conductivity from phono3py, combined with electronic transport from AMSET. The
AMSET and tensor stages are still being built (see [Status](#status)).

## Installation

```bash
pip install -e .
```

This installs two commands:

| Command         | What it does                                          |
| --------------- | ----------------------------------------------------- |
| `gogophono`     | the interactive menu                                  |
| `gogophono-cif` | stand-alone CIF tidying/conversion from the shell     |

Python 3.10 or newer is required. phonopy and phono3py are installed as
dependencies, but on a cluster the job scripts use whichever versions the
configured anaconda module provides (see [phonopy / phono3py versions](#phonopy--phono3py-versions)).

## Configuring your cluster

The first run copies the packaged `workflow_config.yaml` to
`~/.config/gogophono/workflow_config.yaml`. Edit that copy, not the one in the
package. Any key you leave out falls back to the packaged default, so newly
added settings reach existing installs.

Each top-level entry describes one system: scheduler type, account, partition,
modules, executables, POTCAR directory and (optionally) a `resources:` block
for auto-sizing jobs. The system is chosen from the **hostname**: an entry is
used when its name matches a dot-separated part of the hostname (for example
`csf3` in `login1.csf3.example.ac.uk`). ARCHER2's login and compute nodes are
recognised as well.

`csf3`, `csf4` and `ARCHER` are ready to use. `GENERIC_SLURM` and
`GENERIC_SGE` are templates for a new system:

1. Copy one of them in your config file.
2. Rename the copy to a part of your cluster's hostname.
3. Fill in the account, partition, modules, executables and `pot_dir`.
   Each element gets VASP's recommended potential for the set in `pot_dir`
   (potpaw.54 or .64, PBE or LDA, read from the folder name - or set
   `pot_set` / `pot_functional` if the name does not say). The main menu's
   **Potentials** option switches between VASP's tables
   (<https://vasp.at/wiki/Recommended_pseudopotentials>): for potpaw.64,
   standard, unoccupied states (GW table) and high accuracy (reference table);
   for potpaw.54, standard and high accuracy (GW table). It can also
   hand-pick any element's potential from those in `pot_dir` for the session;
   to keep a choice, add it under `pot_overrides` (e.g. `Sn: Sn_d_GW`).
4. Optionally, add a `resources:` block with your node specifications (see the
   `csf4` entry for the fields).

If no entry matches the hostname, gogophono stops with an error that lists the
available systems when it first writes a job script.

### Module or locally built VASP

Job scripts load every module listed under `software` (`"PATH"` means already
on PATH: nothing to load), and `executable_name` may be a full path to a VASP
binary. A build of your own usually needs a little more, set per system:

```yaml
  environment:
    module_purge: true        # start each job with 'module purge'
    exports:                  # written verbatim after the modules load
      LD_LIBRARY_PATH: "${LD_LIBRARY_PATH}:/path/to/vasp/libs"
  hpc:
    extra_directives: ["--distribution=block:block"]   # extra #SBATCH lines
```

`exports` also replace the default `OMP_NUM_THREADS` / `MKL_NUM_THREADS` /
`OPENBLAS_NUM_THREADS=1` of the same name.

A system can keep both setups side by side as named **profiles** and pick one
with `profile:`. A profile is laid over the system's settings, so it lists only
what it changes. `csf3` ships a `vasp661` profile for the group's shared
VASP 6.6.1 build (modules, libraries and binaries as in
`examples/job_scripts_custom_VASP/`); to use it, set this in your config:

```yaml
csf3:
  profile: "vasp661"
```

Leave `profile` empty for the cluster's VASP module. A profile name that is not
defined is an error, so a typo never quietly runs a different VASP.

### Quick start on CSF3 (shared VASP 6.6.1)

For members of the Skelton group, using the group's shared VASP build and
potpaw_PBE.64 potentials.

1. Log in and load Python (3.10 or newer is needed; this module provides it):

   ```bash
   ssh <username>@csf3.itservices.manchester.ac.uk
   module load apps/binapps/anaconda3/2023.03
   ```

2. Create an environment and install gogophono:

   ```bash
   conda create -n gogophono python=3.10 -y
   source activate gogophono
   git clone https://github.com/adamrhyshill/gogophono.git
   cd gogophono
   pip install -e .
   ```

   If pip cannot build phonopy or phono3py, run
   `conda install -c conda-forge phonopy phono3py` and repeat `pip install -e .`.

3. Run `gogophono` once and quit. This creates
   `~/.config/gogophono/workflow_config.yaml`; the `csf3` entry is picked from
   the login node's hostname.

4. In that file, under `csf3:`, set the profile:

   ```yaml
     profile: "vasp661"
   ```

   This switches the VASP binaries, modules, libraries and potentials together.
   Also check `account:` under `job:` and change it if your Slurm account
   differs.

5. Check you can reach the shared files (needs skelton-group membership):

   ```bash
   ls /mnt/chem01-rds/skelton-group/shared/vasp/vasp.6.6.1/csf3_bin/
   ls /mnt/chem01-rds/skelton-group/shared/vasp/potpaw_PBE.64 | head
   ```

6. Always start gogophono from inside the environment. Job scripts activate
   whichever environment was active when gogophono wrote them:

   ```bash
   module load apps/binapps/anaconda3/2023.03
   source activate gogophono
   gogophono
   ```

7. Check your first job. Submit something small (e.g. a convergence test). The
   generated `.sub` file should start with `module purge`, load the gcc,
   openmpi and hdf5 modules and export `LD_LIBRARY_PATH`, and the job output
   should show VASP 6.6.1 starting. Adding `which mpirun` to that first script
   confirms the openmpi 5.0.7 module's `mpirun` is used, not one from the
   conda environment.

If you installed gogophono before profiles existed, your config file has no
`profile` line: add it under `csf3:` by hand, or use **Tools → Add new options
to my config** first and then set it.

Your config is never rewritten automatically; new settings work anyway, because
the packaged defaults fill in whatever your file leaves out. To see them in the
file, use **Tools → Add new options to my config**. It rebuilds the file with
every current option and its comments, keeps all your values and systems, and
checks the result before writing. **Tools → Restore my config to the
defaults** resets the file; you have to type `yes` to confirm. Both save a
timestamped backup next to the file first.

To check what gogophono will actually use, **Tools → Show my current settings**
prints the detected system and profile, the account and partition, each VASP
and Python executable with its modules and launch command, the job environment,
`pot_dir` with the detected potential set, and the job-sizing limits. Full paths
to executables and `pot_dir` are marked `[found]` or `[NOT FOUND on this
machine]`. It only reads the file and never changes it.

The VASP input templates (`~/.config/gogophono/templates/vasp_inputs/INCAR_*`)
work the same way: any template you are missing is copied in at startup, but
your existing copies are never overwritten. **Tools → Refresh my templates from
the packaged versions** lists the templates that differ from the packaged ones,
shows the differences, and replaces the ones you pick (by number, or `all`).
Your current copies are saved first under
`~/.config/gogophono/templates/backups/<date>-<time>/`. Templates of your own
that the package does not ship are left alone.

User-editable INCAR templates are copied to
`~/.config/gogophono/templates/vasp_inputs/` the same way. Edit them there.

## The pipeline

Each structure gets its own folder, and every stage creates its subfolder
inside it:

```
<structure>/
    0_convergence_test/          k-point and ENCUT convergence
    1_structure_optimisation/    relaxation (reoptimisations: 1A_, 1B_, ...)
    2_phonopy_calcs/             harmonic phonons: displacements, FORCE_SETS,
        born_calc/               force constants, BORN
    3_phono3py_calcs/            third-order force constants and kappa runs
    4_amset_calcs/               electronic transport (in progress)
    qha_calcs/                   optional quasi-harmonic volumes
    analysis/
        phonons/                 bands, DOS, thermal properties, POP frequency
        qha/                     E-V curve, QHA summary, Grueneisen
        lattice_thermal/         kappa convergence, kappa_lattice_vs_T*.csv
        transport/, zt/          (in progress)
```

### Input structures

Point **Workflow → Batch convergence → Set up & submit** at a folder and every
new structure under it (at any depth) is set up:

- **`POSCAR`**: a folder holding exactly one POSCAR is one structure. Two
  POSCARs in the same folder would share its stage folders, so both are skipped
  with a warning.
- **`<name>.cif`** and **`<name>.vasp`**: each file gets a folder named after
  it, with a POSCAR inside, beside the original (which is kept). This lets
  several phases sit in one compound folder:

  ```
  parent/
      SnSe/
          SnSe_pnma.vasp    ->  SnSe/SnSe_pnma/POSCAR
          SnSe_cmcm.vasp    ->  SnSe/SnSe_cmcm/POSCAR
      GeSe/
          GeSe_pnma.cif     ->  GeSe/GeSe_pnma/POSCAR
  ```

  A file already in a folder of the same name (`SnSe_pnma/SnSe_pnma.vasp`) is
  converted in place. `.vasp` files with `POSCAR` in their name are treated as
  POSCARs.

Two layouts are flagged with a `WARNING` when convergence is set up:

- **A stray POSCAR in a compound folder.** For example, `SnSe/POSCAR` beside
  `SnSe_pnma.vasp`. Setting it up would make `SnSe/` a structure with the
  phases nested inside it, so neither the POSCAR nor the files beside it are
  set up until you delete the POSCAR or move it into a folder of its own. The
  rest of the batch goes ahead.
- **Structures with the same name.** A structure's name is its folder name, so
  `SnSe/pnma` and `GeSe/pnma` are both `pnma`. They still run, but progress
  lines and status tables cannot tell them apart, and a supercell or mesh
  override CSV entry for `pnma` applies to both. Every later batch stage
  repeats this warning. Rename the folders (`SnSe_pnma`, `GeSe_pnma`),
  ideally before submitting anything.

When either problem is found, the setup offers to fix it before anything is
converted or submitted. For a stray POSCAR you can delete it, move it into a
folder of its own, or skip it. For clashing names it lists the renames that put
the parent folder's name in front (`SnSe/pnma.vasp` → `SnSe/SnSe_pnma.vasp`,
along with its folder if it has already been converted) and asks before making
them. Structures that are already set up are never renamed, because their jobs
use the old paths. A new name that would itself clash is left for you to choose.

The stages run in this order:

1. **Convergence**, then **optimisation**. In series: each waits for the
   previous stage's jobs to finish.
2. **Harmonic phonons**: displaced supercells, then force calculations, then
   `FORCE_SETS` and force constants.
3. **BORN / dielectric**. Needed for any gapped (polar) material, because NAC
   (the non-analytical correction behind LO-TO splitting) is built from it. It
   only needs the phonon folder from step 2's setup, so submit it alongside
   the force calculations.
4. Two branches, which can run in parallel:
   - **phono3py**: pair displacements, then force calculations, then `fc3.hdf5`
     (`fc2.hdf5` is taken from step 2, not recomputed). Then a q-point
     convergence sweep, mesh selection, and `kappa_lattice` against
     temperature.
   - **Tensors** (band gap, deformation potentials, elastic constants), for
     AMSET. In progress.
5. **AMSET and zT**, combining both branches. In progress.

Notes on the phono3py branch:

- **Unstable structures are stopped by default.** Structures with imaginary
  harmonic modes are refused before any pair displacements are made, because
  phono3py drops those modes from kappa. You can override this, for example
  for a high-symmetry phase you are studying on purpose.
- **NAC needs the BORN file.** Gapped materials need it before conductivity
  runs will start. Metals are exempt.
- **Choose the mesh with an RTA sweep.** The sweep keeps all meshes odd or all
  even, because the two sample the region around Gamma differently. A mesh is
  selected when it is within tolerance of every denser mesh, at every
  temperature you ask for.
- **Run LBTE and Wigner once, at the selected mesh.** Each method writes its
  own file:

  | Method | kappa vs T file                  |
  | ------ | -------------------------------- |
  | RTA    | `kappa_lattice_vs_T.csv`         |
  | LBTE   | `kappa_lattice_vs_T_lbte.csv`    |
  | Wigner | `kappa_lattice_vs_T_wigner.csv`  |

## Using the menus

**Start with the Workflow menu (`w`).** Every batch step searches the folder
it is given for structures that are ready for it, so the same step works on a
folder of many structures or on a single structure's own folder. Steps can be
re-run as jobs finish (see below). To find the structures that need attention,
use Batch phonons → *Batch stability check*: it lists the structures with
imaginary modes first, softest first, with the q-point of each one's softest
mode and an assessment of what it most likely means (numerical noise near
Gamma, a real zone-centre or zone-boundary soft mode, or an interpolation
artefact), and writes `batch_phonon_stability.csv`. It also says how widespread
the instability is: the most bands imaginary at any one q-point, and the share
of the Brillouin zone affected. A real soft mode at a q-point the supercell
computes exactly is reported, and followed, even when a deeper noise or
interpolated dip is the overall minimum. Leave the mesh prompt blank
and each structure gets its own Gamma-centred mesh, sized to its cell and a
multiple of its supercell, so every q-point the supercell computes exactly is
sampled. For structures with a real soft mode, Batch phonons → *Follow soft
modes* displaces each one along its softest mode (in the most symmetric
direction of a degenerate mode, in a cell matching its q-point) and writes the
result as a new structure folder beside it (`<name>_soft_<q>/POSCAR`, with
`soft_mode_origin.json`). By default the distortion inherits its original's
converged ENCUT and k-point *spacing* (a cell doubled along an axis gets half the
k-points along it) as a ready `0_convergence_test` with
`convergence_inherited.json`, so it skips the convergence test and goes straight
to batch optimisation → phonons, which take it to the lower-symmetry phase.
Answer no to that prompt (or delete the folder) to run a full convergence test,
for example when the distortion could open or close a gap or change the
magnetic order. Imaginary modes that look numerical are not followed; the step
says what to fix instead. You can choose to exclude each original in favour of
its distortion: a `SUPERSEDED.json` marker in its folder makes every batch stage
after optimisation skip it, while the progress report and results summary still
list it as superseded. Batch phonons → *Superseded structures* lists the chains
(`STO -> STO_soft_Gamma -> ...`), restores any of them (deleting the marker does
the same), and excludes again any included structure that has a distortion.

The numbered menus are the single-structure toolbox: for inspecting and
fixing one structure, and for options the batch steps do not offer, such as
optimisation diagnostics, k-point/cutoff overrides, restarting a stalled
optimisation, Grueneisen parameters and polymorph comparison.

For the single-structure menus, run `gogophono` from the structure's folder. The optimisation menu reads
`0_convergence_test` there. The phonopy, phono3py and analysis menus pick up
the latest completed optimisation by themselves; option 1 points any of them
somewhere else. With no optimisation (phonons straight from a POSCAR, with a
warning), the working folder is treated as the structure folder:
`2_phonopy_calcs/` and the later stage folders are created inside it.

| Menu         | Contents                                                              |
| ------------ | --------------------------------------------------------------------- |
| Workflow (`w`) | batch versions of every stage over one structure or a folder of many, plus stability check, progress, summary and cleanup |
| Convergence  | set up, check, plot, resume, export                                   |
| Optimisation | set up, check, reoptimise, restart, diagnostics                       |
| Phonopy      | symmetry, force generation, stability check, BORN/POP, QHA            |
| Phono3py     | inheritance status, fc3 force generation, BORN, thermal conductivity  |
| Analysis     | band/DOS plots, thermodynamics, irreps, Grueneisen, lattice energies, polymorph comparison |
| Tools (`t`)  | input-file checks, file conversion, CIF tidying, structure inspection, cleanup |

The main menu also sets three options that apply everywhere:

- **Operation mode**: `auto` / `mol` / `mat`. This chooses between
  molecular-crystal and extended-material INCAR defaults. `auto` detects it
  per structure.
- **Magnetism**: `auto` / `off` / `on`.
- **Output**: verbose or silent.

The phonopy, phono3py and batch menus have a **dry-run** option. It writes
every input and job script but submits nothing, so you can inspect a setup
before using HPC time.

**Job resources.** Every submission asks whether to auto-configure them.

| Job type                    | What auto-configure requests                              |
| --------------------------- | --------------------------------------------------------- |
| VASP jobs                   | cores and nodes sized from the atom count and the system's `resources:` block |
| phono3py conductivity runs  | one whole node, every core as an OpenMP thread (their memory depends on the q-mesh, not the atom count) |

**Batch steps can be re-run as jobs finish, or after adding structures.** Each
one picks up only the structures that are ready for it and still need it, so
adding a structure (a new POSCAR, or a soft-mode distortion) and re-running the
same batch steps on the whole folder runs just the new one. Structures that are
already done, or whose jobs have been queued, are skipped and listed at the end;
for kappa runs this is per mesh. Every submission leaves a `<script>.submitted`
record beside its job script, which is how a queued job with no output yet is
told apart from one that was only prepared: a dry run or a refused submission
is redone on the next pass. To redo a finished stage, move or delete its folder.
Reoptimisation is the exception, on purpose: each run makes a new stage (1A, 1B,
...) from the latest finished one. When a reoptimisation finishes after a
structure's phonons were computed, batch phonopy setup names it, so you can
remove its `2_phonopy_calcs` and redo them on the new geometry.

## phonopy / phono3py versions

Both v3-era and newer installs are supported. gogophono picks the right
commands at run time:

| Package  | Setup steps                                  | Post-processing |
| -------- | -------------------------------------------- | --------------- |
| phonopy  | `phonopy-init` where it exists, else `phonopy` | `phonopy-load`, with `--nac` added only where the version still takes it |
| phono3py | `phono3py-init` where it exists, else `phono3py` | see below      |

phono3py force constants and conductivity runs:

- **Default:** `phono3py-load`. It reads the inherited `fc2.hdf5`, `fc3.hdf5`
  and the BORN file by itself.
- **Older installs without `phono3py-load`:** the explicit command the manual
  workflow used, `phono3py --fc2 --fc3 -c POSCAR --dim ... [--dim-fc2 ...]
  [--nac]`.

The conductivity job tries each form in turn, so a cluster module of either
age works without configuration.

The Wigner method needs the separate
[phono3py-wte](https://github.com/MSimoncelli/phono3py-wte) plugin on phono3py
v4. Older versions use the built-in `--wigner` option.

## Status

| Part                                                   | State                      |
| ------------------------------------------------------ | -------------------------- |
| Convergence, optimisation, phonopy, QHA, BORN/POP, phono3py | working                |
| Batch versions of all of the above                     | working                    |
| AMSET menu and the batch tensor and AMSET stages       | placeholders, being built  |
| zT plots                                               | not yet implemented        |
| Phono3py lifetime / JDOS options                       | placeholders               |

## Tests

```bash
python -m unittest discover -s tests
```

The tests mock every VASP, phonopy, phono3py and scheduler call, so they run
anywhere. No cluster or VASP licence is needed.

## Citing gogophono

If you use gogophono in your research, please cite it. The repository includes a
[CITATION.cff](CITATION.cff) file, so GitHub's **Cite this repository** button
(in the sidebar) gives ready-made BibTeX and APA entries.

Please also cite the codes gogophono drives, such as VASP, phonopy and phono3py,
following their own citation guidelines.

## License

gogophono is released under the [MIT License](LICENSE).
