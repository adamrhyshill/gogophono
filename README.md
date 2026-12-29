# gogophono

An interactive command-line tool for setting up, submitting and analysing VASP
phonon calculations on HPC clusters. It covers k-point/ENCUT convergence,
structure optimisation, harmonic phonons (phonopy), lattice thermal conductivity
(phono3py), and the Born-charge/dielectric run that both need for polar
materials. Every stage runs as a batch from the Workflow menu, over one
structure or a folder of many; per-structure menus cover inspection and fixes.

The end goal is the thermoelectric figure of merit, zT: lattice thermal
conductivity from phono3py, combined with electronic transport from AMSET. The
electrical property calculations, the AMSET transport runs and the zT
contour figures are in place (see [Status](#status) and
[zT and its figures](#zt-and-its-figures)).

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
available systems and says how to add yours. **Workflow → 1 → 1** checks this
before it converts or standardises anything.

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
    3_electrical_calcs/          band structure, HSE06 gap, elastic, deformation
                                 and dielectric runs for AMSET
    4_amset_calcs/               AMSET transport: convergence/i<factor>/ and
                                 production/ runs
    qha_calcs/                   optional quasi-harmonic volumes
    analysis/
        phonons/                 bands, DOS, thermal properties, POP frequency
        qha/                     E-V curve, QHA summary, Grueneisen
        lattice_thermal/         kappa convergence, kappa_lattice_vs_T*.csv
        electrical/              band gaps, elastic and dielectric tensors,
                                 AMSET settings
        transport/               interpolation factor choice,
                                 amset_transport.csv
        zt/                      zt.csv: zT per axis and averaged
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
- **`<name>.mcif`**: a magnetic CIF (for example from MAGNDATA) is handled
  like a CIF and also brings its magnetic order (see below).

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

Each convergence test is a job array: its (cutoff, k-mesh) points are listed
in `convergence_points.json` when the test is set up, and each point runs as
its own array task (at most 10 at once per test). The walltime you give is for
one point, not the whole sweep. A short walltime lets the scheduler fit the
tasks into gaps in the queue (backfill), so they usually start sooner than a
single multi-day job would. Auto-configured, each point gets
`resources.convergence_walltime` from `workflow_config.yaml` (12 hours unless
set; never more than the walltime other jobs get, and empty to use that). A finished point writes `point_result.json` in its
folder, and `convergence_test.csv` is rebuilt from those, in sweep order, as
points finish. One failed point does not stop the others.

A structure that already has a `0_convergence_test` is not set up again, so
re-running **Set up & submit** only picks up new structures. To restart tests
that failed, were stopped, were never queued, or whose setup broke before the
job script was written, use **Batch convergence → Resubmit failed, stopped or
never-started convergence tests** (Set up & submit also offers it when it finds
nothing new). It lists each unfinished test with its status and the time since
its last output, and resubmits the ones you pick. You can keep the existing job
scripts or rewrite them with new cores, walltime and nodes; it shows the
walltime the scripts ask for beside the one `workflow_config.yaml` now gives.
For example, if the queue wait is too long for the default walltime, cancel
the jobs, lower `default_walltime` in the file, then resubmit, rewrite and
auto-configure. gogophono reads the file again when it changes, so there is no
need to restart it. Only the (cutoff, k-mesh) points that have not finished are
resubmitted (e.g. `--array=2,5-6`). A test set up before points ran as an array
still runs every point in one job if its script is kept; rewritten, it becomes
an array and its finished points are kept.

When some of a test's points have finished, its walltime on resubmission is
sized from their run times, so it asks for no more than it needs and waits
less in the queue. Each point still to run is scaled by cost (ENCUT^1.5 ×
irreducible k-points) from the finished point nearest below it, and never
predicted longer than a costlier point that already finished. The longest
prediction is then doubled, 10 minutes are added for start-up, and the result
is rounded up to 15 minutes, with at least 30. A point whose SLURM log says it
ran out of time gets at least twice the walltime it had. The walltime is never
more than other jobs get. This applies to kept and auto-configured scripts; a
walltime you type in is used as given, and the new walltime is printed with
the point it was scaled from. The logs of a failed run are moved to `failed_logs/<date-time>/`
so the progress report judges the new run by its own output. On SLURM the queue
is read with `squeue`, and a test with a job still pending or running is left
alone. Elsewhere, or where `squeue` cannot be run, check that a test is not
still in the queue before you resubmit it.

To see your jobs in the queue without leaving gogophono, type **`j`** in any
menu. On SLURM it lists each job's id, name, state, run time, time limit,
reason or node, and the folder it runs in. On SGE it shows `qstat -u <you>`.
Press Enter to return to the menu, which is drawn again on a clear screen.

### Symmetry, cell choice and magnetic order

Before its first calculation, every structure is symmetrised with spglib (the
library phonopy uses for symmetry). The lattice is idealised, and each atom is
placed exactly where its space group puts it, by averaging it over the
group's operations. The structure is then written in a standard setting. One
line per structure reports the space group and the atom count before and
after. The cell as given is kept as `INPUT_CELL` (POSCAR format), and what was
done is recorded in `symmetry.yaml`. Structures that cannot be standardised
(overlapping atoms, partial occupancies) are reported and are not set up.

- **Cell.** The default is the standard **conventional** cell. **primitive**
  gives fewer atoms and cheaper runs. Change the default from the main menu
  (`c. Cell & +U`).
- **Setting.** By default the structure is written in the International Tables
  standard setting, and spglib may relabel the axes to get there: a Pbnm CIF
  becomes Pnma, monoclinic cells use the b-unique standard cell and triclinic
  cells are reduced. The cell is oriented with a along x and b in the xy
  plane, the same convention as ASE. Use `setting: input` in `structure.yaml`
  to keep the input's own setting, axis labels, origin, orientation and atom
  order (a Pbnm CIF stays Pbnm). The cell is still symmetrised in place.
  `cell: input` means the same thing. With `setting: input`, a magnetic order
  that needs a larger cell gets a supercell along the input's own axes where
  one fits.
- **Tolerance.** The default is `1e-3` Å. When a CIF declares a space group
  that is not found at that tolerance (as happens with rounded experimental
  coordinates), looser tolerances up to 0.1 Å are tried. The declared group
  is accepted only if one of them finds it, and the report says so.
- **Magnetic order.** Collinear moments are part of the symmetry: Fe↑ and
  Fe↓ count as different atoms. The cell is therefore never smaller than the
  magnetic cell, whichever cell you choose. The order comes from, in priority
  order: `structure.yaml`, then a magnetic CIF's moments, then the **magnetic
  order screen** (below). Without any of these, the composition default
  applies: ferromagnetic, seeded for elements that usually carry a moment.
- **+U.** Oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W get the
  Materials Project U values on the d states (LDAUTYPE 2, e.g. Fe 5.3 eV, Ni
  6.2 eV). The values are decided once per structure, when it is
  standardised, and stored in `symmetry.yaml`, so every stage of that
  structure (convergence test included) uses the same U. Override per
  structure with `u: off` or `u: {Fe: 4.0}`, or switch it off globally
  (`c. Cell & +U`). A template whose INCAR already sets `LDAU = .TRUE.` is left
  alone.

#### The magnetic order screen

You can start from a plain folder of CIFs. Their spins are not known, so
**Batch convergence → Magnetic order screen** (run after the convergence
thresholds are computed) works the order out:

- **Structures that need no screen pass straight through**: those with no
  magnetic elements, an order already given, molecular crystals (by the
  mol/mat detection) and anything with magnetism off. If the convergence test
  was spin-polarised and the moments vanished (for example Ti⁴⁺ in SrTiO₃),
  the structure is recorded as **non-magnetic**, and later stages run with
  ISPIN = 1, which is cheaper.
- **Extended magnetic materials** get candidate orders:
  - ferromagnetic;
  - ferrimagnetic (one set of symmetry-equivalent magnetic sites flipped);
  - antiferromagnetic, from propagation vectors with components 0, ½ or 1 of
    the conventional cell (A-, C- and G-type in perovskites; type-I and AFM-II
    in rock salt).

  Equivalent candidates are merged. Each is built in its smallest magnetic
  cell, capped at 4× the primitive cell, with at most 8 candidates. Each runs
  as a static calculation at the converged ENCUT and k-point spacing, with
  the structure's +U. Every candidate uses Gaussian smearing (σ = 0.05 eV),
  so the energies are comparable and coarse meshes in larger cells still run.
- **Running the same step again** once those jobs finish picks the lowest
  energy per atom. A candidate whose moments changed pattern during its run is
  passed over, and a winner whose moments vanished means the structure is
  non-magnetic. The result is stored in `symmetry.yaml`, a table is written to
  `0_magnetic_screen/screen_results.csv`, and the structure is standardised
  again in the winning magnetic cell. The optimisation then starts from that
  cell, with the converged k-point spacing carried over.

Batch optimisation waits for any structure whose screen is unfinished, and
says which ones. The progress report (**Workflow → p**) adds a `Magnetic` line
per structure: still to set up, candidate runs finished (failed runs are
flagged), or the order chosen and its cell. The limits are set in `defaults.py`
(`SCREEN_MAX_CANDIDATES`, `SCREEN_MAX_CELL_FACTOR`), and the screen can be
switched off from `c. Cell & +U` (magnetic materials then start
ferromagnetic). It finds collinear orders only. Large cells, such as spinels,
are limited to the orders that fit within the cap.

#### Tensor frames

Every stage of a structure computes in the same Cartesian frame, that of its
standardised cell. Scalars (energies, frequencies, κ averages) don't depend
on that frame, and the tensors are consistent with one another. For reading
and comparing them, each exported tensor is also written in two more frames:

- **`ieee`**: the IEEE 176 / Materials Project convention for the crystal's
  standard conventional cell. This is the frame published elastic,
  piezoelectric and dielectric tensors use. For monoclinic cells, for
  example, y ∥ b and z ∥ c. For a magnetic supercell it refers to the axes of
  the crystal itself.
- **`input`**: the Cartesian frame of the input file (`INPUT_CELL`). For a
  POSCAR or `.vasp` input that is exactly the file's frame. For a CIF it is
  pymatgen's frame for the CIF's lattice (c along z, a in the xz plane), so in
  orthogonal lattices x, y, z run along the CIF's own a, b, c. These are the
  labels before any relabelling to the standard setting: for a Pbnm CIF,
  `k_xx` is along the Pbnm a.

| Exported in the calculation frame | Also written as |
| --- | --- |
| `kappa_lattice_vs_T*.csv` | `kappa_lattice_vs_T*_ieee.csv`, `kappa_lattice_vs_T*_input.csv` |
| `BORN` (stays as phonopy reads it) | `born_tensors.csv` (ε∞ and Born charges, one row per frame) |

Each folder gets a `tensor_frames.json` with the rotation from the
calculation frame to each frame. The isotropic average (`k_iso`) is the same
in every frame. The `input` frame is available for structures standardised by
this version, whose `symmetry.yaml` records the rotation from the input.
The elastic tensor (`elastic_tensor.csv`) and the dielectric tensors
(`dielectric_tensors.csv`) from the electrical property stage follow the same
pattern. Transport tensors from the AMSET stage will too.

#### Carrying the order through

The stored moments are carried through every later stage. They set
ISPIN/MAGMOM in every INCAR, convergence test included. Supercell MAGMOMs are
mapped atom by atom, so an antiferromagnetic pattern survives. For an
antiferromagnet, phonopy and phono3py are given `--magmom` and a primitive
matrix that keeps up and down spins apart, so the displacements use the
magnetic symmetry. The global `s. Magnetism: off` setting still switches
magnetism off everywhere.

#### Overriding: `structure.yaml`

**`structure.yaml`** sets the cell, tolerance, magnetic order and U. You only
need it to override the automatic choices. One file at the top of a batch
covers every structure under it. **Tools → Write a structure.yaml template**
writes one that lists each structure with magnetic elements:

```yaml
cell: conventional          # conventional | primitive | input
setting: standard           # standard | input (keep e.g. Pbnm, its axes and frame)
symprec: 1.0e-3             # Angstrom
structures:                 # keyed by structure folder name; 'Fe*' patterns allowed
  NiO:
    magmom: {Ni: 2.0}       # moments per element (mu_B)
    k: [0.5, 0.5, 0.5]      # AFM propagation vector (conventional reciprocal basis)
    cell: primitive         # the 4-atom magnetic cell rather than 12 atoms
  Fe_bcc:
    magmom: {Fe: 2.2}       # ferromagnetic
  Cr_afm:
    magmom: [3.0, -3.0]     # one per site, in the input file's order
  SrTiO3:
    magmom: off             # non-magnetic, whatever the composition
  FeS2:
    u: {Fe: 2.0}            # +U in eV (default: MP values for oxides/fluorides)
```

With `k`, each magnetic site gets ± its element's `magmom`, on the supercell
that `k` needs. The sign is that of cos(2π k·(r − r₀)), measured from the
first magnetic site r₀; a π/4 shift is applied when a site falls on a node.
In a perovskite, `[0, 0, 0.5]` is A-type, `[0, 0.5, 0.5]` is C-type and
`[0.5, 0.5, 0.5]` is G-type. In rock salt, `[0.5, 0.5, 0.5]` is AFM-II and
`[1, 0, 0]` is type-I. Top-level keys apply to every structure in the folder
and below. A `structure.yaml` inside a structure's own folder overrides one
further up. Giving `magmom` skips the magnetic order screen for that
structure.

When a structure's settings change, it is standardised again from
`INPUT_CELL` the next time convergence is set up. This only happens while the
structure has no convergence test, because a structure with one is never
changed; the magnetic order screen is the one exception. Soft-mode distortions
that reuse their parent's convergence settings are not re-standardised, and
they start from the composition default moments.

The stages run in this order:

1. **Convergence**, then the **magnetic order screen** (magnetic materials
   only), then **optimisation**. In series: each waits for the previous
   stage's jobs to finish.
2. **Harmonic phonons**: displaced supercells, then force calculations, then
   `FORCE_SETS` and force constants. The force calculations are one job-array
   task per displacement. If the array stops before every displacement has
   run (a walltime or memory kill, a cancelled job, a split array whose later
   part was refused), **Workflow → 3 → 6** (phono3py: **Workflow → 5 → 7**)
   resubmits only the unfinished displacements as the same array tasks, and
   keeps the finished ones. It lists each structure's finished, failed and
   never-started runs, leaves alone any structure with a job still in the
   queue, and moves the unfinished run folders and failure logs into
   `failed_logs/` first. You can keep the job scripts or rewrite them, for
   example with a longer walltime after a timeout. The single-structure Force
   generation menus have the same option.
3. **BORN / dielectric**. Needed for any gapped (polar) material, because NAC
   (the non-analytical correction behind LO-TO splitting) is built from it. It
   only needs the phonon folder from step 2's setup, so submit it alongside
   the force calculations.
4. Two branches, which can run in parallel once the BORN run is set up (the
   progress report holds Branch B back until then, since its dielectric check
   starts from that run). A structure with imaginary harmonic modes goes no
   further: both branches skip it until its soft modes are followed
   (**Workflow → 3 → 4**), unless you include it when asked.
   - **phono3py**: pair displacements, then force calculations, then `fc3.hdf5`
     (`fc2.hdf5` is taken from step 2, not recomputed). Then a q-point
     convergence sweep, mesh selection, and `kappa_lattice` against
     temperature.
   - **Electrical properties**, the material tensors AMSET needs, on the
     optimised cell in `3_electrical_calcs/`:
     - band structure: one static run on 3x the optimisation's k-mesh
       (Gamma-centred, `LWAVE = .TRUE.`). Its `vasprun.xml` is the band
       structure AMSET interpolates, and `amset wave` turns its `WAVECAR`
       into `wavefunction.h5`. Cleanup keeps that `WAVECAR` until then;
     - band gap (on request): one static HSE06 run on the optimisation's mesh,
       for AMSET's `bandgap` (scissor). Pressing Enter at **Workflow → 6 → 1**
       submits everything but this run, because on a large cell it can cost
       more than the rest of Branch B together; pick it by number to include
       it. Without it AMSET uses the semi-local bands unscissored, which is
       reported. Both gaps are read with `amset plot
       band --stats`, which interpolates between k-points. Without AMSET
       the gap on the mesh is used and marked as such: it overestimates
       when the band edges fall between k-points (SrTiO3 HSE06 on a 6x6x6
       Monkhorst-Pack mesh: 3.47 eV on the mesh, 2.902 eV interpolated);
     - elastic constants: one IBRION = 6, ISIF = 3 run (ENCUT at least
       1.3x ENMAX, since it uses the stress);
     - deformation potentials: `amset deform create`, a static ICORELEVEL = 1
       run on the bulk cell and each strained cell (one job array), then
       `amset deform read` for `deformation.h5`. AMSET can be in its own
       environment (see [AMSET in its own environment](#amset-in-its-own-environment));
     - dielectric: the BORN run repeated on 2x and 3x its k-mesh. The
       coarsest mesh within 2% of the next denser one is used. In the SrTiO3
       reference run the static dielectric was 287 on the optimisation's
       6x6x6 mesh and 352 on 12x12x12 and 18x18x18, so the BORN run's mesh
       alone is not enough. When epsilon_inf on the BORN run's mesh is more
       than 2% off the converged mesh's, the progress report shows BORN as
       `TO DO` and **Workflow → 4 → 3** rebuilds `BORN` from the converged
       run. The POP frequency is then computed again. Kappa results made with
       the old `BORN` are moved into an `old_BORN_<time>` folder (it asks
       first; nothing is deleted), so the RTA sweep runs again with the new
       NAC. AMSET runs that already finished keep the old POP frequency, and
       are named.

     Collecting writes `analysis/electrical/amset_material_settings.yaml`.
5. **AMSET transport**, combining both branches (**Workflow → 7**, or the
   Electrical properties menu, options 14-18). AMSET's `pop_frequency`
   comes from neither branch: it is a phonon property, built from
   `FORCE_SETS` (step 2) and `BORN` (step 3). It takes seconds and needs no
   job, so **it is made automatically** as soon as both exist: at the end of
   **Workflow → 3 → 2** (force sets) or **Workflow → 4 → 2** (BORN files),
   whichever finishes the pair, and again before **Workflow → 6 → 2**
   (Branch B collection) and AMSET submission, for any structure where it is
   missing or older than `FORCE_SETS` / `BORN`. **Workflow → 7 → 6** runs
   the same catch-up on its own (and **p** in the Electrical properties
   menu, or option 4 of the Phonopy BORN menu, for one structure). It is
   AMSET's own weighting of the Gamma-point modes
   (see [The POP frequency](#the-pop-frequency-and-phonopy-spectroscopy)).
   The settings file picks it up when it exists and marks it missing when it
   does not. AMSET leaves out, without a warning, any
   scattering mechanism whose inputs are missing, so every input is checked
   before a run is set up: a structure still missing one is named and
   skipped. Only the band gap is optional (without it the bands are not
   scissored, which is reported).
   - **Interpolation convergence:** factors 10, 20 and 30 over 200-1000 K
     (100 K steps) and 1e16-1e22 cm^-3 (one per decade), n- and p-type.
     The smallest factor whose conductivity and electronic thermal
     conductivity are within 5% of the next factor's at every point, and
     whose Seebeck coefficient is within 5% or 10 µV/K, is used. In the
     SrTiO3 reference run 10 and 20 differ by up to 15% in conductivity,
     and 20 and 30 by at most 4.2%, so 20 is chosen, as it was by hand.
   - **Production:** that factor over 200-1000 K in 20 K steps and
     1e16-1e22 cm^-3 in quarter decades, n- and p-type.

   Both grids can be changed when submitting. Each AMSET run covers one
   carrier type and concentration at every temperature, on one whole node,
   and the runs go out as a job array. Re-submitting only redoes the runs
   that have not finished. Collecting writes
   `analysis/transport/amset_transport.csv`: conductivity, Seebeck
   coefficient, electronic thermal conductivity, mobilities and power
   factor, per carrier type, concentration and temperature.

   **What each stage still needs is shown up front.** The progress report
   (**Workflow → p**) is a checklist: each structure gets one line per stage
   (convergence, optimisation, phonons, BORN, POP frequency, phono3py,
   Branch B, AMSET, zT), marked `done`, `running`, `TO DO`, `waiting` or
   `FAILED`, with the option to run next. Options are written as paths from
   the Workflow menu: `Workflow 6 > 2` is option 6 on the Workflow menu, then
   option 2 on the menu it opens. A stage that is under way lists its
   calculations beneath it, and each structure ends with a `Next:` line. A
   summary then counts every stage over the batch and lists the options to
   run now with the structures each will act on, for example:

   ```
   [2] STO
       done     2 Optimisation     COMPLETE (1_structure_optimisation)
       done     3 Phonons          FORCE_SETS done; stability: stable
       running  4 BORN             dielectric run queued / running
                                   -> then Workflow 4 > 2 (generate BORN files)
       waiting    POP frequency    waits on BORN (stage 4); computed automatically then
       TO DO    5 Phono3py (A)     not started -> Workflow 5 > 1 (phono3py displacements + force calcs)
       ...
       Next: Workflow 5 > 1, Workflow 6 > 1

   To do now (each option acts on every structure that is ready):
       Workflow 5 > 1  phono3py displacements + force calcs       STO, MgO
   ```

   When AMSET cannot run yet, its line names the missing inputs; **Workflow
   → 7 → 5** gives each with the option that makes it, saying whether to run
   the calculation, wait for one that is queued, or collect one that has
   finished (for example `deformation.h5  run finished - collect it: Workflow
   6 > 2`). Once the inputs are all there, it names the next AMSET step
   instead. The Electrical
   properties menu shows the same check on one line under the folder path,
   with the single-structure menus' options. The results summary
   (**Workflow → s**) has the same information as columns: `amset_ready`,
   `amset_missing`, `amset_stage`, Branch B and POP progress, the
   interpolation factor and the highest n- and p-type power factors. All of
   these use the check the AMSET submission makes, so they always agree with it.

   **Collecting waits for every run.** Each collect step works on whichever
   runs have finished: the convergence thresholds (**Workflow 1 > 2**), the
   kappa mesh choice (**5 > 4**), the AMSET factor comparison (**7 > 2**) and
   the AMSET transport results (**7 > 4**). A structure whose runs have not all
   finished would be judged on part of its data, and the next stage would build
   on it. So before collecting, the menu lists those structures and asks
   whether to include them. Press Enter (no) and they are held back and listed
   at the end. A structure you do include is marked in the checklist (for
   example `thresholds set from 5 of 9 points (the rest unfinished)` or
   `kappa(T) exported (mesh 12x12x12); chosen without 1 unfinished mesh(es)`).
   If more of its runs finish later, the step comes back as `TO DO`. The zT
   step waits while either of its inputs is being redone, and comes back as
   `TO DO` when they change after `zt.csv` was written.

   Jobs that were set up but never queued (a dry run, a refused submission or a
   setup that stopped part way) show as `TO DO` with the option that submits
   them, not as `queued`.

Notes on the phono3py branch:

- **Unstable structures are stopped by default.** Structures with imaginary
  harmonic modes are refused before any pair displacements are made, because
  phono3py drops those modes from kappa. You can override this, for example
  for a high-symmetry phase you are studying on purpose.
- **NAC needs the BORN file.** Gapped materials need it before conductivity
  runs will start. Metals (a semi-local gap of 0.05 eV or less) are exempt,
  and AMSET cannot run for them. PBE closes some small gaps, so a narrow-gap
  semiconductor can be taken for a metal. It is treated as a semiconductor
  instead when Branch B has found an HSE06 gap, or when its folder holds an
  empty file named `treat_as_semiconductor`. It then needs a BORN run like any
  other gapped material. A dielectric run on gapless semi-local bands can fail
  or give a very large epsilon_inf, so check the result, or set `born_calc` up
  with +U or a hybrid INCAR.
- **Choose the mesh with an RTA sweep.** The sweep keeps all meshes odd or all
  even, because the two sample the region around Gamma differently. A mesh is
  selected when it is within tolerance of every denser mesh, at every
  temperature you ask for. By default those are 300 K and both ends of the
  AMSET temperature grid (200 and 1000 K): kappa converges worst at low
  temperature, and the zT map uses the whole range.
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
| Electrical properties | band structure and wavefunction, HSE06 band gap, elastic constants, deformation potentials, dielectric k-mesh check, AMSET material settings, AMSET transport runs |
| Analysis     | band/DOS plots, thermodynamics, irreps, Grueneisen, lattice energies, polymorph comparison |
| Tools (`t`)  | input-file checks, file conversion, CIF tidying, structure inspection, structure.yaml template, cleanup, AMSET and Phonopy-Spectroscopy setup |

The main menu also sets four options that apply everywhere:

- **Operation mode**: `auto` / `mol` / `mat`. This chooses between
  molecular-crystal and extended-material INCAR defaults. `auto` detects it
  per structure.
- **Magnetism**: `auto` / `off` / `on`. A magnetic order given in
  `structure.yaml` or a magnetic CIF takes precedence over `auto` and `on`.
- **Cell & +U**: the cell new structures are standardised to
  (`conventional` / `primitive` / `input`), the symmetry tolerance, automatic
  +U on or off, and the magnetic order screen on or off; see
  [Symmetry, cell choice and magnetic order](#symmetry-cell-choice-and-magnetic-order).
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

## AMSET in its own environment

AMSET and phonopy often cannot be installed in the same environment: they
need incompatible versions of shared libraries. gogophono never imports
AMSET. Every AMSET step runs the `amset` command as a separate process, and
the results come back as files. So AMSET can live in an environment of its
own, and gogophono can set that up for you.

**The easy way: Tools → Set up AMSET.** It needs no knowledge of
environments:

1. It looks for an AMSET that is already installed: in gogophono's own
   environment folder, in your conda environments, and in the usual
   `~/miniconda3/envs`, `~/miniforge3/envs`, `~/.conda/envs` (and similar)
   folders. Each one found is tried, and the first that runs is offered.
2. If none is found, it offers to install AMSET in a new environment of its
   own. By default this is `~/.local/share/gogophono/amset-env`, or a folder
   you choose, for example in your work or scratch space if home is small.
   - With conda, mamba or micromamba available (for example after
     `module load anaconda`), it installs prebuilt packages from conda-forge.
   - Without them, it makes a Python virtual environment and installs AMSET
     with pip. One package (BoltzTraP2) is then compiled, which needs a C++
     compiler (`module load gcc`) and Python 3.10 or newer.

   The install downloads a few GB and takes 5–30 minutes. Run it on a login
   node, because compute nodes usually have no internet. If it fails, the
   message says why in plain terms (no internet, out of space, no compiler,
   Python too old) and what to do.
3. You can also give the path to an `amset` you installed yourself.

The choice is saved in `~/.config/gogophono/amset.yaml`; there is nothing to
edit. You do not have to open the Tools menu first: when an AMSET step finds
no AMSET, it searches the same places by itself, and offers the setup if
nothing is found.

**Choosing the command yourself.** An entry in
`~/.config/gogophono/workflow_config.yaml`, under your system, overrides the
saved choice:

```yaml
  software:
    amset:
      executable_name: "~/.conda/envs/amset/bin/amset"
```

- Use the full path to the environment's `amset` script. It names that
  environment's own Python, so no `conda activate` is needed, and
  activation does not work from a subprocess or a non-interactive job.
  A command with arguments, such as `conda run -n amset amset`, also works.

**How the command is chosen:** the `workflow_config.yaml` entry, then the
saved choice, then `amset` on the `PATH` (fine when one environment holds
everything), then the search above.

- An AMSET from its own environment runs with `PYTHONPATH`, `PYTHONHOME`
  and the user site-packages (`~/.local`) switched off, so nothing from
  gogophono's environment leaks into AMSET's.
- **Tools → Show my current settings** shows the AMSET command, where it was
  set, and checks that `amset --help` runs.

## The POP frequency and Phonopy-Spectroscopy

AMSET treats polar optical phonon scattering with one effective frequency,
its `pop_frequency` setting. gogophono computes it from the harmonic phonons
and the Born charges (`FORCE_SETS` + `BORN`): phonopy writes the Gamma-point
modes, and each optical mode is weighted by how strongly it couples to the
electric field, `|V| / (2 sqrt(w))`, where `V` is the mode's dipole (the Born
charges applied to its eigendisplacements). This is AMSET's own procedure
(method 2 of the `CalcPOP.py` script in the SrTiO3 example). AMSET averages
over a sphere with Lebedev quadrature (974 fixed directions from pymatgen's
`quad_data.json`, which nothing in the workflow computes). gogophono uses the
exact value of that average for `pop_frequency`, so the quadrature is the
approximation: per mode the grid is off by at most -0.18% to +0.05%. On SrTiO3
this gives 4.8307 THz, against 4.8308 THz from the quadrature (the reference
value is 4.83 THz). `analysis/phonons/pop_frequency.yaml` also gives, for
comparison only, `pop_frequency_amset_lebedev` (the quadrature value, matching
AMSET's `phonon_frequency.py` tool to the last digit) and
`pop_frequency_ir_weighted` (method 1). AMSET's settings take `pop_frequency`.
The derivation, the comparison with the quadrature and a standalone script are
in [docs/pop_frequency_guide.md](docs/pop_frequency_guide.md).

The modes and Born charges are read with
[Phonopy-Spectroscopy](https://github.com/skelton-group/Phonopy-Spectroscopy).
It has no installer and is not on PyPI, so **gogophono fetches it for you**:
the first time a POP frequency is due, it offers to clone it into
`~/.local/share/gogophono/Phonopy-Spectroscopy` (it downloads the archive
instead if git is not available) and adds its `lib` folder to the import path
itself. There is no `PYTHONPATH` to set. **Tools → Set up
Phonopy-Spectroscopy** does the same at any time. From there you can also
choose another folder, point gogophono at a clone you already have, or update
the clone (`git pull`). The choice is saved in
`~/.config/gogophono/spectroscopy.yaml`. Fetching needs internet access, so
run it on a login node. Its dependencies (numpy, PyYAML, h5py, phonopy) are
already installed with gogophono.

## zT and its figures

zT = S²σT / (κ_e + κ_L) combines the AMSET production results
(`analysis/transport/amset_transport.csv`) with phono3py's lattice thermal
conductivity (`analysis/lattice_thermal/kappa_lattice_vs_T.csv`, or the
`_lbte` / `_wigner` export). Both are in the calculation frame, so the axes
line up. **Workflow → Batch AMSET → 7** writes `analysis/zt/zt.csv` for every
structure that has both, with zT along each axis (`zT_xx`, `zT_yy`,
`zT_zz`), from the axis-averaged σ, S and κ (`zT_iso`, as AMSET's own
`power_factor_iso` is), and as the mean of the three axes (`zT_mean`). For a
cubic material these are all the same. The AMSET temperatures normally lie on
phono3py's 10 K grid. One between grid points is interpolated (and reported),
and one outside the grid is left out, never extrapolated. The best zT per
carrier goes into the results summary.

The same option then draws the contour figure: temperature against carrier
concentration, one panel per material and carrier type, with one colour bar
across the top on a scale shared by every panel. Materials go down the rows
(n- and p-type side by side) or across the columns (n-type above p-type). A
carrier type with no results gets a hatched "no p-type data" panel, so the
grid stays regular.

Everything about the figure is in `zt_plot.yaml` in the batch folder, which is
written the first time, listing the structures found. **z** on the main menu
(or on the workflow menu) opens the **zT figure menu**, which sets every one of
these settings with the current value shown beside each option. It covers the
materials (add, remove, reorder, relabel, κ_L per material), carrier types, zT
direction, layout, width and journal, height, fonts, colour scale, axes,
labels and markers, and output files. Draw from there (`d`), or turn on
redrawing after every change (`a`). Workflow → Batch AMSET → 7 and Analysis →
8 write the zT tables, draw the figure and then open this menu. The menu saves
each change into `zt_plot.yaml` straight away, keeping its comments, so the
file can also be edited by hand and redrawn from the command line:

```bash
gogophono-zt --init <batch folder>             # write zt_plot.yaml (if not done from the menu)
gogophono-zt zt_plot.yaml                      # draw every figure in its 'figures' list
gogophono-zt zt_plot.yaml --figure zt          # just the zT contours
gogophono-zt zt_plot.yaml --width double --layout columns
gogophono-zt zt_plot.yaml --width onehalf --journal nature --format tiff
```

* **Width**: `single`, `onehalf` or `double`, looked up for the `journal`
  (elsevier 90/140/190 mm, nature 89/120/183, acs 82.5/–/177.8, rsc 83/–/171,
  aip 85.6/–/170, aps 86/–/178, ieee 88.9/–/181.9; where a publisher defines
  no 1.5-column width the midpoint is used), or any width in mm. The height
  follows from `panel_aspect` unless `height_mm` is set. Check the figures
  against your journal's author guide.
* **Text**: font family and list (the first installed is used; maths such as
  `SrTiO$_3$` uses the same font), size in pt (7 by default), material labels
  beside the rows / above the columns or inside the panels, panel letters
  `(a)` or `a`.
* **Colour**: a single-hue blue scale by default (white is zT = 0), or any
  matplotlib map (`viridis`, `cividis`, ...); `zt_max` fixes the top of the
  scale, for instance to match another figure (values above it get an arrow
  on the colour bar); the number of bands or their values.
* **Content**: zT direction (`iso`, `mean`, `xx`, `yy`, `zz`, `max`), κ_L
  treatment, temperature and concentration ranges, which axis is which,
  contour lines and their labels, and a star with the value at each panel's
  largest zT.
* **Output**: pdf, png, svg, eps, tiff (LZW), jpg, at a set dpi. Fonts are
  embedded as TrueType (`pdf.fonttype 42`), as most publishers ask.

zT is recomputed from each structure's results every time the figure is drawn,
so the figure and `zt.csv` always agree. A material can also point at a zT CSV
of its own (`path: my_zt.csv`, with `carrier`, `concentration_cm3`,
`temperature_K` and `zT_<direction>` columns), for results from elsewhere.

### Styles

`style: group` (menu option **s**, or `gogophono-zt --init <folder> --style
group`) gives the look of the group's
[ZT-Calc-Workflow](https://github.com/skelton-group/ZT-Calc-Workflow) scripts:
smooth viridis shading between the calculated points, red labelled contour
lines, doping level on x, p-type panels first, "(a) p-type X" boxes, Calibri
8 pt with ticks inside on all four sides. A style only sets defaults: any
value in the file still wins, so the materials, the carrier types (n, p or
both, in either order) and everything else stay editable. Switching style in
the menu rewrites the look settings and keeps the materials, figures, carriers,
zT direction and κ_L. Compared with those scripts:

* the colour bar keeps its thickness in mm (`colorbar_thickness_mm`) for any
  number of rows or columns, instead of a fixed share of the figure height;
* its label sits upright beside it (`colorbar_label_position: left`);
* contour levels default to a few round values inside the data
  (`contour_levels: auto`), so a material with zT below 0.25 still gets
  lines; a fixed list such as `[0.25, 0.5, 1, 1.5, 2, 2.5]` can be set;
* tick labels and axis labels appear on the outer panels only, so
  neighbouring panels' labels never collide.

### The other figures

The same `zt_plot.yaml` draws the group's other figures from gogophono's own
results, with the same fonts, widths and letters (`figures:` lists which ones
**d** and `gogophono-zt` draw; `--figure NAME` draws one):

* `electrical_vs_n`: σ, |S|, the power factor S²σ and κ_e (and zT if asked)
  against carrier concentration at one temperature (the nearest calculated
  one is used and reported);
* `electrical_vs_t`: the same against temperature at one concentration;
* `lattice_thermal`: κ_L, κ_L/τ^CRTA and τ^CRTA against temperature per
  tensor component, a material per column.

Colour marks the material and line style the carrier type. The κ_L/τ^CRTA and
τ^CRTA panels are the constant relaxation-time analysis of the RTA run
(J. M. Skelton, *J. Mater. Chem. C* **9**, 11772 (2021)). The RTA κ_L export
writes it to `analysis/lattice_thermal/kappa_crta_vs_T.csv`, with the column
names of the group's `CRTA.py`, so their scripts read it too. For a structure
exported before this existed it is made from the kappa file on the first draw.
Each figure has its own section (quantities, direction, fixed temperature or
concentration, ranges, log axes, y limits, width, output name), plus shared
`lines` (colours, widths, carrier line styles, legend) and `quantity_labels`.
Menu options 14–19 set them.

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
| Electrical properties (band structure, band gap, elastic, deformation, dielectric), single and batch | working; `amset` needed on the cluster (its own environment is fine) |
| AMSET transport (interpolation convergence, production), single and batch | working; not yet run on a cluster through gogophono |
| zT (AMSET + kappa_lattice) and its contour figures     | working                    |
| Phono3py lifetime / JDOS options                       | placeholders               |

Spin-orbit coupling is not included anywhere (no `LSORBIT`). For compounds of
heavy elements such as Bi, Pb, Sb and Te it changes the band structure, so
band gaps, transport and zT can differ from published values that include it.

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
