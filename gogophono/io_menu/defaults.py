"""Default parameters for gogophono.

This is the one convenient place to change the program-wide defaults. Edit the
values below and every part of the program that starts from them picks up the
new value. Menus still let the user override these per run -- these are just the
starting points.
"""

# --- Interface / operation defaults ---

# Silent mode. When True, informational status output is suppressed (see
# gogophono.io_menu.output); interactive menus, prompts and errors are still shown.
SILENT = True

# Operation mode setting (decides which default INCAR values are used; see
# gogophono.io_menu.mode). "auto" detects molecular ("mol") vs extended material
# ("mat") from each structure at submission time; "mol"/"mat" pin the mode.
STRUCT_MODE = "auto"

# Magnetism treatment for generated INCARs (see gogophono.io_menu.magnetism):
# "auto" uses the composition heuristic, "off" forces ISPIN=1 / no MAGMOM, "on"
# forces spin-polarisation. Use "off" to override a false-positive magnetic flag
# (e.g. d0 transition metals like Ti(IV) in SrTiO3).
MAGNETISM = "auto"

# Which of VASP's recommended PAW potential tables new POTCARs use (see
# gogophono.io_menu.accuracy): "standard" for standard DFT, "gw" for
# calculations needing many unoccupied states (optics, GW; potpaw.64 only),
# "high" for high accuracy (potpaw.64: the reference table; potpaw.54: the GW
# table). The potential set (potpaw.54/.64) and functional (PBE/LDA) are
# detected from the config's pot_dir.
POTCAR_ACCURACY = "standard"

# --- Convergence acceptance thresholds ---

# Pressure / k-points convergence threshold, in kbar. A parameter counts as
# converged once its pressure change relative to the reference is below this.
THRESHOLD_K = 1.0

# Planewave energy-cutoff convergence threshold, in meV per atom. A parameter
# counts as converged once its energy change relative to the reference is below
# this.
THRESHOLD_CUT = 1.0

# --- Convergence selection behaviour ---

# Safe mode. When True, a value is only accepted as converged if it AND every
# larger/subsequent value stay within threshold (stricter, recommended). When
# False, the first value within threshold is accepted (faster but riskier).
SAFE_MODE = True
