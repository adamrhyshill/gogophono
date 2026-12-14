"""The thermoelectric figure of merit, zT, from the two branches of the workflow.

    zT = S^2 sigma T / (kappa_e + kappa_L)

The electronic part (sigma, S, kappa_e) comes from the AMSET production runs
(analysis/transport/amset_transport.csv); the lattice thermal conductivity
kappa_L from phono3py (analysis/lattice_thermal/kappa_lattice_vs_T.csv, or the
_lbte / _wigner export). Both are in the calculation frame (POSCAR.Opt), so the
axes line up without any rotation.

zT is given per axis and averaged two ways, because they differ for anisotropic
materials:

* ``zT_xx``, ``zT_yy``, ``zT_zz``: each axis on its own,
  sigma_ii S_ii^2 T / (kappa_e,ii + kappa_L,ii).
* ``zT_iso``: from the averaged quantities (sigma_iso, S_iso, kappa_e,iso,
  kappa_L,iso, each the mean of its diagonal), as AMSET's own
  power_factor_iso is.
* ``zT_mean``: the mean of the three axes' zT.

For cubic materials all of these are the same.

The temperatures AMSET ran at are normally all on phono3py's grid (0-1000 K in
10 K steps by default), so the two are joined on temperature. A temperature
between two grid points is interpolated linearly (and reported); one outside
the kappa_L grid is left out (and reported), never extrapolated.

Writes analysis/zt/zt.csv, one row per (carrier, concentration, temperature).
"""

import csv
import math
from pathlib import Path

import numpy as np

from gogophono.io_menu.file_validation import find_opt_final, validate_opt_dir
from gogophono.phonopy_calcs import phonopy_process as pp
from gogophono.phono3py_calcs import phono3py_process as p3
from gogophono.transport import amset_runs

AXES = ("xx", "yy", "zz")
DIRECTIONS = ("iso", "mean", "xx", "yy", "zz", "max")
DIRECTION_NAMES = {
    "iso": "from the axis-averaged sigma, S and kappa",
    "mean": "the mean of the three axes' zT",
    "xx": "along x",
    "yy": "along y",
    "zz": "along z",
    "max": "the largest of the three axes' zT",
}
KAPPA_MODES = p3.TRANSPORT_MODES
ZT_CSV = "zt.csv"

# a temperature this close to a kappa_L grid point is taken as on it
_T_MATCH = 1e-6


# ---------------------------------------------------------------------------
# paths


def analysis_folder(opt_path):
    return pp._analysis_folder(opt_path, pp.ZT_SUBDIR)


def zt_csv_path(opt_path):
    return analysis_folder(opt_path) / ZT_CSV


def transport_csv_path(opt_path):
    return amset_runs.analysis_folder(opt_path) / amset_runs.TRANSPORT_CSV


def kappa_csv_path(opt_path, mode="rta"):
    folder = pp._analysis_folder(opt_path, pp.ANALYSIS_SUBDIRS[pp.PHON3PY_DIR_NAME])
    return folder / f"kappa_lattice_vs_T{p3._kappa_label(mode)}.csv"


# ---------------------------------------------------------------------------
# reading


def _float_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def read_transport_csv(path):
    """amset_transport.csv as a list of dicts, numbers as floats."""
    rows = []
    for raw in _float_rows(path):
        row = {}
        for key, value in raw.items():
            if key == "carrier":
                row[key] = value
            elif value not in (None, ""):
                row[key] = float(value)
        rows.append(row)
    return rows


def read_kappa_csv(path):
    """kappa_lattice_vs_T.csv as (temperatures, {axis: values}), sorted by T.

    ``axis`` is xx, yy, zz or iso (W/(m K)).
    """
    table = _float_rows(path)
    if not table:
        raise ValueError(f"{path} has no rows")
    columns = {"T": "T [K]", **{a: f"k_{a} [W/m.K]" for a in (*AXES, "iso")}}
    missing = [c for c in columns.values() if c not in table[0]]
    if missing:
        raise ValueError(f"{path} lacks the column(s) {', '.join(missing)}")
    table.sort(key=lambda r: float(r[columns["T"]]))
    temperatures = np.array([float(r[columns["T"]]) for r in table])
    kappa = {
        axis: np.array([float(r[column]) for r in table])
        for axis, column in columns.items() if axis != "T"
    }
    return temperatures, kappa


def kappa_at(temperatures, kappa, T):
    """kappa_L per axis at T, and how it was found: 'grid', 'interpolated' or
    None (outside the grid: no value)."""
    if T < temperatures[0] - _T_MATCH or T > temperatures[-1] + _T_MATCH:
        return None, None
    i = int(np.argmin(np.abs(temperatures - T)))
    if abs(temperatures[i] - T) <= _T_MATCH:
        return {axis: float(values[i]) for axis, values in kappa.items()}, "grid"
    return (
        {axis: float(np.interp(T, temperatures, values))
         for axis, values in kappa.items()},
        "interpolated",
    )


# ---------------------------------------------------------------------------
# zT


def _zt(sigma, seebeck_uv, T, kappa_e, kappa_l):
    total = kappa_e + kappa_l
    if not total > 0:
        return math.nan
    return sigma * (seebeck_uv * 1e-6) ** 2 * T / total


def combine(transport_rows, temperatures, kappa):
    """zT rows from AMSET rows and the kappa_L table.

    Returns (rows, report) where report counts the temperatures that were
    interpolated and lists those left out (outside the kappa_L grid).
    """
    rows = []
    interpolated, outside = set(), set()
    for source in transport_rows:
        T = source["temperature_K"]
        kl, how = kappa_at(temperatures, kappa, T)
        if kl is None:
            outside.add(T)
            continue
        if how == "interpolated":
            interpolated.add(T)
        row = {
            "carrier": source["carrier"],
            "concentration_cm3": source["concentration_cm3"],
            "temperature_K": T,
        }
        if "fermi_level_eV" in source:
            row["fermi_level_eV"] = source["fermi_level_eV"]
        for axis in (*AXES, "iso"):
            row[f"conductivity_{axis}_S_m"] = source[f"conductivity_{axis}_S_m"]
            row[f"seebeck_{axis}_uV_K"] = source[f"seebeck_{axis}_uV_K"]
            row[f"kappa_e_{axis}_W_mK"] = source[f"kappa_e_{axis}_W_mK"]
            row[f"kappa_l_{axis}_W_mK"] = kl[axis]
        for axis in (*AXES, "iso"):
            row[f"zT_{axis}"] = _zt(
                row[f"conductivity_{axis}_S_m"], row[f"seebeck_{axis}_uV_K"], T,
                row[f"kappa_e_{axis}_W_mK"], kl[axis],
            )
        row["zT_mean"] = float(np.mean([row[f"zT_{a}"] for a in AXES]))
        rows.append(row)
    rows.sort(key=lambda r: (r["carrier"], r["concentration_cm3"], r["temperature_K"]))
    return rows, {"interpolated": sorted(interpolated), "outside": sorted(outside)}


def zt_value(row, direction="iso"):
    """One row's zT along ``direction`` (see :data:`DIRECTIONS`)."""
    if direction == "max":
        return max(row[f"zT_{a}"] for a in AXES)
    return row[f"zT_{direction}"]


def read_zt_csv(path):
    """A zt.csv (this module's, or any CSV with carrier, concentration_cm3,
    temperature_K and zT_<direction> columns) as a list of dicts."""
    return read_transport_csv(path)


def best_zt(rows, direction="iso"):
    """``{carrier: row}`` of the largest zT per carrier."""
    best = {}
    for row in rows:
        value = zt_value(row, direction)
        if math.isnan(value):
            continue
        carrier = row["carrier"]
        if carrier not in best or value > zt_value(best[carrier], direction):
            best[carrier] = row
    return best


def zt_collect(opt_path, mode="rta", quiet=False):
    """Write analysis/zt/zt.csv for one structure; returns the rows or None.

    ``mode`` picks the kappa_L treatment (rta, lbte or wigner), as exported
    from the phono3py menu.
    """
    say = (lambda *a, **k: None) if quiet else print
    transport = transport_csv_path(opt_path)
    kappa_path = kappa_csv_path(opt_path, mode)
    missing = []
    if not transport.is_file():
        missing.append(
            f"the AMSET transport results ({transport}; collect the production "
            "runs first)"
        )
    if not kappa_path.is_file():
        missing.append(
            f"the {p3.TRANSPORT_NAMES[mode]} lattice thermal conductivity "
            f"({kappa_path}; export it from the phono3py menu first)"
        )
    if missing:
        say("ERROR: zT needs " + " and ".join(missing) + ".")
        return None

    temperatures, kappa = read_kappa_csv(kappa_path)
    rows, report = combine(read_transport_csv(transport), temperatures, kappa)
    if report["outside"]:
        say(
            f"WARNING: {len(report['outside'])} AMSET temperature(s) "
            f"({_t_range(report['outside'])}) are outside the kappa_L grid "
            f"({temperatures[0]:g}-{temperatures[-1]:g} K) and are left out. "
            "Rerun phono3py over a wider temperature range to include them."
        )
    if report["interpolated"]:
        say(
            f"NOTE: kappa_L was interpolated linearly at "
            f"{len(report['interpolated'])} temperature(s) "
            f"({_t_range(report['interpolated'])}) between its grid points."
        )
    if not rows:
        say("ERROR: no AMSET temperature is inside the kappa_L grid - no zT written.")
        return None

    out = analysis_folder(opt_path)
    out.mkdir(parents=True, exist_ok=True)
    path = zt_csv_path(opt_path)
    fields = list(rows[0])
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    say(f"zT ({len(rows)} points, kappa_L from {p3.TRANSPORT_NAMES[mode]}) written to {path}")
    for carrier, row in best_zt(rows).items():
        say(
            f"  highest {amset_runs.CARRIER_NAMES[carrier]} zT (iso): "
            f"{row['zT_iso']:.3f} at {row['concentration_cm3']:.2e} cm^-3, "
            f"{row['temperature_K']:g} K"
        )
    return rows


def _t_range(values):
    return f"{values[0]:g} K" if len(values) == 1 else f"{values[0]:g}-{values[-1]:g} K"


# ---------------------------------------------------------------------------
# batch


def zt_ready(struct_dir, mode="rta"):
    """(opt_path, ready) for one structure: ready when both CSVs exist."""
    opt_path = find_opt_final(struct_dir)
    if not validate_opt_dir(opt_path):
        return opt_path, False
    return opt_path, (
        transport_csv_path(opt_path).is_file() and kappa_csv_path(opt_path, mode).is_file()
    )


def batch_zt_collect(parent_dir, mode="rta"):
    """Write zt.csv for every structure under ``parent_dir`` that has both the
    AMSET and the kappa_L results; returns ``{struct_dir: rows}``."""
    from gogophono.workflow import workflow

    done, skipped = {}, []
    for struct_dir in workflow._optimised_structure_dirs(parent_dir):
        opt_path, ready = zt_ready(struct_dir, mode)
        if not ready:
            skipped.append(struct_dir.name)
            continue
        print(f"\n=== {struct_dir.name}")
        rows = zt_collect(opt_path, mode)
        if rows:
            done[Path(struct_dir)] = rows
    if skipped:
        print(
            f"\nSkipped (no AMSET transport CSV or no {mode.upper()} kappa_L export "
            f"yet): {', '.join(skipped)}"
        )
    print(f"\nzT written for {len(done)} structure(s).")
    return done
