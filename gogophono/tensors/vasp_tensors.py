"""Read the dielectric, piezoelectric and elastic tensors VASP writes, by their
physical meaning rather than by any one program's label.

The same quantity goes by different names in VASP, vasprun.xml, pymatgen,
phonopy and AMSET - and in two places the names actively mislead. Everything
below was checked against the SrTiO3 reference run (3B_vasp_amset_stage) and the
pymatgen / AMSET sources, not taken from memory.

Dielectric tensor (dimensionless, units of epsilon_0)
-----------------------------------------------------

=====================  ==================================================  ===========================
meaning                VASP OUTCAR heading / vasprun.xml / pymatgen        AMSET setting
=====================  ==================================================  ===========================
epsilon_inf            "MACROSCOPIC STATIC DIELECTRIC TENSOR (including     high_frequency_dielectric
(electronic, ions      local field effects in DFT)" / <varray
clamped)               name="epsilon"> / Vasprun.epsilon_static,
                       Outcar.dielectric_tensor. Also line 1 of phonopy's
                       BORN file.
epsilon_ionic          "MACROSCOPIC STATIC DIELECTRIC TENSOR IONIC          (not a setting on its own)
(lattice part)         CONTRIBUTION" / <varray name="epsilon_ion"> /
                       Vasprun.epsilon_ionic,
                       Outcar.dielectric_ionic_tensor
epsilon_static         epsilon_inf + epsilon_ionic - VASP never prints the  static_dielectric
(total, ions relaxed)  sum
=====================  ==================================================  ===========================

TRAP 1: VASP's "MACROSCOPIC STATIC" heading, and pymatgen's ``epsilon_static``
named after it, are the ELECTRONIC response with the ions clamped. That is
AMSET's *high-frequency* dielectric, not its static one. (SrTiO3: 6.66.)

TRAP 2: AMSET's ``static_dielectric`` is the TOTAL, electronic plus ionic. The
manual workflow's extractor labelled the ionic part alone "Static Frequency" and
the sum "Static + High Frequency"; the sum is the one AMSET wants (SrTiO3:
6.66 + 345.29 = 351.95, as used in the reference settings.yaml).

The ionic part only exists when VASP also moved the ions: LEPSILON with
IBRION = 7/8 (DFPT), or IBRION = 5/6 (finite differences, the route for
LCALCEPS). A LEPSILON run at IBRION = -1 - which is enough for a BORN file -
gives epsilon_inf and the Born charges but NO epsilon_ionic, so it cannot supply
AMSET's static dielectric.

Elastic tensor (VASP: kBar; AMSET: GPa)
---------------------------------------

=================================  ==========================================
VASP OUTCAR heading (IBRION=6,     meaning
ISIF>=3)
=================================  ==========================================
"ELASTIC MODULI  (kBar)"           clamped-ion, unsymmetrised - not used
"SYMMETRIZED ELASTIC MODULI        clamped-ion (ions held at their strained
(kBar)"                            positions)
"ELASTIC MODULI CONTR FROM IONIC   correction from letting the ions relax
RELAXATION (kBar)"
"TOTAL ELASTIC MODULI (kBar)"      relaxed-ion = clamped + ionic. THIS is
                                   AMSET's ``elastic_constant`` (in GPa).
=================================  ==========================================

pymatgen's ``Outcar.read_elastic_tensor`` returns the TOTAL table exactly as
printed: still in kBar, still in VASP's column order. 1 kBar = 0.1 GPa.

Piezoelectric tensor (C/m^2)
----------------------------

"PIEZOELECTRIC TENSOR (including local field effects) for field in x, y, z
(C/m^2)" is the electronic part, "PIEZOELECTRIC TENSOR IONIC CONTR for field in
x, y, z (C/m^2)" the ionic part. AMSET's ``piezoelectric_constant`` is their
sum. (The "(e Angst)" tables are the same quantities in other units - ignored.)
It is identically zero for a centrosymmetric crystal; the setting is then
better left out, since a zero tensor gives AMSET a meaningless infinite PIE
mobility (1.7e47 in the reference run).

TRAP 3: Voigt order. VASP prints the six strain components as
XX YY ZZ XY YZ ZX. AMSET converts 6x6 / 3x6 settings with pymatgen's
``Tensor.from_voigt``, which assumes the STANDARD order xx yy zz yz xz xy. So
VASP's columns 4-6 (XY, YZ, ZX) must be reordered to (YZ, ZX, XY) - for the
elastic tensor in rows and columns, for the piezoelectric tensor in columns.
For cubic SrTiO3 the three shear entries are equal and the mistake is
invisible; for anything of lower symmetry it silently swaps shear constants.
"""

import re
from pathlib import Path

# VASP's six-component order is XX YY ZZ XY YZ ZX; standard Voigt (what
# pymatgen's Tensor.from_voigt and therefore AMSET read) is xx yy zz yz xz xy.
# Standard component i is VASP component VASP_TO_STANDARD_VOIGT[i]
# (ZX and XZ are the same symmetric component).
VASP_VOIGT_LABELS = ("XX", "YY", "ZZ", "XY", "YZ", "ZX")
STANDARD_VOIGT_LABELS = ("xx", "yy", "zz", "yz", "xz", "xy")
VASP_TO_STANDARD_VOIGT = (0, 1, 2, 4, 5, 3)

KBAR_TO_GPA = 0.1

# Below this (C/m^2) every piezoelectric component is treated as zero.
PIEZO_ZERO_TOL = 1e-4

_FLOAT = re.compile(r"-?\d+\.\d*(?:[Ee][+-]?\d+)?")

DIELECTRIC_HEADINGS = {
    "epsilon_inf": re.compile(
        r"MACROSCOPIC STATIC DIELECTRIC TENSOR \(including local field effects in DFT\)"
    ),
    "epsilon_ionic": re.compile(
        r"MACROSCOPIC STATIC DIELECTRIC TENSOR IONIC CONTRIBUTION"
    ),
}

PIEZO_HEADINGS = {
    "electronic": re.compile(
        r"PIEZOELECTRIC TENSOR(?: \(including local field effects\))?\s+"
        r"for field in x, y, z\s+\(C/m\^2\)"
    ),
    "ionic": re.compile(
        r"PIEZOELECTRIC TENSOR IONIC CONTR\s+for field in x, y, z\s+\(C/m\^2\)"
    ),
}

ELASTIC_HEADINGS = {
    "clamped_ion": re.compile(r"^\s*SYMMETRIZED ELASTIC MODULI \(kBar\)"),
    "ionic_relaxation": re.compile(
        r"^\s*ELASTIC MODULI CONTR FROM IONIC RELAXATION \(kBar\)"
    ),
    "total": re.compile(r"^\s*TOTAL ELASTIC MODULI \(kBar\)"),
}


def _read_lines(outcar_path):
    with open(outcar_path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.readlines()


def _last_table(lines, heading, n_rows, n_cols, max_scan=12):
    """The numbers under the LAST line matching ``heading``, or None.

    The last occurrence is the converged one: VASP prints some of these tables
    more than once during a DFPT run. Rows are read as the floats on each
    following line, so labels (XX, x) and dashed rules are skipped and numbers
    printed without a separating space are still split correctly.
    """
    start = None
    for i, line in enumerate(lines):
        if heading.search(line):
            start = i
    if start is None:
        return None

    rows = []
    for line in lines[start + 1 : start + 1 + max_scan]:
        if "Direction" in line:
            continue
        values = [float(v) for v in _FLOAT.findall(line)]
        if len(values) == n_cols:
            rows.append(values)
            if len(rows) == n_rows:
                return rows
        elif rows:
            # a numeric block has started and this line breaks it
            break
    return None


def vasp_to_standard_voigt_6x6(matrix):
    """Reorder a 6x6 VASP-order table (rows and columns) to standard Voigt."""
    order = VASP_TO_STANDARD_VOIGT
    return [[matrix[order[i]][order[j]] for j in range(6)] for i in range(6)]


def vasp_to_standard_voigt_3x6(matrix):
    """Reorder the columns of a 3x6 VASP-order table to standard Voigt."""
    order = VASP_TO_STANDARD_VOIGT
    return [[row[order[j]] for j in range(6)] for row in matrix]


def _add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def read_dielectric(outcar_path):
    """Dielectric and piezoelectric tensors from a LEPSILON/LCALCEPS OUTCAR.

    Returns a dict with (any may be None when VASP did not compute it):

        epsilon_inf      3x3, electronic / clamped-ion
        epsilon_ionic    3x3, lattice contribution (needs IBRION 5-8)
        epsilon_static   3x3, epsilon_inf + epsilon_ionic
        piezo            3x6 C/m^2, electronic + ionic, STANDARD Voigt order
        piezo_is_zero    True when every piezo component is below PIEZO_ZERO_TOL
        piezo_clamped_only  True when only a nonzero electronic piezo table was
                         found; ``piezo`` is then None rather than incomplete

    None for the whole result when the file cannot be read.
    """
    try:
        lines = _read_lines(outcar_path)
    except OSError:
        return None

    eps_inf = _last_table(lines, DIELECTRIC_HEADINGS["epsilon_inf"], 3, 3)
    eps_ion = _last_table(lines, DIELECTRIC_HEADINGS["epsilon_ionic"], 3, 3)
    eps_static = _add(eps_inf, eps_ion) if eps_inf and eps_ion else None

    piezo_el = _last_table(lines, PIEZO_HEADINGS["electronic"], 3, 6)
    piezo_ion = _last_table(lines, PIEZO_HEADINGS["ionic"], 3, 6)
    piezo = None
    piezo_clamped_only = False
    if piezo_el and piezo_ion:
        piezo = vasp_to_standard_voigt_3x6(_add(piezo_el, piezo_ion))
    elif piezo_el:
        # no ionic table (the ions were not moved, e.g. IBRION -1, or the run
        # printed no internal-strain tensor). A zero electronic part means a centrosymmetric
        # crystal, where the total is zero by symmetry too; otherwise the
        # clamped-ion part alone is NOT the relaxed-ion tensor AMSET wants -
        # the ionic term often dominates - so it is withheld, not passed on.
        if all(abs(v) < PIEZO_ZERO_TOL for row in piezo_el for v in row):
            piezo = vasp_to_standard_voigt_3x6(piezo_el)
        else:
            piezo_clamped_only = True
    piezo_is_zero = piezo is not None and all(
        abs(v) < PIEZO_ZERO_TOL for row in piezo for v in row
    )

    return {
        "epsilon_inf": eps_inf,
        "epsilon_ionic": eps_ion,
        "epsilon_static": eps_static,
        "piezo": piezo,
        "piezo_is_zero": piezo_is_zero,
        "piezo_clamped_only": piezo_clamped_only,
    }


def read_elastic(outcar_path):
    """Elastic tensors from an IBRION=6, ISIF>=3 OUTCAR, in GPa, standard Voigt.

    Returns ``{"clamped_ion", "ionic_relaxation", "total"}`` (6x6 each, any None
    when absent). ``total`` is the relaxed-ion tensor AMSET wants. None for the
    whole result when the file cannot be read.
    """
    try:
        lines = _read_lines(outcar_path)
    except OSError:
        return None

    result = {}
    for key, heading in ELASTIC_HEADINGS.items():
        table = _last_table(lines, heading, 6, 6)
        result[key] = (
            None
            if table is None
            else vasp_to_standard_voigt_6x6(
                [[v * KBAR_TO_GPA for v in row] for row in table]
            )
        )
    return result


def amset_material_settings(dielectric, elastic):
    """The AMSET material-parameter settings these tensors provide.

    Maps by meaning (see the module docstring), so the result can be written
    into settings.yaml as it stands:

        high_frequency_dielectric  <- epsilon_inf
        static_dielectric          <- epsilon_inf + epsilon_ionic
        elastic_constant           <- TOTAL (relaxed-ion) elastic tensor, GPa
        piezoelectric_constant     <- electronic + ionic, omitted when zero

    A setting whose source was not computed is left out rather than guessed,
    and the reason is listed in the returned ``missing`` dict, so the caller can
    report why a scattering mechanism will be off. Returns
    ``(settings, missing)``.
    """
    settings, missing = {}, {}
    dielectric = dielectric or {}
    elastic = elastic or {}

    if dielectric.get("epsilon_inf"):
        settings["high_frequency_dielectric"] = dielectric["epsilon_inf"]
    else:
        missing["high_frequency_dielectric"] = (
            "no electronic dielectric tensor - LEPSILON (or LCALCEPS) was not set"
        )

    if dielectric.get("epsilon_static"):
        settings["static_dielectric"] = dielectric["epsilon_static"]
    else:
        missing["static_dielectric"] = (
            "no ionic contribution - the dielectric run needs IBRION = 7/8 "
            "(DFPT) or 5/6 (finite differences), not IBRION = -1"
        )

    if elastic.get("total"):
        settings["elastic_constant"] = elastic["total"]
    else:
        missing["elastic_constant"] = (
            "no TOTAL ELASTIC MODULI - the elastic run needs IBRION = 6, ISIF >= 3"
        )

    piezo = dielectric.get("piezo")
    if piezo and not dielectric.get("piezo_is_zero"):
        settings["piezoelectric_constant"] = piezo
    elif piezo:
        missing["piezoelectric_constant"] = (
            "zero (centrosymmetric) - omitted so AMSET does not add a "
            "meaningless PIE term"
        )
    elif dielectric.get("piezo_clamped_only"):
        missing["piezoelectric_constant"] = (
            "only the clamped-ion (electronic) part was computed - the OUTCAR "
            "has no 'PIEZOELECTRIC TENSOR IONIC CONTR' table; the ionic part "
            "needs the ions moved (IBRION 6-8; ISIF = 3 at IBRION 8)"
        )
    else:
        missing["piezoelectric_constant"] = "no piezoelectric tensor in the OUTCAR"

    return settings, missing
