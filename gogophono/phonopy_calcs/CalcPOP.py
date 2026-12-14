# CalcPOP.py

"""Effective polar optical phonon (POP) frequency from a phonopy Gamma-point calc.

AMSET describes polar optical scattering with a single effective phonon frequency
(its ``pop_frequency`` setting, in THz). It is a weighted average of the
Gamma-point mode frequencies, the weight measuring how strongly each mode couples
to the electric field. Both weightings below are built from the same quantity, the
mode dipole vector

    V_v = \\sum_k (Z*)_k . e_kv / \\sqrt(m_k)

i.e. the Born effective charge of each atom contracted with its eigendisplacement,
summed over the atoms of the cell:

    "ir"     w_v = |V_v|^2 - the mode's IR intensity, so the average is weighted by
             IR activity.

    "amset"  w_v = < |q . V_v| >_sphere / \\sqrt(w_qv) - the weighting used by
             AMSET's phonon_frequency.py tool. AMSET evaluates the spherical
             average by Lebedev quadrature over a sphere of radius 0.01, reading
             the quadrature points from a data file shipped with pymatgen. That is
             not needed: the average of |q . V| over a sphere of radius r is
             r|V| / 2 for any V, so w_v = |V_v| / (2 \\sqrt(w_qv)) gives the same
             number with no quadrature and no pymatgen data (r is a common factor
             and cancels in the normalised average).

    "amset_lebedev"  the same weighting with the spherical average done exactly
             as AMSET's tool does it: Lebedev quadrature over pymatgen's
             quad_data.json (974 fixed directions and weights, shipped with
             pymatgen; no calculation produces it). The closed form above is the
             exact average and this is its approximation - per mode the grid is
             off by -0.18% to +0.05% depending on the dipole's direction - so it
             is reported only to compare with AMSET's tool digit for digit. It
             costs milliseconds; None if pymatgen's data file cannot be found.

The POP frequency is then w_po = \\sum_v w_qv * w_v / \\sum_v w_v.

"amset" is method 2 of the original CalcPOP.py script (in the SrTiO3 example's
phonopy folder) with the quadrature replaced by its exact value, and
"amset_lebedev" is that method 2 unchanged; "ir" is its method 1. Its method 3,
a scipy integration over the sphere, gives the same average as the closed form
and is not repeated. On the SrTiO3 example the closed form gives 4.8307 THz and
the quadrature 4.8308 THz (the reference value is 4.83 THz).

Reading the modes (mesh.yaml) and the Born charges (BORN, whose entries are
symmetry-expanded onto the atoms of the cell) is done with Phonopy-Spectroscopy,
which gogophono fetches and puts on the import path itself (see
:mod:`gogophono.tools.spectroscopy_lib`). It is imported lazily, so the rest of
the package works without it.

Standalone use, from a phonopy folder holding mesh.yaml and BORN::

    python CalcPOP.py
"""

import importlib.util
import json

import numpy as np

from pathlib import Path
from types import SimpleNamespace

# phonopy reports imaginary modes as negative frequencies. Modes at or below this
# (THz) are the three acoustic branches - and any imaginary modes, which mean the
# structure is not at a minimum - so they are left out of the averages: they carry
# no dipole, and the AMSET weighting divides by sqrt(w_qv).
FREQ_TOLERANCE = 1e-8
# below this (THz, negative) a mode is reported as imaginary. The acoustic
# modes at Gamma come out a hair either side of zero (SrTiO3: -1e-6 THz), which
# is numerical noise, not an instability; the same threshold as the phonon
# stability check (phonopy_process.IMAGINARY_TOL_THZ)
IMAGINARY_TOLERANCE = 0.05
# radius of the sphere of q directions AMSET averages over; a common factor of
# every weight, so it cancels in the POP frequency, kept to mirror AMSET
QUAD_RADIUS = 0.01


def lebedev_quadrature():
    """pymatgen's Lebedev rule: (points (n, 3) unit vectors, weights (n,)).

    The rule AMSET's phonon_frequency.py tool averages over, read straight from
    pymatgen's quad_data.json (located without importing pymatgen, which is
    slow). Returns None if pymatgen or the file is not there.
    """
    try:
        spec = importlib.util.find_spec("pymatgen")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        path = Path(root) / "core" / "quad_data.json"
        if not path.is_file():
            continue
        try:
            with open(path) as quad_file:
                data = json.load(quad_file)
            points = np.array(data["points"]["data"], dtype=float)
            weights = np.array(data["weights"]["data"], dtype=float)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(weights):
            return None
        return points, weights
    return None


def _lebedev_average(dipole, quad):
    """< |q . V| > over the sphere of radius QUAD_RADIUS, by the given rule."""
    points, weights = quad
    return float(np.sum(weights * np.abs((QUAD_RADIUS * points) @ dipole)))


def _spectroscopy():
    """The Phonopy-Spectroscopy routines used here, imported lazily.

    Puts gogophono's clone on the import path first. Raises ImportError with
    the way to set it up if the package is not available.
    """
    from gogophono.tools import spectroscopy_lib

    spectroscopy_lib.activate()
    try:
        from spectroscopy.interfaces.phonopy_interface import (
            read_mesh_yaml,
            read_born,
        )
        from spectroscopy.ir import calculate_ir_intensity
        from spectroscopy.utilities import eigenvectors_to_eigendisplacements
    except ImportError as exc:
        raise ImportError(
            "Phonopy-Spectroscopy is needed to read the phonon modes and Born "
            "charges for the POP frequency, and it is not set up. "
            + spectroscopy_lib.HOW_TO_SET_UP
        ) from exc

    return SimpleNamespace(
        read_mesh_yaml=read_mesh_yaml,
        read_born=read_born,
        calculate_ir_intensity=calculate_ir_intensity,
        eigenvectors_to_eigendisplacements=eigenvectors_to_eigendisplacements,
    )


def read_gamma_modes(mesh_yaml="mesh.yaml", born_file="BORN"):
    """Gamma-point frequencies (THz), eigendisplacements and Born charges.

    ``mesh_yaml`` must have been written with eigenvectors (``--eigvecs``), and
    ``born_file`` is a phonopy BORN file for the same cell.
    """
    spec = _spectroscopy()

    (freqs, evecs), structure, masses = spec.read_mesh_yaml(str(mesh_yaml))
    born_chgs = spec.read_born(structure, str(born_file))
    edisps = spec.eigenvectors_to_eigendisplacements(evecs, masses)

    return np.asarray(freqs), edisps, born_chgs


def mode_dipole(edisp, born_chgs):
    """Mode dipole vector V = sum_k (Z*)_k . x_k over the atoms of the cell."""
    return np.sum([np.dot(z, x) for z, x in zip(born_chgs, edisp)], axis=0)


def _weighted_frequency(freqs, weights):
    """Weighted average of the frequencies, or None if every weight is zero."""
    total = np.sum(weights)
    if not total > 0.0:
        return None
    return float(np.sum(np.multiply(freqs, weights)) / total)


def calculate_pop_frequencies(mesh_yaml="mesh.yaml", born_file="BORN"):
    """POP frequency (THz) from both weightings; see the module docstring.

    Returns ``{"amset": w_po, "amset_lebedev": w_po, "ir": w_po}`` - "amset" is
    AMSET's weighting with the spherical average done exactly, and is the value
    to feed to its ``pop_frequency`` setting; "amset_lebedev" is the same by
    AMSET's own quadrature, for comparison. A value is None if that weighting
    has no IR/dipole-active mode to average over ("amset_lebedev" also if
    pymatgen's quadrature data is not found). Returns None if there are no
    optical modes at all.
    """
    spec = _spectroscopy()
    freqs, edisps, born_chgs = read_gamma_modes(mesh_yaml, born_file)

    n_imaginary = int(np.sum(freqs < -IMAGINARY_TOLERANCE))
    if n_imaginary:
        print(
            f"WARNING: {n_imaginary} imaginary mode(s) at Gamma - the structure "
            "is not at a minimum. They are excluded from the POP average, but "
            "the frequencies should not be trusted until this is resolved."
        )

    optical = [i for i, freq in enumerate(freqs) if freq > FREQ_TOLERANCE]
    if not optical:
        print("ERROR: no optical modes at Gamma; cannot compute a POP frequency.")
        return None

    opt_freqs = freqs[optical]
    dipoles = [mode_dipole(edisps[i], born_chgs) for i in optical]

    # IR activity: the mode's IR intensity, |V|^2
    ir_weights = [
        spec.calculate_ir_intensity(edisps[i], born_chgs) for i in optical
    ]

    # AMSET: the spherical average of the dipole change, |V| / 2, over sqrt(w_qv)
    amset_weights = [
        np.linalg.norm(dipole) / (2.0 * np.sqrt(freq))
        for dipole, freq in zip(dipoles, opt_freqs)
    ]

    # AMSET's tool, literally: the same average by Lebedev quadrature
    quad = lebedev_quadrature()
    amset_lebedev = None
    if quad is not None:
        lebedev_weights = [
            _lebedev_average(dipole, quad) / np.sqrt(freq)
            for dipole, freq in zip(dipoles, opt_freqs)
        ]
        amset_lebedev = _weighted_frequency(opt_freqs, lebedev_weights)

    return {
        "amset": _weighted_frequency(opt_freqs, amset_weights),
        "amset_lebedev": amset_lebedev,
        "ir": _weighted_frequency(opt_freqs, ir_weights),
    }


if __name__ == "__main__":
    results = calculate_pop_frequencies(r"mesh.yaml", r"BORN")

    if results is not None:
        for method, label in (
            ("amset", "* AMSET"),
            ("amset_lebedev", "  AMSET (Lebedev quadrature)"),
            ("ir", "  IR-weighted"),
        ):
            w_po = results[method]
            if w_po is None:
                print(f"{label}: w_po = n/a (no dipole-active modes)")
            else:
                print(f"{label}: w_po = {w_po:.2f} THz")
