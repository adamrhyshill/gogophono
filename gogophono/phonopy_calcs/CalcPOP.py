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

The POP frequency is then w_po = \\sum_v w_qv * w_v / \\sum_v w_v.

Reading the modes (mesh.yaml) and the Born charges (BORN, whose entries are
symmetry-expanded onto the atoms of the cell) is done with phonopy-spectroscopy,
which is imported lazily so the rest of the package works without it.

Standalone use, from a phonopy folder holding mesh.yaml and BORN::

    python CalcPOP.py
"""

import numpy as np

from types import SimpleNamespace

# phonopy reports imaginary modes as negative frequencies. Modes at or below this
# (THz) are the three acoustic branches - and any imaginary modes, which mean the
# structure is not at a minimum - so they are left out of the averages: they carry
# no dipole, and the AMSET weighting divides by sqrt(w_qv).
FREQ_TOLERANCE = 1e-8

_SPECTROSCOPY_HINT = (
    "the phonopy-spectroscopy package ('spectroscopy') is required to read the "
    "phonon modes and Born charges for the POP frequency. Install it from "
    "https://github.com/JMSkelton/Phonopy-Spectroscopy."
)


def _spectroscopy():
    """The phonopy-spectroscopy routines used here, imported lazily.

    Raises ImportError with an install hint if the package is not available.
    """
    try:
        from spectroscopy.interfaces.phonopy_interface import (
            read_mesh_yaml,
            read_born,
        )
        from spectroscopy.ir import calculate_ir_intensity
        from spectroscopy.utilities import eigenvectors_to_eigendisplacements
    except ImportError as exc:
        raise ImportError(_SPECTROSCOPY_HINT) from exc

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

    Returns ``{"amset": w_po, "ir": w_po}`` - "amset" reproduces AMSET's own
    procedure and is the value to feed to its ``pop_frequency`` setting. A value
    is None if that weighting has no IR/dipole-active mode to average over.
    Returns None if there are no optical modes at all.
    """
    spec = _spectroscopy()
    freqs, edisps, born_chgs = read_gamma_modes(mesh_yaml, born_file)

    n_imaginary = int(np.sum(freqs < -FREQ_TOLERANCE))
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

    return {
        "amset": _weighted_frequency(opt_freqs, amset_weights),
        "ir": _weighted_frequency(opt_freqs, ir_weights),
    }


if __name__ == "__main__":
    results = calculate_pop_frequencies(r"mesh.yaml", r"BORN")

    if results is not None:
        for method, label in (("amset", "* AMSET"), ("ir", "  IR-weighted")):
            w_po = results[method]
            if w_po is None:
                print(f"{label}: w_po = n/a (no dipole-active modes)")
            else:
                print(f"{label}: w_po = {w_po:.2f} THz")
