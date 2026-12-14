# The effective polar optical phonon frequency for AMSET, in closed form

AMSET models polar optical phonon (POP) scattering with a single effective
frequency, its `pop_frequency` setting. AMSET's helper tool gets that frequency
as a weighted average over the Γ-point phonon modes, and each weight contains an
average over directions on a sphere, which the tool computes numerically. This
guide shows that the spherical average has an exact value. The POP frequency
then reduces to one line:

$$
\omega_{\text{po}} \;=\; \frac{\sum_\nu \sqrt{\omega_\nu}\;|\mathbf{V}_\nu|}{\sum_\nu |\mathbf{V}_\nu| \,/\, \sqrt{\omega_\nu}}
$$

where $\omega_\nu$ are the optical mode frequencies at Γ and $\mathbf{V}_\nu$ is
each mode's dipole (defined below). The closed form needs no quadrature data,
it is exact, and it gives the same answer however a phonon code happens to
represent degenerate modes. For SrTiO<sub>3</sub> it gives 4.8307 THz, against
4.8308 THz from the numerical average.

The sections below give the derivation, how it compares with the numerical
version, and a short, self-contained Python script.

## Contents

1. [Inputs](#1-inputs)
2. [The mode dipole](#2-the-mode-dipole)
3. [AMSET's weighting](#3-amsets-weighting)
4. [The spherical average in closed form](#4-the-spherical-average-in-closed-form)
5. [The result](#5-the-result)
6. [Which modes to include](#6-which-modes-to-include)
7. [Closed form against quadrature](#7-closed-form-against-quadrature)
8. [Sensitivity to the phonon calculation](#8-sensitivity-to-the-phonon-calculation)
9. [Code](#9-code)
10. [Checking the identity yourself](#10-checking-the-identity-yourself)
11. [References](#references)

## 1. Inputs

All quantities are for the primitive cell at the Γ point.

| Symbol | Meaning | Source |
|---|---|---|
| $\omega_\nu$ | frequency of mode $\nu$ (THz) | phonopy, from `FORCE_SETS` |
| $\mathbf{e}_{k\nu}$ | 3-component part of mode $\nu$'s eigenvector on atom $k$ (normalised over all atoms) | phonopy |
| $m_k$ | mass of atom $k$ (amu) | phonopy |
| $Z^*_k$ | Born effective charge tensor of atom $k$ (3×3, units of $e$) | DFPT (`LEPSILON`), phonopy's `BORN` file |

The units cancel in the final average, so any consistent set works.

## 2. The mode dipole

Moving the atoms along mode $\nu$ displaces atom $k$ by the eigendisplacement

$$
\mathbf{x}_{k\nu} = \frac{\mathbf{e}_{k\nu}}{\sqrt{m_k}} ,
$$

and the change in the cell's dipole moment that this produces is

$$
\mathbf{V}_\nu \;=\; \sum_k Z^*_k \,\mathbf{x}_{k\nu}
\;=\; \sum_k \frac{Z^*_k \,\mathbf{e}_{k\nu}}{\sqrt{m_k}} .
$$

$\mathbf{V}_\nu$ measures how strongly mode $\nu$ couples to an electric field.
Its squared length, $|\mathbf{V}_\nu|^2$, is the mode's infrared intensity.

## 3. AMSET's weighting

AMSET's `phonon_frequency.py` tool weights each mode by

$$
w_\nu \;=\; \frac{\big\langle\, |\mathbf{q}\cdot\mathbf{V}_\nu| \,\big\rangle_{|\mathbf{q}| = r}}{\sqrt{\omega_\nu}} ,
$$

where $\langle\cdot\rangle_{|\mathbf{q}|=r}$ is the average over all directions
of a wavevector $\mathbf{q}$ on a sphere of radius $r$. The tool uses
$r = 0.01$. The numerator is the coupling of the mode's dipole to a phonon of
wavevector $\mathbf{q}$, averaged over directions. The $1/\sqrt{\omega_\nu}$
follows the mode's zero-point amplitude, which scales as $1/\sqrt{\omega}$.

The POP frequency is the weighted mean

$$
\omega_{\text{po}} = \frac{\sum_\nu \omega_\nu\, w_\nu}{\sum_\nu w_\nu} .
$$

The tool evaluates the spherical average by Lebedev quadrature [3]: a fixed set
of 974 directions and weights, read from `quad_data.json` in pymatgen. No
calculation produces this file. It is the same table for every material.

## 4. The spherical average in closed form

The average of $|\mathbf{q}\cdot\mathbf{V}|$ over a sphere depends only on the
length of $\mathbf{V}$, not on its direction. So we can choose the polar axis
along $\mathbf{V}$, which makes
$\mathbf{q}\cdot\mathbf{V} = r\,|\mathbf{V}|\cos\theta$. Averaging over the
sphere (solid angle $4\pi$):

$$
\big\langle |\mathbf{q}\cdot\mathbf{V}| \big\rangle
= \frac{1}{4\pi}\int_0^{2\pi}\!\!\int_0^{\pi} r\,|\mathbf{V}|\,|\cos\theta|\,\sin\theta \,d\theta\, d\phi
= \frac{r\,|\mathbf{V}|}{2}\int_{-1}^{1} |u|\,du
= \frac{r\,|\mathbf{V}|}{2} ,
$$

using $u = \cos\theta$ and $\int_{-1}^{1}|u|\,du = 1$. In words: the average
of $|\cos\theta|$ over a sphere is exactly ½.

At Γ the eigenvectors are real apart from an overall phase per mode. That phase
changes neither $|\mathbf{q}\cdot\mathbf{V}|$ nor $|\mathbf{V}|$, so the result
holds as written when the phonon code returns complex eigenvectors.

## 5. The result

Substituting gives $w_\nu = r\,|\mathbf{V}_\nu| / (2\sqrt{\omega_\nu})$. The
factor $r/2$ is common to every weight and cancels in the weighted mean,
leaving

$$
\boxed{\;
\omega_{\text{po}} \;=\; \frac{\sum_\nu \sqrt{\omega_\nu}\;|\mathbf{V}_\nu|}{\sum_\nu |\mathbf{V}_\nu|\,/\,\sqrt{\omega_\nu}}
\;}
$$

with the sums over the optical modes. Everything in it comes from the mode
frequencies, the eigenvectors, the masses and the Born charges.

For comparison, an IR-weighted average uses $w_\nu = |\mathbf{V}_\nu|^2$
instead. It gives a different number (SrTiO<sub>3</sub>: 6.24 THz) and is not
what AMSET's tool computes.

## 6. Which modes to include

- **Acoustic modes** have $\omega \approx 0$ at Γ and, by the acoustic sum rule
  ($\sum_k Z^*_k = 0$), no dipole. They are left out (ω ≤ 10⁻⁸ THz) to avoid
  dividing by $\sqrt{\omega}$ near zero. Numerically they come out a hair
  either side of zero (SrTiO<sub>3</sub>: about 10⁻⁷ THz), which is noise, not
  an instability.
- **Imaginary modes** (reported as negative frequencies) mean the structure is
  not at a minimum. They are left out of the average, but their presence is a
  warning that the frequencies should not be trusted. Flag them below a
  tolerance such as −0.05 THz, so the acoustic noise does not trigger it.
- **Frequencies at Γ are the TO frequencies.** At exactly $\mathbf{q} = 0$
  phonopy applies no non-analytic (LO–TO) correction, because the correction
  depends on the direction of approach. These are the same Γ-point modes that
  AMSET's tool reads.

## 7. Closed form against quadrature

**Accuracy.** The quadrature is an approximation to the exact average.
Compared with the exact value over 200,000 random directions of
$\mathbf{V}$, the 974-point rule gives a per-mode weight between −0.18 % and
+0.05 % of the exact one, depending on where the dipole points relative to the
grid. The spread is $\Delta \approx 2.3\times10^{-3}$.

**Bound on the POP frequency.** If every weight carries a relative error
$\varepsilon_\nu$ within a band of width $\Delta$, then to first order

$$
\delta\omega_{\text{po}} = \frac{\sum_\nu w_\nu\,(\varepsilon_\nu - \bar\varepsilon)\,(\omega_\nu - \omega_{\text{po}})}{\sum_\nu w_\nu} ,
\qquad
|\delta\omega_{\text{po}}| \;\le\; \frac{\Delta}{2}\cdot\frac{\omega_{\max}-\omega_{\min}}{2}
\;\approx\; 6\times10^{-4}\,(\omega_{\max}-\omega_{\min}) .
$$

Here $\bar\varepsilon$ is the middle of the band; subtracting it changes
nothing, because $\sum_\nu w_\nu(\omega_\nu - \omega_{\text{po}}) = 0$. The
mean distance of the frequencies from their own weighted mean is at most half
their range. So the quadrature can move the POP frequency by at most about
0.06 % of the spread of optical frequencies. For modes spanning 20 THz that is
0.01 THz at worst; in practice it is much less.

**Degenerate modes.** When modes share a frequency by symmetry (the triply
degenerate modes of a cubic crystal, or doubly degenerate E modes), any
orthonormal combination of them is an equally valid set of eigenvectors. Which
combination the code returns is arbitrary and can change from run to run.
Within such a set, $|\mathbf{V}_\nu|$ is the same for every choice. The map
from the degenerate subspace to the dipole commutes with the symmetry
operations, so by Schur's lemma it is a multiple of an isometry. The *direction*
of each $\mathbf{V}_\nu$ rotates with the choice. The exact formula depends
only on $|\mathbf{V}_\nu|$, so it is unaffected. The quadrature's small error
depends on direction, so its value is not.

For SrTiO<sub>3</sub> (three triply degenerate polar modes), two runs of the
same phonon calculation returned identical frequencies and dipole lengths but
different dipole directions:

| Run | Closed form (THz) | Lebedev quadrature (THz) |
|---|---|---|
| Example `mesh.yaml` | 4.8307 | 4.8308 |
| Fresh `phonopy-load` run | 4.8307 | 4.8303 |

So the closed form is also the reproducible choice. (The exception is an
*accidental* degeneracy, where modes of different symmetry happen to share a
frequency. Then $|\mathbf{V}_\nu|$ does depend on the basis and neither method
is well defined. This is rare, and splitting the modes slightly, for example
with a tighter calculation, resolves it.)

**Cost.** Both are negligible next to the phonon calculation: milliseconds for
hundreds of modes. The closed form needs no data file.

## 8. Sensitivity to the phonon calculation

The differences above are far smaller than those coming from the phonons
themselves. For example, the same SrTiO<sub>3</sub> `FORCE_SETS` gives:

| How the force constants are symmetrised | Lowest polar mode (THz) | $\omega_{\text{po}}$ (THz) |
|---|---|---|
| symfc projector (the `phonopy-load` command line) | 2.0497 | 4.8307 |
| phonopy Python API default (`phonopy.load`) | 2.0358 | 4.8149 |

That 0.016 THz shift is about 30 times the quadrature's. Soft polar modes are
the most sensitive, and they carry a large weight ($1/\sqrt{\omega}$). So:

- compute the modes the same way for every material you compare, and
- converge what the soft modes depend on: supercell size, k-points and
  structural relaxation.

The script below symmetrises with the symfc projector, so it matches the
command line.

## 9. Code

The script needs numpy and phonopy. The `symfc` package is only needed to
match the `phonopy-load` command line, and the script falls back without it.
Tested with phonopy 4.9. Run it in a phonopy folder holding
`phonopy_disp.yaml`, `FORCE_SETS` and `BORN`:

```
python pop_frequency.py
```

The two functions at the top are the method itself, using numpy only. The
`__main__` block reads the inputs with phonopy, and can be swapped for any
other source of Γ-point modes and Born charges.

```python
"""Effective polar optical phonon (POP) frequency for AMSET, in closed form.

    w_po = sum_v sqrt(w_v) |V_v|  /  sum_v |V_v| / sqrt(w_v)
    V_v  = sum_k Z*_k . e_kv / sqrt(m_k)

over the optical Gamma-point modes. Run in a phonopy folder holding
phonopy_disp.yaml, FORCE_SETS and BORN.
"""

import numpy as np


def mode_dipoles(eigenvectors, masses, born_charges):
    """Mode dipole V_v = sum_k Z*_k . e_kv / sqrt(m_k) for every mode v.

    eigenvectors  (3N, 3N) array, column v is mode v (phonopy's layout:
                  x, y, z of atom 1, then atom 2, ...)
    masses        (N,) atomic masses (amu)
    born_charges  (N, 3, 3) Born effective charge tensors (e)

    Returns a (3N, 3) array, one row per mode.
    """
    n_atoms = len(masses)
    # (modes, atoms, 3): each mode's eigenvector, split per atom
    e = np.asarray(eigenvectors).T.reshape(3 * n_atoms, n_atoms, 3)
    # eigendisplacements x_kv = e_kv / sqrt(m_k)
    x = e / np.sqrt(np.asarray(masses, dtype=float))[None, :, None]
    # V_v = sum_k Z*_k . x_kv
    return np.einsum("kij,vkj->vi", np.asarray(born_charges, dtype=float), x)


def pop_frequency(frequencies, eigenvectors, masses, born_charges, cutoff=1e-8):
    """AMSET's effective POP frequency, in the units of ``frequencies``.

    Only optical modes (frequency > cutoff) are included; acoustic and
    imaginary modes are left out. Returns None if no mode carries a dipole.
    """
    freqs = np.asarray(frequencies, dtype=float)
    dipoles = np.linalg.norm(
        mode_dipoles(eigenvectors, masses, born_charges), axis=1
    )
    optical = freqs > cutoff
    # AMSET's weight <|q.V|> / sqrt(w), with <|q.V|> = r|V|/2 (r/2 cancels)
    weights = dipoles[optical] / np.sqrt(freqs[optical])
    if not weights.sum() > 0.0:
        return None
    return float(np.sum(freqs[optical] * weights) / weights.sum())


def gamma_modes(phonopy_yaml="phonopy_disp.yaml", force_sets="FORCE_SETS",
                born="BORN"):
    """Gamma-point frequencies (THz), eigenvectors, masses and Born charges."""
    import phonopy

    ph = phonopy.load(phonopy_yaml, force_sets_filename=force_sets,
                      born_filename=born, symmetrize_fc=False)
    try:
        # what the phonopy-load command line does (needs symfc)
        ph.symmetrize_force_constants(use_symfc_projector=True)
    except Exception:
        ph.symmetrize_force_constants()
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    qpoints = ph.qpoints
    if hasattr(qpoints, "frequencies"):
        freqs, evecs = qpoints.frequencies[0], qpoints.eigenvectors[0]
    else:  # older phonopy
        result = ph.get_qpoints_dict()
        freqs, evecs = result["frequencies"][0], result["eigenvectors"][0]
    # one Born tensor per primitive-cell atom, symmetry-expanded by phonopy
    return freqs, evecs, ph.primitive.masses, ph.nac_params["born"]


if __name__ == "__main__":
    freqs, evecs, masses, born = gamma_modes()

    n_imaginary = int(np.sum(freqs < -0.05))
    if n_imaginary:
        print(f"WARNING: {n_imaginary} imaginary mode(s) at Gamma - the "
              "structure is not at a minimum; they are left out.")

    w_po = pop_frequency(freqs, evecs, masses, born)
    if w_po is None:
        print("No polar optical modes: there is no POP frequency.")
    else:
        print(f"POP frequency: {w_po:.4f} THz  (AMSET setting: pop_frequency)")
```

On the SrTiO<sub>3</sub> example this prints `POP frequency: 4.8307 THz`.
Put the value in AMSET's settings as `pop_frequency`, in THz.

## 10. Checking the identity yourself

A few lines check numerically that the average of $|\mathbf{q}\cdot\mathbf{V}|$
over a sphere is $r|\mathbf{V}|/2$ for an arbitrary $\mathbf{V}$, and, if
pymatgen is installed, how close the 974-point Lebedev rule gets:

```python
import json
from pathlib import Path

import numpy as np

r = 0.01
V = np.array([1.0, -2.0, 0.5])
exact = r * np.linalg.norm(V) / 2

# many random directions, uniform on the sphere
rng = np.random.default_rng(0)
q = rng.normal(size=(2_000_000, 3))
q *= r / np.linalg.norm(q, axis=1, keepdims=True)
print("random directions / exact:", np.mean(np.abs(q @ V)) / exact)

# the Lebedev rule AMSET's tool uses (ships with pymatgen)
try:
    import pymatgen.core
    path = Path(pymatgen.core.__file__).parent / "quad_data.json"
    data = json.loads(path.read_text())
    points = r * np.array(data["points"]["data"])
    weights = np.array(data["weights"]["data"])
    print("Lebedev / exact:          ", np.sum(weights * np.abs(points @ V)) / exact)
except ImportError:
    pass
```

Both ratios come out within a fraction of a percent of 1. The random-direction
estimate converges to exactly 1 as the number of directions grows; the Lebedev
rule stays a little off, by an amount that depends on the direction of
$\mathbf{V}$.

## References

1. A. M. Ganose, J. Park, A. Faghaninia, R. Woods-Robinson, K. A. Persson and
   A. Jain, *Efficient calculation of carrier scattering rates from first
   principles*, Nat. Commun. **12**, 2222 (2021). AMSET:
   <https://github.com/hackingmaterials/amset>
2. phonopy: <https://phonopy.github.io/phonopy/>. Phonopy-Spectroscopy (used
   by gogophono to read the modes and Born charges):
   <https://github.com/skelton-group/Phonopy-Spectroscopy>
3. V. I. Lebedev and D. N. Laikov, *A quadrature formula for the sphere of the
   131st algebraic order of accuracy*, Dokl. Math. **59**, 477 (1999).

---

*In gogophono:* the calculation is in
`gogophono/phonopy_calcs/CalcPOP.py`, and runs from Electrical → `p`,
Phonopy → 5 → 4, Workflow 9 → 7 or Workflow AMSET menu → 6. It writes
`analysis/phonons/pop_frequency.yaml` with `pop_frequency` (this closed form,
which AMSET's settings use), `pop_frequency_amset_lebedev` (the quadrature
value, for comparison) and `pop_frequency_ir_weighted`.
