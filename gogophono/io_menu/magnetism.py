"""Central control of how generated INCARs treat magnetism.

Mirrors :mod:`gogophono.io_menu.mode`: a single global setting, read wherever an
INCAR is written (:func:`gogophono.tools.vasp_parse.write_incar`), so it does not
have to be threaded through the setup call chains. Set it once (from
``main.py``) and again whenever the user changes it in the menu; every INCAR
written afterwards follows.

The composition heuristic (:func:`gogophono.tools.vasp_parse.check_magnetic`)
only inspects which elements are present, so it can flag a system as magnetic
that a user knows is not -- e.g. d0 Ti(IV) in SrTiO3. This override lets the
user take control:

* ``"auto"`` -- use the heuristic: spin-polarise (ISPIN=2) and seed MAGMOM only
  when a potentially magnetic element is present. (Default.)
* ``"off"``  -- force non-magnetic: ISPIN=1 and no MAGMOM, whatever the
  composition. Use when the heuristic wrongly flags a diamagnetic system.
* ``"on"``   -- force spin-polarised: ISPIN=2 with a seeded MAGMOM for every
  structure, even ones the heuristic would leave non-magnetic.
"""

# Valid magnetism modes and their human-readable names.
VALID_MAGNETISM = ("auto", "off", "on")
MAGNETISM_NAMES = {
    "auto": "auto-detect",
    "off": "forced non-magnetic",
    "on": "forced magnetic",
}

# Module-level magnetism treatment. "auto" => use the composition heuristic.
_magnetism = "auto"


def set_magnetism(value):
    """Set the global magnetism treatment. Must be one of :data:`VALID_MAGNETISM`.

    This is the single control point: call it once (from ``main.py``) and again
    whenever the user changes it, and every module that reads
    :func:`get_magnetism` follows.
    """
    if value not in VALID_MAGNETISM:
        raise ValueError(
            f"Unknown magnetism {value!r}. Expected one of {VALID_MAGNETISM}."
        )
    global _magnetism
    _magnetism = value


def get_magnetism():
    """Return the current magnetism treatment ('auto', 'off' or 'on')."""
    return _magnetism
