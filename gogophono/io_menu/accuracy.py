"""Central control of which class of PAW potentials new POTCARs use.

Mirrors :mod:`gogophono.io_menu.magnetism`: a single global setting, read where
a POTCAR is built (:func:`gogophono.tools.vasp_parse.create_potcar`), so it does
not have to be threaded through the setup call chains. Set it once (from
``main.py``) and again whenever the user changes it in the menu.

The settings pick among VASP's recommendation tables
(https://vasp.at/wiki/Recommended_pseudopotentials):

* ``"standard"`` -- standard DFT without the need for many unoccupied states.
  (Default; right for relaxations, phonons and transport.)
* ``"gw"``       -- many unoccupied states (optical properties, GW /
  many-body perturbation theory): the ``_GW`` potentials. potpaw.64 only.
* ``"high"``     -- high accuracy. For potpaw.64 VASP's reference table
  (mostly hard ``_h`` / ``_GW`` potentials, at a much higher cost); for
  potpaw.54, which has no reference table, its GW table.

Which set (potpaw.54/.64) and functional (PBE/LDA) the names come from is
detected from the configured ``pot_dir`` (see
:mod:`gogophono.tools.potcar_select`), which also says which settings each set
offers (:func:`gogophono.tools.potcar_select.accuracy_options`).
"""

# Valid accuracy settings and their human-readable names.
VALID_ACCURACY = ("standard", "gw", "high")
ACCURACY_NAMES = {
    "standard": "standard DFT",
    "gw": "many unoccupied states",
    "high": "high accuracy",
}
# short labels for the main menu
ACCURACY_SHORT = {
    "standard": "standard",
    "gw": "unoccupied states",
    "high": "high accuracy",
}

_accuracy = "standard"


def set_accuracy(value):
    """Set the global potential accuracy. Must be one of :data:`VALID_ACCURACY`."""
    if value not in VALID_ACCURACY:
        raise ValueError(
            f"Unknown potential accuracy {value!r}. Expected one of {VALID_ACCURACY}."
        )
    global _accuracy
    _accuracy = value


def get_accuracy():
    """Return the current potential accuracy ('standard', 'gw' or 'high')."""
    return _accuracy


# Hand-picked potentials, {element: potential folder name}. They win over the
# accuracy tables for that element until cleared. Seeded once per session from
# the config's optional pot_overrides (see
# gogophono.tools.potcar_select.load_config_overrides); the menu then changes
# them for the session only.
_overrides = {}
_config_overrides = {}
_seeded = False


def seed_overrides(mapping):
    """Start the session's hand-picked potentials from the config, once.

    Later calls do nothing, so a choice made in the menu is not undone by the
    config being read again. Returns True when this call did the seeding.
    """
    global _seeded
    if _seeded:
        return False
    _seeded = True
    _config_overrides.clear()
    _config_overrides.update(mapping)
    _overrides.update(mapping)
    return True


def get_config_overrides():
    """The potentials the config's pot_overrides asked for: ``{element: potential}``."""
    return dict(_config_overrides)


def reset_overrides():
    """Forget every hand-picked potential and allow seeding again (for tests)."""
    global _seeded
    _seeded = False
    _overrides.clear()
    _config_overrides.clear()


def set_override(element, potential):
    """Use ``potential`` (a folder in pot_dir) for ``element`` in new POTCARs."""
    _overrides[element] = potential


def clear_override(element=None):
    """Go back to the recommended potential for ``element`` (all when None)."""
    if element is None:
        _overrides.clear()
    else:
        _overrides.pop(element, None)


def get_overrides():
    """The hand-picked potentials, as a copy: ``{element: potential}``."""
    return dict(_overrides)
