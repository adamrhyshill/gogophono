"""Central control of the operation mode: molecular crystal vs material.

The operation mode decides which default INCAR values the workflow uses --
``"mol"`` for molecular crystals and ``"mat"`` for extended/inorganic
materials.

There are two layers:

* the *setting* (``"auto"``, ``"mol"`` or ``"mat"``) is what the user chooses in
  the menu. ``"auto"`` means "work it out from the structure at submission time";
  ``"mol"``/``"mat"`` pin the mode manually. Read/write it with
  :func:`get_mode_setting` / :func:`set_mode_setting`.
* the *effective mode* (always ``"mol"`` or ``"mat"``) is what actually gets used
  to pick an INCAR template. Modules that write inputs read it via
  :func:`get_struct_mode`. When the setting is ``"auto"`` it is refreshed from
  the structure just before each calculation is written (see
  :func:`gogophono.tools.mode_detect.resolve_auto_mode`); when the setting is
  manual it simply mirrors the pinned value.

Set the setting once (from ``main.py``) and again whenever the user swaps mode in
the menu; every module that reads :func:`get_struct_mode` follows, so the mode no
longer has to be threaded through call chains.
"""

# Valid effective operation modes and their human-readable names.
VALID_MODES = ("mol", "mat")
MODE_NAMES = {"mol": "molecular", "mat": "materials"}

# User-selectable settings. "auto" defers to structure detection at submission
# time; "mol"/"mat" pin the effective mode manually.
VALID_SETTINGS = ("auto", "mol", "mat")
SETTING_NAMES = {"auto": "auto-detect", "mol": "molecular", "mat": "materials"}

# Module-level state. The setting is the user's choice; the effective mode is the
# resolved "mol"/"mat" that consumers read. "mol" is the effective fallback until
# auto-detection runs (or a manual mode is pinned).
_mode_setting = "auto"
_struct_mode = "mol"


def set_mode_setting(value):
    """Set the operation-mode *setting*. Must be one of :data:`VALID_SETTINGS`.

    A manual choice (``"mol"``/``"mat"``) also becomes the effective mode
    immediately. Choosing ``"auto"`` leaves the current effective mode in place
    until the next calculation is written, when it is re-detected from the
    structure.
    """
    if value not in VALID_SETTINGS:
        raise ValueError(
            f"Unknown mode setting {value!r}. Expected one of {VALID_SETTINGS}."
        )
    global _mode_setting, _struct_mode
    _mode_setting = value
    if value in VALID_MODES:
        _struct_mode = value


def get_mode_setting():
    """Return the current operation-mode setting ('auto', 'mol' or 'mat')."""
    return _mode_setting


def is_auto():
    """True when the effective mode is auto-detected at submission time."""
    return _mode_setting == "auto"


def set_struct_mode(value):
    """Set the *effective* operation mode. Must be one of :data:`VALID_MODES`.

    Used by the auto-detection resolver to record the mode chosen for the
    structure being submitted, and by the manual-toggle menu. To change the
    user-facing policy use :func:`set_mode_setting` instead.
    """
    if value not in VALID_MODES:
        raise ValueError(
            f"Unknown struct_mode {value!r}. Expected one of {VALID_MODES}."
        )
    global _struct_mode
    _struct_mode = value


def get_struct_mode():
    """Return the current effective operation mode ('mol' or 'mat')."""
    return _struct_mode
