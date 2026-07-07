"""Central control of the operation mode: molecular crystal vs material.

The operation mode decides which default INCAR values the workflow uses --
``"mol"`` for molecular crystals and ``"mat"`` for extended/inorganic
materials. Set it once (from ``main.py``, and again whenever the user swaps mode
in the menu) with :func:`set_struct_mode`; every module that needs it reads the
current value via :func:`get_struct_mode`, so the mode no longer has to be
threaded through call chains.
"""

# Valid operation modes and their human-readable names.
VALID_MODES = ("mol", "mat")
MODE_NAMES = {"mol": "molecular", "mat": "materials"}

# Module-level operation mode. "mol" => molecular-crystal defaults.
_struct_mode = "mol"


def set_struct_mode(value):
    """Set the global operation mode. Must be one of :data:`VALID_MODES`.

    This is the single control point: call it once (from ``main.py``) and again
    whenever the user swaps mode, and every module that reads
    :func:`get_struct_mode` follows.
    """
    if value not in VALID_MODES:
        raise ValueError(
            f"Unknown struct_mode {value!r}. Expected one of {VALID_MODES}."
        )
    global _struct_mode
    _struct_mode = value


def get_struct_mode():
    """Return the current operation mode ('mol' or 'mat')."""
    return _struct_mode
