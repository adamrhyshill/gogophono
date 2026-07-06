"""Central control of terminal output verbosity for gogophono.

A single module-level flag gates all informational/status output across the
package. Set it once (e.g. from ``main.py``) with :func:`set_silent`, and every
call to :func:`say` will respect it. Interactive menu text, input prompts and
genuine error/abort messages are printed directly (with ``print``) and are
deliberately unaffected, so the program stays usable and real failures stay
visible even in silent mode.
"""

# Module-level verbosity flag. False => informational output is shown.
_silent = False


def set_silent(value):
    """Set the global silent flag. When True, :func:`say` suppresses its output.

    This is the single control point: call it once (from ``main.py``) and every
    module that prints through :func:`say` becomes quiet or verbose together.
    """
    global _silent
    _silent = bool(value)


def is_silent():
    """Return the current global silent flag."""
    return _silent


def say(*args, silent=None, **kwargs):
    """Print informational output unless silent mode is active.

    Behaves like :func:`print`. Pass ``silent=`` to override the global flag for
    a single call (used by functions that already take a ``silent`` argument);
    otherwise the module-level flag set via :func:`set_silent` is used.
    """
    if silent is None:
        silent = _silent
    if not silent:
        print(*args, **kwargs)
