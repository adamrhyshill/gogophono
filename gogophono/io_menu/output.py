"""Central control of terminal output verbosity for gogophono.

A single module-level flag gates all informational/status output across the
package. Set it once (e.g. from ``main.py``) with :func:`set_silent`, and every
call to :func:`say` will respect it. Interactive menu text, input prompts and
genuine error/abort messages are printed directly (with ``print``) and are
deliberately unaffected, so the program stays usable and real failures stay
visible even in silent mode.

For batch loops this module also provides :func:`progress`, a drop-in for
``tqdm(...)`` that keeps the progress bar on its own line: any message emitted
from inside the loop (via ``print`` or :func:`say`) is routed through
``tqdm.write`` so it appears above the bar instead of corrupting it.
"""

import contextlib
import os
import sys
import warnings
from tqdm import tqdm

_GREEN = "\033[32m"
_RESET = "\033[0m"
_windows_console_ready = False

# Module-level verbosity flag. False => informational output is shown.
_silent = False

# Known-benign, chatty warnings emitted by ase/pymatgen while reading CIFs.
# Matched against the START of the warning text (warnings filters use re.match).
# These are muted in silent mode and re-shown in verbose mode; see
# :func:`_apply_warning_filters`.
_MUTED_WARNINGS = (
    "crystal system",  # ase: "crystal system '...' is not interpreted ..."
    "Issues encountered while parsing CIF",  # pymatgen stoichiometry-check notice
)


def _apply_warning_filters():
    """Mute the benign ase/pymatgen CIF warnings while silent, restore them when
    verbose. Reapplied on every :func:`set_silent` call so the verbosity toggle
    takes effect immediately. Only the filters this module installs are touched,
    so warnings from other sources (deprecations etc.) are left untouched."""
    # drop any filters we previously installed, identified by their message
    warnings.filters[:] = [
        f
        for f in warnings.filters
        if not (f[1] is not None and f[1].pattern in _MUTED_WARNINGS)
    ]
    if _silent:
        for message in _MUTED_WARNINGS:
            warnings.filterwarnings("ignore", message=message)


def set_silent(value):
    """Set the global silent flag. When True, :func:`say` suppresses its output.

    This is the single control point: call it once (from ``main.py``) and every
    module that prints through :func:`say` becomes quiet or verbose together.
    Also (un)mutes the known-benign library CIF warnings via
    :func:`_apply_warning_filters`.
    """
    global _silent
    _silent = bool(value)
    _apply_warning_filters()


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


def _colour_enabled():
    """ANSI colour only on a real terminal, and never when NO_COLOR is set, so
    log files and piped output stay plain text."""
    global _windows_console_ready
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(sys.stdout, "isatty", None)
    if not (isatty and isatty()):
        return False
    if os.name == "nt" and not _windows_console_ready:
        # older Windows consoles print the escape codes literally unless VT
        # processing is switched on; colorama (a tqdm dependency on Windows)
        # does that
        try:
            import colorama

            colorama.just_fix_windows_console()
        except (ImportError, AttributeError):
            pass
        _windows_console_ready = True
    return True


def ok(message):
    """Print a positive confirmation (a check that passed) in green.

    Some terminals show everything written to stderr in red, and messages
    printed during a batch go to stderr so they stay above the progress bar
    (see :func:`progress`). An explicit colour keeps a passed check from
    reading as a warning there.
    """
    if _colour_enabled():
        message = f"{_GREEN}{message}{_RESET}"
    print(message)


# Long explanation lines are wrapped to the terminal, but no wider than this:
# beyond ~100 columns a paragraph gets hard to read in a wide window.
_MAX_WRAP = 100


def wrap(text, first="", rest=None):
    """``text`` wrapped to the terminal width, ready to print.

    ``first`` starts the first line (e.g. ``"  - "`` for a bullet); the others
    start with ``rest``, by default spaces as wide as ``first``, so a bullet's
    continuation lines sit under its text instead of back at the margin. Words
    are never split, so a long path overflows rather than breaking.
    """
    import shutil
    import textwrap

    if rest is None:
        rest = " " * len(first)
    width = min(shutil.get_terminal_size((_MAX_WRAP, 24)).columns - 1, _MAX_WRAP)
    return textwrap.fill(
        text,
        width=max(width, len(first) + 30),
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )


class _TqdmProxy:
    """File-like wrapper that routes writes through :func:`tqdm.write`.

    Ordinary ``print``/``say`` output (and library ``warnings``) produced inside
    a progress-bar loop is printed on its own line above the bar instead of
    corrupting it. Output is line-buffered so a multi-argument ``print`` stays
    on a single line.

    ``own`` is the original stream this proxy stands in for (used for attribute
    delegation such as ``isatty``/``encoding``). ``target`` is the real stream
    the bar is drawn on: every :func:`tqdm.write` is aimed there because tqdm
    only clears a bar when the write targets the bar's own stream, so both the
    stdout and stderr proxies must share one target or the bar is never cleared.
    """

    def __init__(self, own, target):
        self._own = own
        self._target = target
        self._buf = ""

    def write(self, text):
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            tqdm.write(line, file=self._target)

    def flush(self):
        getattr(self._own, "flush", lambda: None)()

    def _drain(self):
        # emit any trailing text that was not newline-terminated
        if self._buf:
            tqdm.write(self._buf, file=self._target)
            self._buf = ""

    def __getattr__(self, name):
        # delegate everything else (isatty, encoding, ...) to the real stream
        return getattr(self._own, name)


@contextlib.contextmanager
def _redirect_through_tqdm():
    """Temporarily route ``stdout``/``stderr`` through :func:`tqdm.write`.

    The bar is drawn on the original stderr (tqdm's default, and where library
    warnings already go) and both proxies target that same stream, so tqdm
    clears the bar before every routed message. Yields the bar's stream so the
    caller can point the progress bar at it.
    """
    real_out, real_err = sys.stdout, sys.stderr
    bar_stream = real_err
    sys.stdout = _TqdmProxy(real_out, bar_stream)
    sys.stderr = _TqdmProxy(real_err, bar_stream)
    try:
        yield bar_stream
    finally:
        sys.stdout._drain()
        sys.stderr._drain()
        sys.stdout, sys.stderr = real_out, real_err


def progress(iterable, **kwargs):
    """Wrap ``iterable`` in a tqdm progress bar that keeps its own line.

    Drop-in replacement for ``tqdm(...)``: any message emitted from within the
    loop body (via ``print``, :func:`say` or the ``warnings`` module, including
    from nested calls) is routed through :func:`tqdm.write`, so the bar stays
    intact on its own line and each message appears on the line above it.
    """
    with _redirect_through_tqdm() as bar_stream:
        for item in tqdm(iterable, file=bar_stream, **kwargs):
            yield item
