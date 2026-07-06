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
import sys
from tqdm import tqdm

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


class _TqdmProxy:
    """File-like wrapper that routes writes through :func:`tqdm.write`.

    Ordinary ``print``/``say`` output produced inside a progress-bar loop is
    printed on its own line above the bar instead of corrupting it. Output is
    line-buffered so a multi-argument ``print`` stays on a single line.
    """

    def __init__(self, real):
        self._real = real
        self._buf = ""

    def write(self, text):
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            tqdm.write(line, file=self._real)

    def flush(self):
        getattr(self._real, "flush", lambda: None)()

    def _drain(self):
        # emit any trailing text that was not newline-terminated
        if self._buf:
            tqdm.write(self._buf, file=self._real)
            self._buf = ""

    def __getattr__(self, name):
        # delegate everything else (isatty, encoding, ...) to the real stream
        return getattr(self._real, name)


@contextlib.contextmanager
def _redirect_through_tqdm():
    """Temporarily route ``stdout``/``stderr`` through :func:`tqdm.write`.

    Yields the original stdout so the progress bar can be pointed at it; the bar
    itself must not be routed back through the proxy.
    """
    real_out, real_err = sys.stdout, sys.stderr
    proxy_out, proxy_err = _TqdmProxy(real_out), _TqdmProxy(real_err)
    sys.stdout, sys.stderr = proxy_out, proxy_err
    try:
        yield real_out
    finally:
        proxy_out._drain()
        proxy_err._drain()
        sys.stdout, sys.stderr = real_out, real_err


def progress(iterable, **kwargs):
    """Wrap ``iterable`` in a tqdm progress bar that keeps its own line.

    Drop-in replacement for ``tqdm(...)``: any message printed from within the
    loop body (via ``print`` or :func:`say`, including from nested calls) is
    routed through :func:`tqdm.write`, so the bar stays intact on its own line
    and each message appears on the line above it.
    """
    with _redirect_through_tqdm() as real_out:
        for item in tqdm(iterable, file=real_out, **kwargs):
            yield item
