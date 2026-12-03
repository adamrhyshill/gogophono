"""Remembering which job scripts were actually handed to the scheduler.

Every batch step can be re-run at any point - typically after new structures
were added - and must then set up only the structures that still need it. A job
that is queued but has not started leaves no output, so "no output yet" alone
cannot tell it from a dry run or a refused submission. So each submission
writes ``<script>.submitted`` beside its job script, recording whether it was
really queued, and :func:`job_state` combines that with the stage's own
"finished" and "has output" tests.

Kept free of heavy imports so the batch steps can call it cheaply.
"""

import datetime
import json
from pathlib import Path

RECORD_SUFFIX = ".submitted"


def record_submission(script_path, submitted, dry_run=False):
    """Record the outcome of submitting ``script_path`` (never raises)."""
    record = {
        "submitted": bool(submitted) and not dry_run,
        "dry_run": bool(dry_run),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    try:
        Path(str(script_path) + RECORD_SUFFIX).write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
    except OSError:
        pass  # only a convenience for the batch re-run checks


def _script_state(script_path):
    """'submitted', 'prepared' (dry run / refused) or 'unknown' (no record)."""
    record_path = Path(str(script_path) + RECORD_SUFFIX)
    if not record_path.is_file():
        return "unknown"
    try:
        submitted = json.loads(record_path.read_text(encoding="utf-8")).get(
            "submitted"
        )
    except (OSError, ValueError, AttributeError):
        return "submitted"  # unreadable: assume queued rather than double up
    return "submitted" if submitted else "prepared"


def job_state(folder, script_glob, done=False, has_output=False):
    """How far a stage's jobs in ``folder`` got.

    ``script_glob`` matches the stage's job scripts (relative to ``folder``,
    may contain ``*`` and ``**``); ``done`` / ``has_output`` are the stage's own
    tests for a finished result and for any output at all. Returns:

        "complete"   finished
        "submitted"  queued (recorded) or has output - running, queued or stopped
        "prepared"   scripts written but never queued (dry run, refused) - redo
        "unknown"    scripts from before submissions were recorded, no output yet:
                     they may still be in the queue
        "none"       not set up
    """
    if done:
        return "complete"
    if has_output:
        return "submitted"
    folder = Path(folder)
    scripts = sorted(folder.glob(script_glob)) if folder.is_dir() else []
    if not scripts:
        return "none"
    states = {_script_state(s) for s in scripts}
    if "submitted" in states:
        return "submitted"
    if "unknown" in states:
        return "unknown"
    return "prepared"
