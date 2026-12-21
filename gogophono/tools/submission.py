"""Remembering which job scripts were actually handed to the scheduler.

Every batch step can be re-run at any point - typically after new structures
were added - and must then set up only the structures that still need it. A job
that is queued but has not started leaves no output, so "no output yet" alone
cannot tell it from a dry run or a refused submission. So each submission
writes ``<script>.submitted`` beside its job script, recording whether it was
really queued, and :func:`job_state` combines that with the stage's own
"finished" and "has output" tests. The record also keeps the scheduler's job ID
(and those of earlier submissions of the same script), so the jobs of a
problem structure can be found again (:func:`job_records`).

Kept free of heavy imports so the batch steps can call it cheaply.
"""

import datetime
import json
import os
from pathlib import Path

RECORD_SUFFIX = ".submitted"
# the optimisation stage keeps its own record, in the optimisation folder
# (gogophono.optimisation.opt_process.OPT_SUBMIT_RECORD)
OPT_RECORD_NAME = "optimisation_submitted.json"


def _earlier_job_ids(record_path):
    """The job IDs an earlier record at ``record_path`` holds, oldest first."""
    try:
        old = json.loads(Path(record_path).read_text(encoding="utf-8"))
        earlier = [str(i) for i in old.get("earlier_job_ids") or []]
        if old.get("job_id"):
            earlier.append(str(old["job_id"]))
        return earlier
    except (OSError, ValueError, AttributeError, TypeError):
        return []


def write_record(record_path, submitted, dry_run=False, job_id=None):
    """Write a submission record at ``record_path`` (never raises).

    ``job_id`` is the scheduler's ID for this submission, if known; the IDs of
    earlier submissions recorded there are kept in ``earlier_job_ids``.
    """
    queued = bool(submitted) and not dry_run
    record = {
        "submitted": queued,
        "dry_run": bool(dry_run),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "job_id": str(job_id) if queued and job_id else None,
        "earlier_job_ids": _earlier_job_ids(record_path),
    }
    try:
        Path(record_path).write_text(json.dumps(record, indent=2), encoding="utf-8")
    except OSError:
        pass  # only a convenience for the batch re-run checks


def record_submission(script_path, submitted, dry_run=False, job_id=None):
    """Record the outcome of submitting ``script_path`` (never raises)."""
    write_record(Path(str(script_path) + RECORD_SUFFIX), submitted, dry_run, job_id)


def job_records(root):
    """Every recorded submission under ``root``, as dicts sorted by folder.

    Keys: ``folder`` (relative to ``root``), ``script``, ``job_id`` (None when
    not queued or not known), ``earlier_job_ids``, ``date`` and ``status``
    ("queued", "dry run" or "refused"). The displacement folders (``disp-*``)
    are not searched: an array's record sits beside its script, above them.
    """
    root = Path(root)
    found = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("disp-"))
        for name in sorted(files):
            if name.endswith(RECORD_SUFFIX):
                script = name[: -len(RECORD_SUFFIX)]
            elif name == OPT_RECORD_NAME:
                script = "(optimisation)"
            else:
                continue
            try:
                data = json.loads((Path(dirpath) / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            status = (
                "queued" if data.get("submitted")
                else "dry run" if data.get("dry_run") else "refused"
            )
            found.append({
                "folder": Path(dirpath).relative_to(root).as_posix(),
                "script": script,
                "job_id": data.get("job_id"),
                "earlier_job_ids": list(data.get("earlier_job_ids") or []),
                "date": data.get("date", ""),
                "status": status,
            })
    return found


def latest_job_ids(root):
    """``{folder: job_id}`` of the queued submissions under ``root`` with a known
    job ID, the most recent per folder."""
    latest = {}
    for record in sorted(job_records(root), key=lambda r: r["date"]):
        if record["job_id"]:
            latest[record["folder"]] = record["job_id"]
    return dict(sorted(latest.items()))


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
