"""Marking a structure as superseded by another one.

When an unstable structure's soft mode is followed, the distorted structure
replaces it for the rest of the workflow. The original keeps its folder and all
its results, but a ``SUPERSEDED.json`` marker in it tells the batch stages to
skip it (see ``workflow._optimised_structure_dirs``). Deleting the marker - by
hand or through the restore option - brings the structure back.

Kept free of heavy imports so the status report can read markers cheaply.
"""

import datetime
import json
from pathlib import Path

SUPERSEDED_MARKER = "SUPERSEDED.json"


def superseded_by(struct_dir):
    """The marker's contents for a superseded structure folder, else None.

    An unreadable marker still counts as superseded (the user can delete it), and
    is reported with an unknown replacement.
    """
    marker = Path(struct_dir) / SUPERSEDED_MARKER
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {"superseded_by": "?", "reason": "unreadable marker"}


def mark_superseded(struct_dir, replacement_dir, reason):
    """Mark ``struct_dir`` as replaced by ``replacement_dir`` (a sibling folder)."""
    marker = Path(struct_dir) / SUPERSEDED_MARKER
    record = {
        "superseded_by": Path(replacement_dir).name,
        "replacement_path": str(replacement_dir),
        "reason": reason,
        "date": datetime.date.today().isoformat(),
        "note": (
            "The batch workflow skips this structure in favour of the replacement. "
            "Delete this file to bring it back."
        ),
    }
    marker.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return marker


def restore(struct_dir):
    """Remove a structure's superseded marker; True if there was one."""
    marker = Path(struct_dir) / SUPERSEDED_MARKER
    if marker.is_file():
        marker.unlink()
        return True
    return False


def find_superseded(parent_dir):
    """Superseded structure folders under ``parent_dir`` (itself included), sorted."""
    root = Path(parent_dir)
    if root.is_file():
        root = root.parent
    return sorted(m.parent for m in root.rglob(SUPERSEDED_MARKER) if m.is_file())
