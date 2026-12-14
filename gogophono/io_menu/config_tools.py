"""Maintain the user's workflow_config.yaml and VASP input templates.

For the VASP templates, :func:`template_status` / :func:`refresh_templates`
compare the user's copies with the packaged ones and replace chosen copies,
backing them up first.

For workflow_config.yaml, the user's copy (``~/.config/gogophono/workflow_config.yaml``) is made once and
never rewritten by gogophono itself. At run time
:func:`gogophono.io_menu.config.load_workflow_config` lays it over the packaged
defaults, so new settings already work - but the file itself never shows them.
Two maintenance actions fix that:

* :func:`plan_update` / :func:`apply_update` rebuild the file from the packaged
  one - every current option, with its comments - carrying over every value the
  user set, plus their own systems and keys. Before anything is written the
  result is reloaded and must give exactly the settings gogophono runs with now;
  otherwise nothing is written.
* :func:`restore_defaults` replaces the file with the packaged default.

Both back the old file up first, next to it, as
``workflow_config.yaml.bak-<date>-<time>``.
"""

import difflib
import io
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import yaml

from gogophono.io_menu import config as _user_config
from gogophono.io_menu.config import (
    _merge_defaults,
    ensure_user_workflow_config,
)


def default_config_path():
    """The packaged workflow_config.yaml (the defaults)."""
    return Path(__file__).parent.parent / "workflow_config.yaml"


def backup_user_config():
    """Copy the user's config next to itself with a timestamp; return the copy."""
    user = ensure_user_workflow_config()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = user.with_name(f"{user.name}.bak-{stamp}")
    # two actions in the same second must not overwrite the first backup
    count = 2
    while backup.exists():
        backup = user.with_name(f"{user.name}.bak-{stamp}-{count}")
        count += 1
    shutil.copy2(user, backup)
    return backup


def restore_defaults():
    """Replace the user's config with the packaged default; return the backup."""
    backup = backup_user_config()
    shutil.copy(default_config_path(), ensure_user_workflow_config())
    return backup


@dataclass
class UpdatePlan:
    """What :func:`plan_update` would write, and how it differs."""

    text: str  # the updated file
    added: list = field(default_factory=list)  # settings new to the user's file
    custom: list = field(default_factory=list)  # user settings not in the defaults
    changed: list = field(default_factory=list)  # user values that differ from default
    unchanged: bool = False  # the file is already exactly the updated text

    @property
    def needed(self):
        return not self.unchanged


def _round_trip():
    from ruamel.yaml import YAML

    handler = YAML()  # round-trip: keeps comments, order and quoting
    handler.preserve_quotes = True
    handler.width = 4096  # do not re-wrap long lines
    handler.indent(mapping=2, sequence=4, offset=2)
    return handler


def _paths(mapping, prefix=()):
    """Every leaf setting in a mapping, as a tuple path."""
    found = []
    for key, value in mapping.items():
        path = prefix + (key,)
        if isinstance(value, dict) and value:
            found.extend(_paths(value, path))
        else:
            found.append(path)
    return found


def _eol_comment(mapping, key):
    """The same-line comment after ``key`` in a round-trip mapping, or None."""
    entry = getattr(mapping, "ca", None) and mapping.ca.items.get(key)
    token = entry[2] if entry and len(entry) > 2 else None
    if token is None or not token.value.lstrip(" ").startswith("#"):
        return None
    return token.value.lstrip(" ").split("\n", 1)[0]


def _keep_eol_comment(base, user, key):
    """Carry the user's same-line comment on ``key`` (``account: x  # mine``)."""
    comment = _eol_comment(user, key)
    if comment is None or _eol_comment(base, key) is not None:
        return
    entry = base.ca.items.get(key)
    token = entry[2] if entry and len(entry) > 2 else None
    if token is None:
        base.yaml_add_eol_comment(comment, key)
    else:
        # the token also holds the blank lines/comments that follow the key
        token.value = f" {comment}{token.value}"


def _header_comment(text, key):
    """Comment lines straight above a top-level ``key:`` in the user's file."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(f"{key}:"):
            header = []
            for above in reversed(lines[:index]):
                if not above.startswith("#"):
                    break
                header.insert(0, above.lstrip("#").strip())
            return "\n".join(header)
    return ""


def _overlay(base, user, prefix, plan, user_text=""):
    """Write ``user``'s values into ``base`` (a round-trip mapping) in place."""
    for key, value in user.items():
        path = prefix + (key,)
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _overlay(base[key], value, path, plan)
            continue
        if key not in base:
            plan.custom.append(path)
        elif base[key] != value:
            plan.changed.append(path)
        base[key] = value
        _keep_eol_comment(base, user, key)
        if not prefix and path in plan.custom:
            # a system of the user's own: keep a blank line and its heading
            header = _header_comment(user_text, key)
            base.yaml_set_comment_before_after_key(
                key, before="\n" + header if header else "\n"
            )


def plan_update():
    """Work out the updated user config without writing anything.

    Raises ``ImportError`` without ruamel.yaml, and ``RuntimeError`` if the
    rebuilt file would not load to exactly the settings in use now.
    """
    handler = _round_trip()
    user_path = ensure_user_workflow_config()
    user_text = user_path.read_text(encoding="utf-8")
    default_text = default_config_path().read_text(encoding="utf-8")

    base = handler.load(default_text)
    user = handler.load(user_text) or {}
    plan = UpdatePlan(text="")
    _overlay(base, user, (), plan, user_text)

    stream = io.StringIO()
    handler.dump(base, stream)
    plan.text = stream.getvalue()

    # the settings gogophono runs with now must survive exactly
    user_plain = yaml.safe_load(user_text) or {}
    default_plain = yaml.safe_load(default_text) or {}
    expected = _merge_defaults(default_plain, user_plain)
    if yaml.safe_load(plan.text) != expected:
        raise RuntimeError(
            "the rebuilt config would not keep your current settings exactly, so "
            f"it was not written. Your file is unchanged: {user_path}"
        )

    user_leaves = set(_paths(user_plain))
    plan.added = [path for path in _paths(default_plain) if path not in user_leaves]
    plan.unchanged = plan.text == user_text
    return plan


def apply_update(plan):
    """Write a plan from :func:`plan_update`; return the backup of the old file."""
    backup = backup_user_config()
    ensure_user_workflow_config().write_text(plan.text, encoding="utf-8")
    return backup


def format_path(path):
    return ".".join(str(part) for part in path)


# --- VASP input templates ---------------------------------------------------

@dataclass
class TemplateStatus:
    """How the user's VASP input templates compare with the packaged ones."""

    user_dir: Path
    differs: list = field(default_factory=list)  # names whose content differs
    same: list = field(default_factory=list)  # names identical to the package
    custom: list = field(default_factory=list)  # user files the package lacks


def packaged_template_dir():
    """The packaged VASP input templates."""
    return files("gogophono") / "templates" / "vasp_inputs"


def _template_text(path):
    # compare content, not line endings or a missing final newline
    return path.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n").rstrip("\n")


def template_status():
    """Compare ``~/.config/gogophono/templates/vasp_inputs`` with the package.

    Missing templates are copied in first (as at startup), so every packaged
    template is either the same or differs.
    """
    # looked up at call time, so a patched or reloaded config module is honoured
    user_dir = _user_config.ensure_user_templates()
    status = TemplateStatus(user_dir=user_dir)
    packaged = {f.name: f for f in packaged_template_dir().iterdir() if f.is_file()}
    for name in sorted(packaged):
        bucket = status.same if (
            _template_text(user_dir / name) == _template_text(packaged[name])
        ) else status.differs
        bucket.append(name)
    status.custom = sorted(
        f.name for f in user_dir.iterdir() if f.is_file() and f.name not in packaged
    )
    return status


def template_diff(name, user_dir):
    """Unified diff of one template: '-' lines are yours, '+' the packaged ones."""
    yours = _template_text(Path(user_dir) / name).splitlines()
    packaged = _template_text(packaged_template_dir() / name).splitlines()
    return list(difflib.unified_diff(
        yours, packaged, fromfile=f"{name} (yours)", tofile=f"{name} (packaged)",
        lineterm="", n=1,
    ))


def refresh_templates(names, user_dir):
    """Replace the named templates with the packaged ones; return the backup dir.

    The current copies are saved first to
    ``~/.config/gogophono/templates/backups/<date>-<time>/`` - outside the
    template folder, so the backups are never picked up as templates.
    """
    user_dir = Path(user_dir)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_dir = user_dir.parent / "backups" / stamp
    count = 2
    while backup_dir.exists():
        backup_dir = user_dir.parent / "backups" / f"{stamp}-{count}"
        count += 1
    backup_dir.mkdir(parents=True)
    packaged = packaged_template_dir()
    for name in names:
        current = user_dir / name
        if current.exists():
            shutil.copy2(current, backup_dir / name)
        (user_dir / name).write_bytes((packaged / name).read_bytes())
    return backup_dir


# --- settings summary -------------------------------------------------------

_SOFTWARE = (("vasp_std", "VASP (std)"), ("vasp_gam", "VASP (gamma)"), ("anaconda", "Python"))


def _row(label, value, indent=2):
    return f"{' ' * indent}{label + ':':<20} {value}"


def _or_unset(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return "(not set)"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value) if value else "(none)"
    return str(value)


def _executable_note(name):
    """Whether a full-path executable exists; bare names come from the modules."""
    if not name or not str(name).strip():
        return ""
    path = Path(str(name)).expanduser()
    if path.is_absolute():
        return "  [found]" if path.is_file() else "  [NOT FOUND on this machine]"
    return ""


def settings_summary(config, system_name, *, raw_system=None, settings_path=None,
                     template_dir=None, hostname=None, other_systems=()):
    """The main settings gogophono runs with on this system, as printable lines.

    ``config`` is the system's effective block (packaged defaults, the user's
    file and the selected profile already applied); ``raw_system`` is the same
    block before the profile, used to list the profiles on offer.
    """
    from gogophono.tools import potcar_select

    raw_system = raw_system if raw_system is not None else config
    lines = []
    if settings_path:
        lines.append(_row("Settings file", settings_path, indent=0))
    if template_dir:
        lines.append(_row("VASP templates", template_dir, indent=0))

    detected = f" (detected from hostname '{hostname}')" if hostname else ""
    lines += ["", f"System: {system_name}{detected}"]
    lines.append(_row("scheduler", _or_unset(config.get("type"))))
    profiles = list((raw_system.get("profiles") or {}).keys())
    profile = raw_system.get("profile") or ""
    offered = f"  (available: {', '.join(profiles)})" if profiles else ""
    lines.append(_row("profile", (profile or "none - base settings") + offered))
    if other_systems:
        lines.append(_row("other systems", ", ".join(other_systems)))

    job, hpc = config.get("job") or {}, config.get("hpc") or {}
    lines += ["", "Job submission"]
    lines.append(_row("account", _or_unset(job.get("account"))))
    queue_label = "parallel env (-pe)" if config.get("type") == "SGE" else "partition"
    lines.append(_row(queue_label, _or_unset(hpc.get("parallel_environments"))))
    if hpc.get("parallel_environments_multinode"):
        lines.append(_row("multinode", hpc["parallel_environments_multinode"]))
    if config.get("type") != "SGE":
        lines.append(_row("qos", _or_unset(hpc.get("qos"))))
    if hpc.get("extra_directives"):
        lines.append(_row("extra directives", _or_unset(hpc["extra_directives"])))
    if hpc.get("max_array_size"):
        lines.append(_row("max array size", hpc["max_array_size"]))

    software = config.get("software") or {}
    lines += ["", "Executables"]
    for key, label in _SOFTWARE:
        entry = software.get(key)
        if not isinstance(entry, dict):
            lines.append(_row(label, "(not set)"))
            continue
        name = entry.get("executable_name")
        lines.append(_row(label, _or_unset(name) + _executable_note(name)))
        modules = entry.get("modules") or []
        if modules == ["PATH"]:
            modules_text = "none - already on PATH"
        else:
            modules_text = _or_unset(modules)
        lines.append(_row("  modules", modules_text))
        if key != "anaconda":
            lines.append(_row("  launched with", _or_unset(entry.get("executable_cmd"))))

    from gogophono.tools import amset_cli

    lines.append(_row("AMSET", amset_cli.describe(config)))
    if amset_cli.configured_command(config) is not None:
        lines.append(_row("  runs in", "its own environment (PYTHONPATH and user site off)"))
    from gogophono.tools import spectroscopy_lib

    lines.append(_row("Phonopy-Spectroscopy", spectroscopy_lib.describe()))

    environment = config.get("environment") or {}
    if environment:
        lines += ["", "Job environment"]
        lines.append(_row("module purge", "yes" if environment.get("module_purge") else "no"))
        for name, value in (environment.get("exports") or {}).items():
            lines.append(_row(f"export {name}", value))

    pot_dir = str(config.get("pot_dir") or "").strip()
    lines += ["", "POTCARs"]
    if pot_dir:
        found = "  [found]" if Path(pot_dir).expanduser().is_dir() else "  [NOT FOUND on this machine]"
        lines.append(_row("pot_dir", pot_dir + found))
        try:
            pot_set = potcar_select.pot_set_from_config(config)
            lines.append(_row("set / functional", f"potpaw.{pot_set.version} / {pot_set.functional}"))
            lines += [f"    note: {note}" for note in pot_set.notes]
        except ValueError as exc:
            lines.append(_row("set / functional", f"ERROR: {exc}"))
        overrides, notes = potcar_select.config_overrides(config)
        if overrides:
            lines.append(_row(
                "overrides", ", ".join(f"{el} -> {name}" for el, name in overrides.items())
            ))
        lines += [f"    note: {note}" for note in notes]
    else:
        lines.append(_row("pot_dir", "(not set) - POTCARs cannot be built"))

    resources = config.get("resources") or {}
    lines += ["", "Job sizing"]
    if resources:
        for key, label, unit in (
            ("cores_per_node", "cores per node", ""),
            ("mem_per_node_gb", "memory per node", " GB"),
            ("max_nodes", "max nodes", ""),
            ("exclusive_nodes", "whole nodes", ""),
            ("default_walltime", "default walltime", ""),
            ("convergence_walltime", "convergence walltime", ""),
        ):
            if key in resources:
                value = resources[key]
                if isinstance(value, bool):
                    value = "yes" if value else "no"
                lines.append(_row(label, f"{value}{unit}"))
    else:
        lines.append("  (no 'resources' block - built-in defaults are used)")
    return lines
