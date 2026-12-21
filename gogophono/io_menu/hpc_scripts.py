from pathlib import Path
from typing import NamedTuple
import math
import os
import sys
import subprocess as sp
from gogophono.io_menu.config import get_config, get_system_name
from gogophono.io_menu.output import say
from gogophono.io_menu.prompts import ask
import re


class JobResources(NamedTuple):
    """HPC job resources gathered once and threaded through setup functions.

    ``auto`` marks a request to size ``cores``/``nodes`` from the system's atom
    count at setup time (see :func:`resolve_resources`); until then those two
    fields are placeholders.
    """

    cores: int
    time: str
    nodes: int
    auto: bool = False


# Default memory model for auto-sizing, overridable per system via a
# ``resources:`` block in workflow_config.yaml. Estimated memory scales with the
# atom count; cores are then requested so the allocated memory covers it, which
# is what prevents out-of-memory failures on large systems.
#   estimated_memory = (base_mem_gb + atoms * mem_per_atom_gb) * safety_factor
#   cores_needed     = estimated_memory / (mem_per_node_gb / cores_per_node)
# ``mem_per_atom_gb`` is the one figure to raise if jobs still run out of memory
# (it is roughly portable across systems; the node specs come from hardware).
DEFAULT_RESOURCE_MODEL = {
    "cores_per_node": 40,  # cores on one compute node
    "mem_per_node_gb": 192,  # RAM per compute node
    "mem_per_atom_gb": 1.0,  # estimated VASP memory per atom (tune if OOM)
    "base_mem_gb": 8,  # fixed overhead per job
    "safety_factor": 1.3,  # headroom
    "min_cores": 8,
    "max_nodes": 1,  # most nodes a job may span (1 = single-node only)
    "exclusive_nodes": None,  # whole-node allocation? None -> infer (True on ARCHER)
    # walltime: a fixed default, or a linear estimate from atom count when
    # walltime_per_atom_min > 0 (capped at max_walltime).
    "default_walltime": "1-00:00:00",
    "walltime_base_min": 30,
    "walltime_per_atom_min": 0,  # 0 -> use default_walltime (no scaling)
    "max_walltime": None,
    # each convergence point is its own array task, so it needs far less than a
    # whole job's walltime; never more than the walltime above. Empty -> that.
    "convergence_walltime": "12:00:00",
}

# the stages with a walltime of their own in the resource model: stage ->
# resource-model key
_STAGE_WALLTIME_KEYS = {"convergence": "convergence_walltime"}


def _resource_model():
    """Resource model for the current system: defaults overlaid with any
    ``resources:`` block in the system's config."""
    try:
        cfg = get_config() or {}
    except Exception:
        cfg = {}
    model = dict(DEFAULT_RESOURCE_MODEL)
    model.update(cfg.get("resources") or {})
    return model


def estimate_memory_gb(n_atoms, model=None):
    """Estimated peak memory (GB) for a job with ``n_atoms`` atoms."""
    model = model or _resource_model()
    return (
        float(model["base_mem_gb"]) + max(1, n_atoms) * float(model["mem_per_atom_gb"])
    ) * float(model["safety_factor"])


def _decomposition_friendly_cores(cores, cores_per_node):
    """Round a per-node task count up to one VASP can decompose cleanly.

    An awkward rank count -- a prime like 31, or any odd number -- leaves VASP no
    good way to lay out its band / plane-wave grids and, once NCORE is set to the
    rank count, forces ``NPAR = 1`` (no band parallelism at all). Rounding up to
    the next multiple of four (capped at ``cores_per_node``) keeps the count even
    and factor-rich for at most three extra cores of headroom.
    """
    block = 4
    if cores >= cores_per_node:
        return cores_per_node
    rounded = ((cores + block - 1) // block) * block
    return min(rounded, cores_per_node)


def estimate_cores_nodes(n_atoms):
    """Estimate ``(cores, nodes)`` for a job from its atom count via the memory
    model: request enough cores that the allocated memory covers the estimate.

    ``cores`` is tasks-per-node and total ranks are ``cores * nodes``. A job that
    fits in one node uses just the cores it needs (rounded up to a
    decomposition-friendly count, or a whole node where nodes are allocated
    exclusively); a job that needs more memory spans whole nodes up to
    ``max_nodes``.
    """
    model = _resource_model()
    cores_per_node = int(model["cores_per_node"])
    mem_per_core = float(model["mem_per_node_gb"]) / cores_per_node

    cores_needed = math.ceil(estimate_memory_gb(n_atoms, model) / mem_per_core)
    cores_needed = max(int(model["min_cores"]), cores_needed)
    max_nodes = max(1, int(model.get("max_nodes", 1)))

    exclusive = model.get("exclusive_nodes")
    if exclusive is None:
        try:
            exclusive = get_system_name() == "ARCHER"
        except Exception:
            exclusive = False

    if cores_needed <= cores_per_node:
        # fits on one node: take a whole node if nodes are exclusive, else round
        # the cores needed up to a count VASP can decompose cleanly
        if exclusive:
            return cores_per_node, 1
        return _decomposition_friendly_cores(cores_needed, cores_per_node), 1

    # needs more memory than one node holds -> spread across whole nodes
    nodes = min(max_nodes, math.ceil(cores_needed / cores_per_node))
    return cores_per_node, nodes


def compute_ncore(cores, nodes=1):
    """VASP ``NCORE`` for a job of ``cores`` tasks-per-node across ``nodes`` nodes.

    ``NCORE`` must divide the total MPI rank count (``cores * nodes``) or VASP
    aborts before it starts with::

        M_divide: can not subdivide  N nodes by  M

    Using the per-node task count as ``NCORE`` makes ``NPAR`` equal the node
    count and keeps memory per rank low (each rank holds ~1/NCORE of the data),
    which is exactly what the memory-driven auto-sizer wants. The final divisor
    check guards against hand-entered core/node counts that don't line up.
    """
    cores = max(1, int(cores))
    nodes = max(1, int(nodes))
    total = cores * nodes
    ncore = min(cores, total)
    while total % ncore != 0:
        ncore -= 1
    return ncore


def _walltime_to_minutes(walltime):
    """Parse a ``D-HH:MM:SS`` / ``HH:MM:SS`` walltime string to minutes."""
    days, rest = 0, walltime
    if "-" in rest:
        day_str, rest = rest.split("-", 1)
        days = int(day_str)
    parts = [int(p) for p in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    hours, minutes, seconds = parts
    return days * 1440 + hours * 60 + minutes + seconds / 60.0


def _format_walltime(total_minutes):
    """Format minutes as ``D-HH:MM:SS`` (or ``HH:MM:SS`` when under a day)."""
    total_seconds = int(round(total_minutes * 60))
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _stage_walltime(walltime, model, stage):
    """``walltime`` lowered to ``stage``'s own walltime (e.g.
    ``convergence_walltime``) when it has one that is shorter."""
    key = _STAGE_WALLTIME_KEYS.get(stage)
    own = model.get(key) if key else None
    if not own:
        return walltime
    try:
        if _walltime_to_minutes(str(own)) < _walltime_to_minutes(walltime):
            return str(own)
    except (ValueError, AttributeError):
        pass
    return walltime


def estimate_walltime(n_atoms, model=None, stage=None):
    """Auto walltime: the configured default, or a linear estimate from the atom
    count (``walltime_base_min + n_atoms * walltime_per_atom_min``, capped at
    ``max_walltime``) when ``walltime_per_atom_min`` is set. A ``stage`` with a
    walltime of its own (``convergence``) gets that when it is shorter."""
    model = model or _resource_model()
    return _stage_walltime(_job_walltime(n_atoms, model), model, stage)


def _job_walltime(n_atoms, model):
    """:func:`estimate_walltime` for a job of no particular stage."""
    per_atom = float(model.get("walltime_per_atom_min", 0) or 0)
    if per_atom <= 0 or not n_atoms:
        return model.get("default_walltime", "1-00:00:00")
    minutes = float(model.get("walltime_base_min", 30)) + n_atoms * per_atom
    max_walltime = model.get("max_walltime")
    if max_walltime:
        try:
            minutes = min(minutes, _walltime_to_minutes(max_walltime))
        except (ValueError, AttributeError):
            pass
    return _format_walltime(minutes)


def auto_walltime_text(stage=None):
    """What auto-configured jobs get as walltime under the current config, in
    words: the default, or the per-atom rule when one is set; for a ``stage``
    with a walltime of its own, that as the most."""
    model = _resource_model()
    default = model.get("default_walltime", "1-00:00:00")
    per_atom = float(model.get("walltime_per_atom_min", 0) or 0)
    key = _STAGE_WALLTIME_KEYS.get(stage)
    own = model.get(key) if key else None
    if per_atom <= 0:
        return f"a walltime of {_stage_walltime(default, model, stage)}"
    text = (
        f"a walltime of {model.get('walltime_base_min', 30)} min + "
        f"{per_atom:g} min per atom"
    )
    caps = [c for c in (model.get("max_walltime"), own) if c]
    if caps:
        text += f" (at most {min(caps, key=lambda c: _walltime_to_minutes(str(c)))})"
    return text


def resolve_resources(resources, n_atoms, stage=None):
    """Return concrete :class:`JobResources`.

    If ``resources`` was flagged ``auto``, size cores/nodes and choose a walltime
    from ``n_atoms`` (falling back to the minimum allocation when the count is
    unknown); ``stage`` as for :func:`estimate_walltime`.
    """
    if not getattr(resources, "auto", False):
        return resources
    model = _resource_model()
    walltime = estimate_walltime(n_atoms, model, stage)
    if n_atoms:
        cores, nodes = estimate_cores_nodes(n_atoms)
        say(
            f"Auto-configured for {n_atoms} atoms "
            f"(~{estimate_memory_gb(n_atoms, model):.0f} GB est.): "
            f"{nodes} node(s) x {cores} core(s), walltime {walltime}."
        )
    else:
        cores, nodes = int(model["min_cores"]), 1
        say(
            f"Auto-configure: atom count unavailable, using minimum allocation, "
            f"walltime {walltime}."
        )
    return resources._replace(cores=cores, nodes=nodes, time=walltime, auto=False)


def resolve_single_node_resources(resources):
    """Concrete resources for a multi-threaded job that cannot span nodes.

    phono3py's conductivity runs are one OpenMP process whose memory is set by
    the q-point mesh (and, for LBTE, the collision matrix), not by the atom
    count, so the atom-based sizing of :func:`resolve_resources` does not apply.
    In auto mode this takes one whole node - every core as a thread, and with it
    the node's full memory - at the system's default walltime. A no-op when the
    resources were entered by hand.
    """
    if not getattr(resources, "auto", False):
        return resources
    model = _resource_model()
    cores = int(model["cores_per_node"])
    walltime = model.get("default_walltime", "1-00:00:00")
    say(
        f"Auto-configured a threaded job: 1 node x {cores} core(s) (the whole "
        f"node's memory), walltime {walltime}."
    )
    return resources._replace(cores=cores, nodes=1, time=walltime, auto=False)


def resolve_resources_for_poscar(resources, poscar_path, stage=None):
    """Auto-size ``resources`` from a POSCAR's atom count when in auto mode.

    A no-op (returns ``resources`` unchanged) when not in auto mode, so it is
    safe to call unconditionally right before writing INCAR/job scripts.
    ``stage`` as for :func:`estimate_walltime`.
    """
    if not getattr(resources, "auto", False):
        return resources
    # imported lazily to avoid a module-level import cycle
    import gogophono.tools.vasp_parse as vp

    try:
        n_atoms = vp.count_atoms(poscar_path)
    except Exception:
        n_atoms = None
    return resolve_resources(resources, n_atoms, stage)


def detect_python_environment():
    virtual_env = os.environ.get("VIRTUAL_ENV")
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    conda_prefix = os.environ.get("CONDA_PREFIX")
    python_exe = sys.executable

    # If a virtual environment is active, it takes priority
    if virtual_env:
        return {
            "env_type": "virtualenv",
            "env_name": Path(virtual_env).name,
            "env_path": virtual_env,
            "python_exe": python_exe,
        }

    # Otherwise fall back to conda
    if conda_env and conda_prefix:
        return {
            "env_type": "conda",
            "env_name": conda_env,
            "env_path": conda_prefix,
            "python_exe": python_exe,
        }

    # Last fallback: system Python
    return {
        "env_type": "system",
        "env_name": None,
        "env_path": None,
        "python_exe": python_exe,
    }


def validate_walltime(w):
    # Accepts:
    #   HH:MM:SS
    #   D-HH:MM:SS
    pattern = r"^(\d+-)?([0-1]?\d|2[0-3]):[0-5]\d:[0-5]\d$"
    return bool(re.match(pattern, w))


def walltime_to_hms(walltime):
    """Convert a SLURM-style walltime to the plain ``HH:MM:SS`` SGE wants.

    SLURM accepts ``D-HH:MM:SS``; SGE's ``h_rt`` takes hours:minutes:seconds with
    no day field, so the days are folded into the hours (``2-06:00:00`` becomes
    ``54:00:00``). A value already in ``HH:MM:SS`` is returned unchanged.
    """
    text = str(walltime).strip()
    days = 0
    if "-" in text:
        day_part, _, text = text.partition("-")
        try:
            days = int(day_part)
        except ValueError:
            return text
    parts = text.split(":")
    if len(parts) != 3:
        return text
    try:
        hours, minutes, seconds = (int(x) for x in parts)
    except ValueError:
        return text
    return f"{days * 24 + hours:02d}:{minutes:02d}:{seconds:02d}"


def prompt_job_resources():
    print("\n\n")
    # --- auto-configure cores/nodes/walltime from the number of atoms? ---
    # sizing per structure reduces out-of-memory failures and saves re-entering
    # the same walltime for every run
    while True:
        auto = (
            ask("Auto-configure job resources (cores, nodes, walltime)? (Y/n): ")
            .strip()
            .lower()
        )
        if auto in ("", "y", "yes"):
            walltime = _resource_model().get("default_walltime", "1-00:00:00")
            return JobResources(cores=0, time=walltime, nodes=0, auto=True)
        if auto in ("n", "no"):
            break
        print("Please answer 'y' or 'n'.")

    # --- walltime ---
    while True:
        walltime = ask("Enter walltime (HH:MM:SS or D-HH:MM:SS): ").strip()
        if validate_walltime(walltime):
            break
        print("Invalid format. Examples: 02:00:00 or 1-12:00:00")

    # --- cores ---
    while True:
        cores = ask("Enter number of cores: ").strip()
        if cores.isdigit() and int(cores) > 0:
            cores = int(cores)
            break
        print("Cores must be a positive integer")

    # --- nodes ---
    while True:
        nodes = ask("Enter number of nodes: ").strip()
        if nodes.isdigit() and int(nodes) > 0:
            nodes = int(nodes)
            break
        print("Nodes must be a positive integer")

    return JobResources(cores, walltime, nodes, auto=False)


# Largest array a scheduler accepts if it can't be asked and the system config
# does not say. SLURM's stock MaxArraySize is 1001, and an index must be BELOW
# it, so 1-1000 is the most one array can hold; SGE's stock max_aj_tasks is
# 75000.
DEFAULT_MAX_ARRAY_SIZE = {"SLURM": 1000, "SGE": 75000}

# scheduler query -> pattern for the limit in its output
_ARRAY_LIMIT_QUERIES = {
    "SLURM": (["scontrol", "show", "config"], r"^\s*MaxArraySize\s*=\s*(\d+)"),
    "SGE": (["qconf", "-sconf"], r"^\s*max_aj_tasks\s+(\d+)"),
}

_detected_array_limit = {}


def detect_max_array_size(scheduler):
    """Ask the scheduler for its job-array limit; None if it can't be asked.

    Works on the login node, where the workflow submits from. The answer is
    cached for the session. SLURM reports MaxArraySize, which the highest index
    must stay below, so an array 1..N holds at most MaxArraySize - 1 tasks. SGE
    reports max_aj_tasks directly, where 0 means no limit.
    """
    if scheduler in _detected_array_limit:
        return _detected_array_limit[scheduler]
    limit = None
    query = _ARRAY_LIMIT_QUERIES.get(scheduler)
    if query is not None:
        cmd, pattern = query
        try:
            out = sp.run(cmd, capture_output=True, text=True, timeout=15).stdout
        except (OSError, sp.SubprocessError):
            out = ""
        match = re.search(pattern, out or "", re.MULTILINE)
        if match:
            value = int(match.group(1))
            if scheduler == "SLURM":
                limit = value - 1 if value > 1 else None
            elif scheduler == "SGE":
                limit = value if value > 0 else sys.maxsize
    _detected_array_limit[scheduler] = limit
    return limit


def max_array_size():
    """The most tasks one job array may hold on the configured system.

    In order: hpc.max_array_size in workflow_config.yaml (an explicit override),
    then what the scheduler itself reports, then the scheduler's stock default.
    """
    try:
        config = get_config() or {}
    except Exception:
        config = {}
    value = (config.get("hpc") or {}).get("max_array_size")
    try:
        if value and int(value) > 0:
            return int(value)
    except (TypeError, ValueError):
        pass
    scheduler = config.get("type", "SLURM")
    detected = detect_max_array_size(scheduler)
    if detected:
        return detected
    return DEFAULT_MAX_ARRAY_SIZE.get(scheduler, 1000)


def array_chunks(n_tasks, max_size, throttle=None):
    """Split ``n_tasks`` array tasks into arrays the scheduler will accept.

    Returns ``[(offset, size, chunk_throttle), ...]``: each part is submitted as
    its own array 1..size, and its task i handles item ``offset + i``. A pair-
    displacement set easily runs past SLURM's stock 1000-task limit, and an
    over-sized array is rejected outright at submission.

    The parts queue side by side, so the concurrency cap is shared between them
    (rounded down, at least 1 each) - otherwise splitting would multiply how many
    single points run at once.
    """
    if n_tasks <= 0:
        return []
    max_size = max(1, int(max_size))
    n_parts = -(-n_tasks // max_size)  # ceiling division
    # spread the tasks evenly rather than leaving a small final part
    base, extra = divmod(n_tasks, n_parts)
    chunk_throttle = None
    if throttle and throttle > 0:
        chunk_throttle = max(1, throttle // n_parts)
    chunks, offset = [], 0
    for i in range(n_parts):
        size = base + (1 if i < extra else 0)
        chunks.append((offset, size, chunk_throttle))
        offset += size
    return chunks


# VASP 5.4.4 here is pure MPI, one rank per allocated core. Left unset, a
# threaded MKL/OpenBLAS (in VASP or in numpy/phonopy) may start a thread per
# visible core inside every rank, oversubscribing the allocation: a run then
# crawls with CPU time ~= wall time. The ARCHER script and the hand-written CSF3
# scripts this tool replaces already pinned these to 1.
_SINGLE_THREAD_EXPORTS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}

# placeholder for 'modules' meaning "already on PATH, nothing to load"
_NO_MODULE = "PATH"


def _modules_to_load(config):
    """Every module the job needs, in load order and without repeats.

    The python (anaconda) modules come first and the VASP builds' after, so the
    VASP toolchain - its compilers and MPI - is what ends up first on PATH. All
    of a program's modules are loaded, not only the first: a locally built VASP
    typically needs its compiler, MPI and HDF5 modules together. The ``PATH``
    placeholder (software already on PATH) loads nothing.
    """
    software = config.get("software") or {}
    order = ["anaconda", "vasp_std", "vasp_gam"]
    order += [name for name in software if name not in order]
    modules = []
    for name in order:
        for module in (software.get(name) or {}).get("modules") or []:
            module = str(module).strip()
            if module and module != _NO_MODULE and module not in modules:
                modules.append(module)
    return modules


def _environment_section(config):
    """Shell lines that set up a job's environment before python starts.

    Driven by the system's settings:

    * ``environment.module_purge: true`` starts with ``module purge``, for
      builds that must not inherit the login environment's modules;
    * every module under ``software`` is loaded (see :func:`_modules_to_load`);
    * the single-thread defaults are exported, then ``environment.exports``
      (written verbatim, so ``${LD_LIBRARY_PATH}:/my/lib`` appends); an export
      of a default's name replaces that default.
    """
    environment = config.get("environment") or {}
    lines = []
    if environment.get("module_purge"):
        lines += ["module purge", ""]
    lines += [f"module load {module}" for module in _modules_to_load(config)]

    exports = dict(_SINGLE_THREAD_EXPORTS)
    exports.update(
        {str(k): str(v) for k, v in (environment.get("exports") or {}).items()}
    )
    lines.append("")
    lines += [f"export {key}={value}" for key, value in exports.items()]
    return "\n".join(lines)


def _optional_directives(config, prefix, *lines):
    """The optional directive lines of a job header, one per line, blanks dropped.

    ``lines`` are directives the caller built (qos, job array; empty when not
    wanted); ``hpc.extra_directives`` are appended between them and the array
    line. Each extra entry is the directive's body (e.g.
    ``--distribution=block:block``); the scheduler's prefix (``#SBATCH`` /
    ``#$``) is added here.
    """
    entries = (config.get("hpc") or {}).get("extra_directives") or []
    extras = [f"{prefix} {str(entry).strip()}" for entry in entries]
    *leading, last = lines
    return "\n".join(line for line in [*leading, *extras, last] if line)


def write_job_script(
    job_type, job_name, cores, walltime, nodes, array_size=None, array_throttle=None
):
    config = get_config()
    system_name = get_system_name()

    # optional SLURM job-array directive ('#SBATCH --array=1-N%K'): used by the
    # phonon force step to run one displacement per array task, with K capping
    # how many tasks run at once. Empty string when not an array job.
    if array_size and array_size > 0:
        if array_throttle and array_throttle > 0:
            array_directive = f"#SBATCH --array=1-{array_size}%{array_throttle}"
        else:
            array_directive = f"#SBATCH --array=1-{array_size}"
    else:
        array_directive = ""

    if config["type"] == "SLURM":
        if system_name == "ARCHER":
            # Extract values from YAML
            account_name = config["job"]["account"]
            pe_name = config["hpc"]["parallel_environments"]
            # optional: omitted entirely on systems with no qos to request
            qos = config["hpc"].get("qos", "")
            anaconda_mod = config["software"]["anaconda"]["modules"][0]
            vasp_mod = config["software"]["vasp_std"]["modules"][0]

            # Detect active Python environment
            env_info = detect_python_environment()
            say(env_info)
            python_exe = env_info["python_exe"]
            if env_info["env_type"] == "virtualenv":
                activate_cmd = f"source {env_info['env_path']}/bin/activate"
            elif env_info["env_type"] == "conda":
                activate_cmd = f"conda activate {env_info['env_name']}"
            else:
                activate_cmd = ""

            # Build the script text
            script = f"""#!/bin/bash --login
#SBATCH --job-name={job_name}
#SBATCH --nodes={nodes}
#SBATCH --tasks-per-node={cores}
#SBATCH --time={walltime}
#SBATCH --account={account_name}
#SBATCH --partition={pe_name}
{f"#SBATCH --qos={qos}" if qos else ""}
{array_directive}

# Setup the job environment (this module needs to be loaded before any other modules).

module load epcc-job-env

export LD_LIBRARY_PATH=${{LD_LIBRARY_PATH}}:/work/e05/e05/shared/ske/VASP-6.2.0/lib

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Activate the environment
{activate_cmd}
# Run the workflow
{python_exe} {job_type}
# Optional cleanup
conda deactivate
"""
        else:
            say("Making job script for SLURM systems")

            # Extract values from YAML
            account_name = config["job"]["account"]
            pe_name = config["hpc"]["parallel_environments"]
            # multi-node jobs need a different partition where one is configured
            # (e.g. CSF4 "multicore" -> "multinode")
            pe_multinode = config["hpc"].get("parallel_environments_multinode")
            if nodes > 1 and pe_multinode:
                pe_name = pe_multinode
            # optional: omitted entirely on systems with no qos to request
            qos = config["hpc"].get("qos", "")

            # Detect active Python environment
            env_info = detect_python_environment()
            say(env_info)
            python_exe = env_info["python_exe"]
            if env_info["env_type"] == "virtualenv":
                activate_cmd = f"source {env_info['env_path']}/bin/activate"
            elif env_info["env_type"] == "conda":
                activate_cmd = f"source activate {env_info['env_name']}"
            else:
                activate_cmd = ""

            # cores is tasks-per-node; total MPI ranks span the requested nodes
            total_tasks = cores * nodes

            # Build the script text
            script = f"""#!/bin/bash --login
#SBATCH -N {nodes}
#SBATCH -n {total_tasks}
#SBATCH -t {walltime}
#SBATCH -p {pe_name}
#SBATCH -J {job_name}
#SBATCH -A {account_name}
{_optional_directives(config, "#SBATCH", f"#SBATCH --qos={qos}" if qos else "", array_directive)}

{_environment_section(config)}

# Activate the environment
{activate_cmd}
# Run the workflow
{python_exe} {job_type} {total_tasks}

# Optional cleanup
source deactivate
"""
        return script
    elif config["type"] == "SGE":
        say("Making job script for SGE")

        # NOTE: written to match the SGE scripts shipped in templates/ (see
        # SGE_template_script.sub). It has NOT been run against a live SGE
        # cluster - check the generated .sub before relying on a large batch.
        pe_name = config["hpc"]["parallel_environments"]

        env_info = detect_python_environment()
        say(env_info)
        python_exe = env_info["python_exe"]
        if env_info["env_type"] == "virtualenv":
            activate_cmd = f"source {env_info['env_path']}/bin/activate"
        elif env_info["env_type"] == "conda":
            activate_cmd = f"source activate {env_info['env_name']}"
        else:
            activate_cmd = ""

        # SGE's '-pe' asks for a total slot count and the parallel environment
        # decides how those are laid out, so there is no separate node request
        total_tasks = cores * nodes

        # job array: '-t 1-N', with '-tc K' capping how many run at once. The
        # index arrives as SGE_TASK_ID (run_phon_sp.py reads that as well as the
        # SLURM equivalent).
        array_lines = []
        if array_size and array_size > 0:
            array_lines.append(f"#$ -t 1-{array_size}")
            if array_throttle and array_throttle > 0:
                array_lines.append(f"#$ -tc {array_throttle}")
        sge_array = "\n".join(array_lines)

        script = f"""#!/bin/bash --login
#$ -cwd
#$ -pe {pe_name} {total_tasks}
#$ -N {job_name}
#$ -l h_rt={walltime_to_hms(walltime)}
{_optional_directives(config, "#$", sge_array)}

{_environment_section(config)}

# Activate the environment
{activate_cmd}
# Run the workflow
{python_exe} {job_type} {total_tasks}

# Optional cleanup
source deactivate
"""
        return script

    # an unrecognised scheduler must not fall through returning None: the caller
    # would write the literal "None" into a .sub file and submit that
    print(
        f"ERROR: unknown scheduler type {config['type']!r} for system "
        f"{system_name}; cannot write a job script."
    )
    return None


_WALLTIME_DIRECTIVE = re.compile(
    r"^#(?:SBATCH\s+(?:--time[= ]|-t\s+)|\$\s+-l\s+h_rt=)\s*(\S+)", re.MULTILINE
)


def walltime_minutes(walltime):
    """A ``D-HH:MM:SS`` / ``HH:MM:SS`` walltime in minutes."""
    return _walltime_to_minutes(str(walltime))


def format_walltime(minutes):
    """Minutes as a walltime: ``HH:MM:SS``, or ``D-HH:MM:SS`` from a day."""
    return _format_walltime(minutes)


def set_script_walltime(script_path, walltime):
    """Rewrite the walltime directive of a job script in place.

    SGE's ``h_rt`` gets the value as hours (see :func:`walltime_to_hms`).
    Returns False when the script has no walltime directive to change.
    """
    path = Path(script_path)
    text = path.read_text()
    match = _WALLTIME_DIRECTIVE.search(text)
    if match is None:
        return False
    value = walltime_to_hms(walltime) if "h_rt" in match.group(0) else walltime
    path.write_text(text[: match.start(1)] + value + text[match.end(1):])
    return True


def script_walltime(script_path):
    """The walltime a job script asks for (as written in it), or None."""
    try:
        text = Path(script_path).read_text(errors="replace")
    except OSError:
        return None
    match = _WALLTIME_DIRECTIVE.search(text)
    return match.group(1) if match else None


def _queue_key(folder):
    """How a job folder is matched against the queue: its real absolute path."""
    return os.path.normcase(os.path.realpath(os.path.abspath(folder)))


def _scheduler():
    """The configured scheduler type; SLURM when it cannot be read."""
    try:
        return (get_config() or {}).get("type", "SLURM")
    except Exception:
        return "SLURM"


def _user():
    import getpass

    try:
        return getpass.getuser()
    except Exception:
        return None


# squeue fields read by queue_rows, "|"-separated (job names cannot hold "|"
# in a gogophono script); %Z, the working directory, is not truncated when no
# width is given
_SQUEUE_FIELDS = ("id", "name", "state", "elapsed", "limit", "reason", "folder")
_SQUEUE_FORMAT = "%i|%j|%T|%M|%l|%R|%Z"


def queue_rows():
    """The user's SLURM jobs, as dicts (see ``_SQUEUE_FIELDS``), or None.

    Pending, running and completing jobs are all listed; a pending job array
    is one row. None means the queue could not be read - another scheduler,
    or squeue missing or failing - not that it is empty.
    """
    user = _user()
    if _scheduler() != "SLURM" or not user:
        return None
    try:
        result = sp.run(
            ["squeue", "-h", "-u", user, "-o", _SQUEUE_FORMAT],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, sp.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    rows = []
    for line in result.stdout.splitlines():
        parts = line.strip().split("|", len(_SQUEUE_FIELDS) - 1)
        if len(parts) == len(_SQUEUE_FIELDS) and parts[0]:
            rows.append(dict(zip(_SQUEUE_FIELDS, (x.strip() for x in parts))))
    return rows


def queued_jobs():
    """The user's jobs in the queue, as ``{job folder: [job ids]}``.

    A job's folder is the one it was submitted from, which for every gogophono
    job (see :func:`submit_job`) is the folder holding its job script. Only
    SLURM can be asked; None means the queue is unknown, not empty (see
    :func:`queue_rows`).
    """
    rows = queue_rows()
    if rows is None:
        return None
    jobs = {}
    for row in rows:
        if row["folder"]:
            jobs.setdefault(_queue_key(row["folder"]), []).append(row["id"])
    return jobs


def jobs_in(folder, queue):
    """The job ids from :func:`queued_jobs` running from ``folder`` ([] when
    none, or when the queue is unknown)."""
    if not queue:
        return []
    return queue.get(_queue_key(folder), [])


def _short_folder(folder, parts=3):
    """The last few parts of a job folder - enough to name the structure and
    stage (``SnSe_pnma/0_convergence_test``) without the long common prefix."""
    tail = Path(folder).parts[-parts:]
    return str(Path(*tail)) if tail else folder


def show_queue():
    """Print the user's jobs in the queue, without leaving the program.

    SLURM jobs are shown as a table with each job's folder; on SGE the output
    of ``qstat -u <user>`` is shown as it is. Returns False when the queue
    could not be read.
    """
    scheduler = _scheduler()
    if scheduler == "SGE":
        user = _user()
        try:
            result = sp.run(
                ["qstat", "-u", user or "*"],
                capture_output=True, text=True, timeout=30,
            )
        except (OSError, sp.SubprocessError) as exc:
            print(f"Could not read the queue ('qstat' failed: {exc}).")
            return False
        text = result.stdout.strip()
        print(text or "No jobs in the queue.")
        return result.returncode == 0

    rows = queue_rows()
    if rows is None:
        print(
            "Could not read the queue: 'squeue' is not available here (the queue "
            "can only be read on the cluster's login node)."
        )
        return False
    if not rows:
        print("No jobs in the queue.")
        return True
    heads = {"id": "job", "name": "name", "state": "state", "elapsed": "time",
             "limit": "limit", "reason": "reason / node", "folder": "folder"}
    shown = [dict(r, folder=_short_folder(r["folder"])) for r in rows]
    cols = list(_SQUEUE_FIELDS)
    widths = {c: max(len(heads[c]), *(len(r[c]) for r in shown)) for c in cols}
    print("  " + "  ".join(f"{heads[c]:<{widths[c]}}" for c in cols).rstrip())
    for r in shown:
        print("  " + "  ".join(f"{r[c]:<{widths[c]}}" for c in cols).rstrip())
    states = {}
    for r in rows:
        states[r["state"].lower()] = states.get(r["state"].lower(), 0) + 1
    tally = ", ".join(f"{n} {state}" for state, n in sorted(states.items()))
    print(f"\n  {len(rows)} job(s): {tally}")
    return True


def index_ranges(indices):
    """Sorted array indices as SLURM ranges: [1, 2, 3, 7, 9, 10] -> '1-3,7,9-10'."""
    parts, run = [], []
    for i in sorted(set(indices)):
        if run and i == run[-1] + 1:
            run.append(i)
            continue
        if run:
            parts.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
        run = [i]
    if run:
        parts.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return ",".join(parts)


def array_override_args(indices, throttle=None):
    """Submit-command options that run only array tasks ``indices`` of a job
    array script, overriding the range its header asks for.

    SLURM takes any list (``--array=3,7-9%K``). SGE's ``-t`` takes one range, so
    there the span from the first to the last index is run; the tasks in it
    that already finished find their result and stop at once.
    """
    indices = sorted(set(int(i) for i in indices))
    if not indices:
        return []
    if _scheduler() == "SGE":
        return ["-t", f"{indices[0]}-{indices[-1]}"]
    spec = index_ranges(indices)
    if throttle and throttle > 0 and len(indices) > throttle:
        spec += f"%{throttle}"
    return [f"--array={spec}"]


# how each scheduler reports the ID of a job it queued: SLURM's sbatch says
# "Submitted batch job 123456", SGE's qsub 'Your job 123456 ("name") has been
# submitted' (or "Your job-array 123456.1-10:1 ...")
_JOB_ID_PATTERNS = (
    re.compile(r"Submitted batch job (\d+)"),
    re.compile(r"Your job(?:-array)? (\d+)"),
)


def parse_job_id(text):
    """The job ID in a submit command's reply, or None."""
    for pattern in _JOB_ID_PATTERNS:
        match = pattern.search(text or "")
        if match:
            return match.group(1)
    return None


def job_id_of(result):
    """The job ID in :func:`submit_job`'s result, or None when not known."""
    return result if isinstance(result, str) else None


def submit_job(job_path, extra_args=()):
    """Submit a job script from its own folder.

    Returns the scheduler's job ID (a string) when it was queued, True when it
    was queued but the reply named no ID, and False when it was refused - so
    ``result is not False`` tells a queued job, and :func:`job_id_of` its ID.

    ``extra_args`` are options put before the script name on the submit
    command line, where they override the script's own directives (e.g.
    :func:`array_override_args`).
    """
    # absolute path to job folder
    abs_path = Path(job_path).parent.absolute()
    # sbatch must run from the job folder so relative paths in the SLURM script
    # and its output land there. Remember the caller's cwd and restore it
    # afterwards - otherwise the process is left inside the job folder, which
    # breaks any relative paths the caller still holds (e.g. the phonopy menu's
    # auto-detected optimisation path) and drifts subsequent batch submissions.
    prev_cwd = os.getcwd()
    os.chdir(abs_path)
    # find job script name
    job_name = Path(job_path).name
    # the submit command follows the scheduler: sbatch on SLURM, qsub on SGE.
    # Defaults to sbatch when the system's type cannot be read.
    try:
        scheduler = (get_config() or {}).get("type", "SLURM")
    except Exception:
        scheduler = "SLURM"
    submit_cmd = "qsub" if scheduler == "SGE" else "sbatch"
    try:
        result = sp.run(
            [submit_cmd, *extra_args, job_name],
            check=True, capture_output=True, text=True,
        )
        # Always report a queued job (via print, not say) so the user gets
        # confirmation even in the default silent mode. submit_job is the single
        # choke point for every submission (convergence, optimise, reoptimise,
        # gas conformer), so this one line covers them all. Inside a batch loop
        # the output.progress proxy routes this above the tqdm bar.
        submit_msg = result.stdout.strip()
        # sbatch prints e.g. "Submitted batch job 123456"; surface the id if present
        detail = f" ({submit_msg})" if submit_msg else ""
        print(f"QUEUED: {job_path}{detail}")
        return parse_job_id(submit_msg) or True
    except FileNotFoundError:
        print(
            f"Error submitting job: '{submit_cmd}' not found. Is this a "
            f"{scheduler} system with its scheduler on PATH?"
        )
        return False
    except sp.CalledProcessError as e:
        print("Error submitting job:")
        print(e.stderr)
        return False
    finally:
        os.chdir(prev_cwd)
