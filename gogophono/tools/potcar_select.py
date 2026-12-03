"""Pick VASP's recommended PAW potential for each element.

The recommendations are VASP's own tables
(https://vasp.at/wiki/Recommended_pseudopotentials), kept as pasted from the
wiki in ``gogophono/data/pseudopot_reference.txt``: to refresh them, paste the
new tables in. Each table starts with a heading such as
``Standard potentials (PBE, potpaw.64)``, followed by tab-separated rows of
element, potential, valence electrons and ENMAX.

Which table applies depends on three things:

* the potential **set** in the configured ``pot_dir`` (potpaw.54 or .64),
* its **functional** (PBE or LDA), and
* the **accuracy** chosen in the menu (:mod:`gogophono.io_menu.accuracy`).
  potpaw.64 offers standard, many unoccupied states (its GW table) and high
  accuracy (its reference table); potpaw.54 offers standard and high accuracy
  (its GW table - VASP gives no .54 reference table).

The set and functional are detected from ``pot_dir`` (:func:`detect_pot_set`).
The optional config keys ``pot_set`` and ``pot_functional`` override that
detection. When VASP gives no table, or no entry for an element, at the chosen
accuracy, the next table down is used (reference -> GW -> standard), and the
substitution is reported.
"""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from gogophono.io_menu.accuracy import (
    ACCURACY_NAMES,
    get_accuracy,
    get_overrides,
    seed_overrides,
)
from gogophono.io_menu.output import say

SUPPORTED_SETS = ("54", "64")
FUNCTIONALS = ("PBE", "LDA")

# VASP's own names for its tables, for messages
TABLE_NAMES = {"standard": "standard", "gw": "GW", "reference": "reference"}


def accuracy_options(pot_set):
    """The accuracy settings a set offers, in menu order.

    potpaw.64 has standard, GW and reference tables; potpaw.54 has no reference
    table, so its GW table *is* its high-accuracy option.
    """
    if pot_set.version == "54":
        return ("standard", "high")
    return ("standard", "gw", "high")


def table_chain(pot_set, accuracy):
    """The tables to look in for a setting on this set, best first.

    The later tables are fallbacks for an element (or a functional) the first
    one does not cover.
    """
    if accuracy == "high":
        if pot_set.version == "54":
            return ("gw", "standard")
        return ("reference", "gw", "standard")
    if accuracy == "gw":
        return ("gw", "standard")
    return ("standard",)

_HEADER = re.compile(
    r"^(Standard|GW|Reference) potentials \((PBE|LDA), potpaw\.(\d+)\)\s*$"
)
_HEADER_ACCURACY = {"Standard": "standard", "GW": "gw", "Reference": "reference"}
_ELEMENT = re.compile(r"^[A-Z][a-z]?$")

# a set's version, from the end of the folder name: potpaw_PBE.64, PBE_54, ...
_VERSION_IN_NAME = re.compile(r"[._-](\d{2})$")
# potentials first released in potpaw.64 (VASP wiki, "Available
# pseudopotentials"); finding one marks an unnamed folder as a .64 set
_MARKERS_64 = ("H_GW_new", "B_GW_new", "B_h_GW", "C_s_GW", "Yb_h", "Eu_h")
# LEXCH in a POTCAR header gives the functional it was generated with
_LEXCH = re.compile(r"LEXCH\s*=\s*(\w+)")
_LEXCH_FUNCTIONAL = {"PE": "PBE", "CA": "LDA", "91": "PW91"}


def reference_path():
    """The packaged copy of VASP's recommendation tables."""
    return files("gogophono") / "data" / "pseudopot_reference.txt"


def parse_reference(text):
    """Parse VASP's recommendation tables.

    Returns ``{(set, functional, accuracy): {element: (potential, valence,
    enmax)}}``, e.g. ``tables[("64", "PBE", "standard")]["Sn"] ==
    ("Sn_d", 14, 241.083)``. Prose between the tables is ignored; columns may be
    separated by tabs or spaces.
    """
    tables = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        header = _HEADER.match(line)
        if header:
            kind, functional, pot_set = header.groups()
            current = tables.setdefault(
                (pot_set, functional, _HEADER_ACCURACY[kind]), {}
            )
            continue
        if current is None or not line:
            continue
        if line.startswith("Element"):
            continue  # the column headings
        fields = line.split()
        try:
            if not _ELEMENT.match(fields[0]):
                raise ValueError
            current[fields[0]] = (fields[1], int(fields[2]), float(fields[3]))
        except (ValueError, IndexError):
            # prose after the rows: this table has ended
            current = None
    return tables


@lru_cache(maxsize=1)
def load_reference():
    """The packaged recommendation tables, parsed once."""
    tables = parse_reference(reference_path().read_text(encoding="utf-8"))
    if not tables:
        raise RuntimeError(
            f"No potential tables found in {reference_path()} - expected headings "
            "like 'Standard potentials (PBE, potpaw.64)'."
        )
    return tables


@dataclass(frozen=True)
class PotSet:
    """The potential set a ``pot_dir`` holds, and how that was worked out."""

    version: str  # "54" or "64": the recommendation tables used
    functional: str  # "PBE" or "LDA"
    notes: tuple = field(default=())

    @property
    def label(self):
        return f"{self.functional} potpaw.{self.version}"


def _functional_from_potcars(pot_dir):
    """Read the functional from LEXCH in a POTCAR in ``pot_dir``, or None."""
    for probe in ("H", "C", "O", "Si", "Li_sv"):
        potcar = pot_dir / probe / "POTCAR"
        try:
            with open(potcar, "r", errors="replace") as handle:
                for _, line in zip(range(200), handle):
                    match = _LEXCH.search(line)
                    if match:
                        return _LEXCH_FUNCTIONAL.get(match.group(1).upper())
        except OSError:
            continue
    return None


def _supported_version(version, notes):
    """Map a set's version onto the tables there are (54, 64)."""
    number = int(version)
    if number >= 64:
        if number > 64:
            notes.append(
                f"Potential set potpaw.{number} is newer than the recommendation "
                "tables; using the potpaw.64 recommendations."
            )
        return "64"
    if number < 54:
        notes.append(
            f"Potential set potpaw.{number} is older than the recommendation "
            "tables; using the potpaw.54 recommendations (some names may be "
            "missing from it)."
        )
    return "54"


@lru_cache(maxsize=16)
def detect_pot_set(pot_dir, pot_set=None, functional=None):
    """Work out which set (54/64) and functional (PBE/LDA) ``pot_dir`` holds.

    ``pot_set`` / ``functional`` are the optional config overrides and win when
    given. Otherwise the version is read from the end of the folder name
    (``potpaw_PBE.64``), or from potentials only .64 ships, and the functional
    from the folder name (``PBE``/``LDA``) or a POTCAR's LEXCH tag.
    """
    notes = []
    path = Path(str(pot_dir))
    name = path.name

    # --- version ---
    if pot_set not in (None, ""):
        # accept 64, "64", "potpaw.64"
        match = re.search(r"(\d+)$", str(pot_set).strip())
        if not match:
            raise ValueError(
                f"Config 'pot_set' must be a set number such as 54 or 64, not {pot_set!r}."
            )
        version = match.group(1)
        # an override left behind after pot_dir was changed is easy to miss
        named = _VERSION_IN_NAME.search(name)
        if named and named.group(1) != version:
            notes.append(
                f"Config 'pot_set: {pot_set}' overrides pot_dir '{pot_dir}', whose "
                f"name says potpaw.{named.group(1)}. Remove 'pot_set' if pot_dir "
                "was changed."
            )
    else:
        match = _VERSION_IN_NAME.search(name)
        if match:
            version = match.group(1)
        elif any((path / marker).is_dir() for marker in _MARKERS_64):
            version = "64"
        else:
            version = "54"
            notes.append(
                f"Could not tell the potential set from pot_dir '{pot_dir}'; using "
                "the potpaw.54 recommendations. Set 'pot_set' in the config to "
                "choose."
            )
    version = _supported_version(version, notes)

    # --- functional ---
    named = next((f for f in FUNCTIONALS if f in name.upper()), None)
    if functional not in (None, ""):
        chosen = str(functional).strip().upper()
        if named and named != chosen:
            notes.append(
                f"Config 'pot_functional: {functional}' overrides pot_dir "
                f"'{pot_dir}', whose name says {named}. Remove 'pot_functional' "
                "if pot_dir was changed."
            )
    elif "LDA" in name.upper():
        chosen = "LDA"
    elif "PBE" in name.upper():
        chosen = "PBE"
    else:
        chosen = _functional_from_potcars(path)
        if chosen is None:
            chosen = "PBE"
            notes.append(
                f"Could not tell the functional from pot_dir '{pot_dir}'; using the "
                "PBE recommendations. Set 'pot_functional' in the config to choose."
            )
    if chosen not in FUNCTIONALS:
        notes.append(
            f"VASP gives no recommendations for {chosen} potentials; using the PBE "
            "names, which the other sets share."
        )
        chosen = "PBE"

    return PotSet(version, chosen, tuple(notes))


def pot_set_from_config(config):
    """:func:`detect_pot_set` for a system's config block."""
    return detect_pot_set(
        str(config.get("pot_dir", "")),
        config.get("pot_set"),
        config.get("pot_functional"),
    )


def choose_potentials(elements, pot_set, accuracy, overrides=None):
    """Potential names for ``elements`` (in order).

    An element in ``overrides`` (``{element: potential}``, the hand-picked
    choices) gets that potential; the rest get VASP's recommendation. Returns
    ``(names, notes)``; ``notes`` lists every substitution made because VASP
    has no table, or no entry for an element, at the chosen accuracy. Elements
    in no table at all (e.g. Cf) fall back to the bare symbol.
    """
    overrides = overrides or {}
    tables = load_reference()
    wanted = table_chain(pot_set, accuracy)
    chain = [
        table
        for table in wanted
        if (pot_set.version, pot_set.functional, table) in tables
    ]
    notes = []
    if chain and chain[0] != wanted[0]:
        notes.append(
            f"VASP has no {TABLE_NAMES[wanted[0]]} table for {pot_set.label}; "
            f"using its {TABLE_NAMES[chain[0]]} potentials for "
            f"{ACCURACY_NAMES[accuracy]} instead."
        )

    names = []
    for element in elements:
        if element in overrides:
            names.append(overrides[element])
            continue
        for table in chain:
            entry = tables[(pot_set.version, pot_set.functional, table)].get(element)
            if entry:
                names.append(entry[0])
                if table != chain[0]:
                    notes.append(
                        f"{element}: no {TABLE_NAMES[chain[0]]} potential "
                        f"recommended for {pot_set.label}; using {entry[0]} "
                        f"({TABLE_NAMES[table]} table)."
                    )
                break
        else:
            names.append(element)
            notes.append(
                f"{element}: not in VASP's recommended potentials for "
                f"{pot_set.label}; using the plain '{element}' potential."
            )
    return names, notes


# notes already printed this session, so a batch does not repeat them
_reported = set()


def _report(notes):
    for note in notes:
        report_once(note)


def report_once(note, key=None):
    """Print ``note`` unless one with the same ``key`` (default: the note
    itself) was already printed this session. Returns True when printed."""
    key = note if key is None else key
    if key in _reported:
        return False
    _reported.add(key)
    print(note)
    return True


# --- INCAR functional vs POTCAR functional ---------------------------------

def potcar_functionals(potcar_path):
    """The functionals the potentials in a POTCAR were generated with.

    Read from each dataset's LEXCH line, so a POTCAR mixing sets shows up as
    more than one entry: ``{"PBE"}``, ``{"LDA"}``, ``{"PBE", "LDA"}``, ...
    """
    found = set()
    with open(potcar_path, "r", errors="replace") as handle:
        for line in handle:
            match = _LEXCH.search(line)
            if match:
                code = match.group(1).upper()
                found.add(_LEXCH_FUNCTIONAL.get(code, code))
    return found


def _is_true(value):
    return str(value).strip().strip(".").upper() in ("TRUE", "T")


def incar_functional(incar):
    """What an INCAR (a parsed dict) asks for: ``(family, description)``.

    ``family`` is ``"LDA"`` or ``"GGA"`` (GGA, meta-GGA and hybrids, which all
    want PBE potentials), or ``None`` when the INCAR sets no functional - VASP
    then uses the POTCAR's own, which always matches.
    """
    tags = {str(key).upper(): value for key, value in incar.items()}
    if _is_true(tags.get("LHFCALC", "")):
        return "GGA", "a hybrid functional (LHFCALC)"
    metagga = str(tags.get("METAGGA", "")).strip().upper()
    if metagga and metagga != "NONE":
        return "GGA", f"the meta-GGA METAGGA = {metagga}"
    xc = str(tags.get("XC", "")).strip().upper()
    if xc:
        if xc in ("CA", "LDA", "PZ"):
            return "LDA", f"LDA (XC = {xc})"
        return "GGA", f"XC = {xc}"
    gga = str(tags.get("GGA", "")).strip().upper()
    if gga:
        if gga == "CA":
            return "LDA", "LDA (GGA = CA)"
        return "GGA", f"GGA = {gga}"
    return None, None


def functional_mismatch(incar, potcar_set):
    """A warning when the INCAR's functional does not suit the POTCAR, else None.

    Follows VASP's advice: PBE potentials for PBE and every other GGA,
    meta-GGA and hybrid; LDA potentials only for LDA. ``potcar_set`` is
    :func:`potcar_functionals` of the POTCAR.
    """
    if len(potcar_set) > 1:
        return (
            "the POTCAR mixes potentials generated with different functionals "
            f"({', '.join(sorted(potcar_set))}). Rebuild it from one set."
        )
    if not potcar_set:
        return None
    potcar = next(iter(potcar_set))
    family, description = incar_functional(incar)
    if family == "GGA" and potcar == "LDA":
        return (
            f"the INCAR asks for {description}, but the POTCAR has LDA "
            "potentials. VASP recommends PBE potentials for GGA, meta-GGA and "
            "hybrid functionals: point pot_dir at a PBE set, or use LDA "
            "(GGA = CA) in the INCAR templates."
        )
    if family == "LDA" and potcar in ("PBE", "PW91"):
        return (
            f"the INCAR asks for {description}, but the POTCAR has {potcar} "
            "potentials. VASP recommends LDA potentials for LDA: point pot_dir "
            "at an LDA set, or remove GGA = CA from the INCAR templates."
        )
    return None


def potentials_for(elements, config):
    """The potential names to use for ``elements`` under the current settings.

    Uses the set/functional detected from ``config``, the accuracy chosen in
    the menu and any hand-picked potentials, and prints any substitution once
    per session.
    """
    load_config_overrides(config)
    pot_set = pot_set_from_config(config)
    accuracy = get_accuracy()
    overrides = get_overrides()
    names, notes = choose_potentials(elements, pot_set, accuracy, overrides)
    picked = [f"{el} -> {overrides[el]}" for el in elements if el in overrides]
    if picked:
        notes.append("Using hand-picked potentials: " + ", ".join(picked) + ".")
    _report(list(pot_set.notes) + notes)
    say(
        f"POTCAR ({pot_set.label}, {ACCURACY_NAMES[accuracy]}): "
        + ", ".join(names)
    )
    return names


# --- hand-picking potentials ------------------------------------------------

def parse_elements(text):
    """Element symbols from what the user typed, in order, without repeats.

    Accepts symbols separated by spaces or commas (``"Sn Se"``, ``"sn, se"``)
    or a formula (``"SnSe2"``, ``"SrTiO3"``). An all-lower-case word is read as
    one symbol (``"sn"`` -> ``"Sn"``).
    """
    found = []
    for token in re.split(r"[\s,;]+", text.strip()):
        if not token:
            continue
        if any(char.isupper() for char in token):
            symbols = re.findall(r"[A-Z][a-z]?", token)
        else:
            symbols = [re.sub(r"[^a-z]", "", token).capitalize()]
        for symbol in symbols:
            if symbol and symbol not in found:
                found.append(symbol)
    return found


_ZVAL = re.compile(r"ZVAL\s*=\s*([\d.]+)")
_ENMAX = re.compile(r"ENMAX\s*=\s*([\d.]+)")


def _potcar_header(potcar):
    """``(valence, enmax)`` from a single-element POTCAR's header (None if absent)."""
    zval = enmax = None
    try:
        with open(potcar, "r", errors="replace") as handle:
            for _, line in zip(range(80), handle):
                if zval is None and (match := _ZVAL.search(line)):
                    zval = float(match.group(1))
                if enmax is None and (match := _ENMAX.search(line)):
                    enmax = float(match.group(1))
                if zval is not None and enmax is not None:
                    break
    except OSError:
        pass
    return zval, enmax


def _potential_pattern(element):
    """Folder names that are potentials for ``element`` (see available_potentials)."""
    return re.compile(rf"^{re.escape(element)}(?:[_.\d].*)?$")


def config_overrides(config):
    """Read and check the config's optional ``pot_overrides`` block.

    It maps element symbols to potential folders in ``pot_dir``::

        pot_overrides:
          Sn: Sn_d_GW
          Se: Se

    Returns ``(overrides, notes)``. Entries that cannot be used (a symbol YAML
    read as something else, an empty name) are dropped with a note; a folder
    that is missing from ``pot_dir``, or does not look like that element's, is
    kept but noted, so building the POTCAR then fails or proceeds visibly.
    """
    raw = config.get("pot_overrides")
    if not raw:
        return {}, []
    if not isinstance(raw, dict):
        return {}, [
            "Config 'pot_overrides' should map elements to potentials (e.g. "
            "'Sn: Sn_d_GW' on its own line); ignoring it."
        ]
    pot_dir = Path(str(config.get("pot_dir", "")))
    overrides, notes = {}, []
    for element, name in raw.items():
        if not isinstance(element, str) or not _ELEMENT.match(element):
            # YAML 1.1 reads a bare No (nobelium) as false
            notes.append(
                f"Config 'pot_overrides': {element!r} is not an element symbol "
                "(quote symbols YAML reads as something else, e.g. 'No'); ignoring it."
            )
            continue
        if name is None or not str(name).strip():
            notes.append(f"Config 'pot_overrides': no potential given for {element}; ignoring it.")
            continue
        name = str(name).strip()
        if not _potential_pattern(element).match(name):
            notes.append(
                f"Config 'pot_overrides': {name} does not look like a potential for "
                f"{element} - check the entry."
            )
        if not (pot_dir / name / "POTCAR").is_file():
            notes.append(
                f"Config 'pot_overrides': {element} -> {name}, but {pot_dir / name} "
                "has no POTCAR; POTCARs with it will fail to build."
            )
        overrides[element] = name
    return overrides, notes


def load_config_overrides(config):
    """Seed the session's hand-picked potentials from the config, once.

    Called at startup, before the first POTCAR is built and when the Potentials
    menu opens; after that the menu's changes hold for the session. Returns the
    notes printed (empty after the first call).
    """
    overrides, notes = config_overrides(config)
    if seed_overrides(overrides):
        _report(notes)
        return notes
    return []


def available_potentials(pot_dir, element):
    """The potentials for ``element`` in ``pot_dir``: ``[(name, valence, enmax)]``.

    Every folder holding a POTCAR whose name is the symbol, or the symbol
    followed by ``_``, ``.`` or a digit (``Sn``, ``Sn_d``, ``Sn_d_GW``; ``H.5``,
    ``H1.25``) - so ``S`` does not pick up ``Sn`` or ``Se``. The plain symbol
    comes first, then the rest alphabetically.
    """
    pattern = _potential_pattern(element)
    try:
        entries = list(Path(pot_dir).iterdir())
    except OSError:
        return []
    found = []
    for entry in entries:
        potcar = entry / "POTCAR"
        if pattern.match(entry.name) and potcar.is_file():
            found.append((entry.name, *_potcar_header(potcar)))
    return sorted(found, key=lambda row: (row[0] != element, row[0]))
