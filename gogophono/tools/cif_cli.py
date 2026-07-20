"""Command-line interface for the CIF hydrogen tools.

Run the hydrogen addition / tidy and an equivalence check straight from the
terminal, without opening the interactive menu::

    gogophono-cif tidy  <folder> [--symmetrise]
    gogophono-cif add   <file.cif> [--out OUT] [--symmetrise]
    gogophono-cif check <original.cif> <tidied.cif>

Also runnable as ``python -m gogophono.tools.cif_cli ...`` without installing the
console script. Heavy imports (pymatgen etc.) are done inside the handlers so
``--help`` stays fast.

``--symmetrise`` reduces each output to its space group (this standardises the
cell, so it may no longer overlay the input); the default keeps the input's exact
coordinates. ``check`` compares two CIFs for crystallographic equivalence in a
way that ignores origin/setting differences, which is how you verify a symmetrised
output when a plain coordinate overlay won't line up.
"""

import argparse
import sys


def _cmd_tidy(args):
    from gogophono.tools.common_file_conversion import tidy_cifs

    tidy_cifs(args.folder, symmetrise=args.symmetrise)
    return 0


def _cmd_add(args):
    from gogophono.tools.common_file_conversion import add_hydrogens_to_cif

    out = add_hydrogens_to_cif(args.cif, out_path=args.out, symmetrise=args.symmetrise)
    if not out:
        print(
            "No output written (nothing to add, no engine available, or the "
            "result was rejected -- see messages above)."
        )
        return 1
    print(out)
    return 0


def compare_cifs(original, tidied):
    """Report whether ``tidied`` is the same crystal as ``original`` (plus added H).

    Uses pymatgen's StructureMatcher, which matches structures up to translation,
    rotation and origin/setting -- so it works even when a symmetrised output no
    longer overlays the input by raw coordinates. Returns 0 on a match, 2 on a
    mismatch. The heavy-atom frameworks are compared (compositions differ once H
    are added), alongside space group, volume and H count as quick sanity checks.
    """
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    orig = Structure.from_file(str(original))
    tidy = Structure.from_file(str(tidied))

    def sg(structure):
        try:
            return SpacegroupAnalyzer(structure, 0.01).get_space_group_symbol()
        except Exception:
            return "?"

    def n_h(structure):
        return sum(1 for a in structure if a.specie.symbol == "H")

    print(
        f"original : {sg(orig):>12}  {len(orig):>4} atoms  {n_h(orig):>3} H  "
        f"V={orig.volume:.2f}"
    )
    print(
        f"tidied   : {sg(tidy):>12}  {len(tidy):>4} atoms  {n_h(tidy):>3} H  "
        f"V={tidy.volume:.2f}"
    )
    print(f"hydrogens added: {n_h(tidy) - n_h(orig)}")

    # compare the heavy-atom frameworks (H differ, and StructureMatcher needs a
    # matching reduced composition).
    heavy_orig, heavy_tidy = orig.copy(), tidy.copy()
    heavy_orig.remove_species(["H"])
    heavy_tidy.remove_species(["H"])

    sm = StructureMatcher()
    match = sm.fit(heavy_orig, heavy_tidy)
    rms = sm.get_rms_dist(heavy_orig, heavy_tidy)
    print(f"heavy framework matches original: {match}")
    if rms is not None:
        print(f"heavy-atom RMS / max displacement: {rms[0]:.4f} / {rms[1]:.4f}")

    volume_ok = abs(orig.volume - tidy.volume) < 1e-3 * orig.volume
    ok = bool(match) and volume_ok
    print(
        "VERDICT:",
        "OK -- same crystal, hydrogens added."
        if ok
        else "MISMATCH -- heavy framework or cell differs; inspect the output.",
    )
    return 0 if ok else 2


def _cmd_check(args):
    return compare_cifs(args.original, args.tidied)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="gogophono-cif",
        description="Add missing hydrogens to molecular-crystal CIFs and verify results.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tidy = sub.add_parser(
        "tidy", help="add missing hydrogens to every CIF found under a folder"
    )
    p_tidy.add_argument("folder", help="folder to scan recursively for CIFs")
    p_tidy.add_argument(
        "--symmetrise",
        action="store_true",
        help="reduce each output to its space group (standardises the cell)",
    )
    p_tidy.set_defaults(func=_cmd_tidy)

    p_add = sub.add_parser("add", help="add missing hydrogens to a single CIF")
    p_add.add_argument("cif", help="input CIF")
    p_add.add_argument(
        "--out", default=None, help="output path (default: <stem>_H.cif beside input)"
    )
    p_add.add_argument(
        "--symmetrise",
        action="store_true",
        help="reduce the output to its space group (standardises the cell)",
    )
    p_add.set_defaults(func=_cmd_add)

    p_check = sub.add_parser(
        "check",
        help="verify a tidied CIF is the same crystal as the original "
        "(origin/setting-independent)",
    )
    p_check.add_argument("original", help="original CIF")
    p_check.add_argument("tidied", help="tidied (hydrogenated) CIF")
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
