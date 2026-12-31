"""CIF / POSCAR inference and traceable benchmark replays."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .dataset import hosts, structure
from .export import export_candidates
from .model import rank_sites
from .structure import read_crystal


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="vacancyrank", description="Choose which oxygen vacancy to calculate first."
    )
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("rank", "replay"):
        p = sub.add_parser(
            name,
            help="Rank a local ordered crystal"
            if name == "rank"
            else "Replay a held-out benchmark example",
        )
        if name == "rank":
            p.add_argument("crystal", type=Path)
            p.add_argument(
                "--export", type=Path, help="New directory for unrelaxed vacancy POSCARs"
            )
            p.add_argument("--top", type=int, help="Number to export (default 1)")
            p.add_argument(
                "--symprec",
                type=float,
                default=0.001,
                help="spglib symmetry tolerance, in angstrom",
            )
        else:
            p.add_argument("formula", help="Exact source formula (quote parentheses)")
        p.add_argument("--charge", "-q", type=int, choices=[0, 1, 2], required=True)
        p.add_argument("--json", action="store_true", help="Emit JSON on stdout")
    args = cli.parse_args(argv)
    try:
        if args.command == "rank":
            if args.top is not None and not args.export:
                raise ValueError("--top requires --export.")
            atoms = read_crystal(args.crystal)
            result = rank_sites(atoms, args.charge, symprec=args.symprec)
            if args.export:
                export_candidates(atoms, result, args.export, 1 if args.top is None else args.top)
                print(
                    "Written unrelaxed geometries. Charge is not set by a POSCAR.", file=sys.stderr
                )
        else:
            h = hosts().get(args.formula)
            if h is None:
                raise ValueError(f"{args.formula} is not in this benchmark.")
            q = str(args.charge)
            if q not in h["energies"]:
                raise ValueError(
                    "No complete labels. Available charges: " + ", ".join(h["energies"])
                )
            atoms, sites = structure(h)
            result = rank_sites(atoms, args.charge, sites)
            dft = dict(zip(h["sites"], h["energies"][q], strict=True))
            result.update(formula=args.formula, space_group=h["space_group"])
            for row in result["ranking"]:
                row["dft_relative_eV"] = dft[row["site"]]
    except (
        OSError,
        ValueError,
        RuntimeError,
        IndexError,
        TypeError,
        KeyError,
        AssertionError,
    ) as error:
        cli.error(str(error) or "Check structure format and occupancies.")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    print(
        f"{result['system']}  q={args.charge:+d}  |  fold {result['fold']}  |  {result['members']} networks"
    )
    replay = args.command == "replay"
    print("site   index   mult.   relative (eV)   votes" + ("    DFT Δ (eV)" if replay else ""))
    for s in result["ranking"]:
        ref = f"     {s['dft_relative_eV']:9.4f}" if replay else ""
        print(
            f"{s['site']:<6}{s['index']:6d}{s['multiplicity']:8d}{s['relative_score_eV']:16.4f}{s['first_votes']:8d}{ref}"
        )
    if len(result["ranking"]) == 1:
        print("Only one inequivalent site. No ranking decision.", file=sys.stderr)
    print("Zero-based atom indices. Within-group scores only. Verify by DFT.", file=sys.stderr)
    return 0
