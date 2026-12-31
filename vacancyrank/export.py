"""Write unrelaxed vacancy geometry only. Do not prescribe electronic settings."""

from __future__ import annotations

import json
from pathlib import Path

from ase.io import write


def export_candidates(atoms, result, folder: Path, top: int = 1) -> None:
    """Remove a single original O per candidate, always from a fresh host copy."""
    if not 1 <= top <= len(result["ranking"]):
        raise ValueError(f"--top must be between 1 and {len(result['ranking'])}.")
    if folder.exists():
        raise ValueError("Choose a new --export directory. Existing files are never overwritten.")
    folder.mkdir(parents=True, exist_ok=False)
    candidates = []
    for rank, row in enumerate(result["ranking"][:top], start=1):
        a = atoms.copy()
        idx = row["index"]
        if a[idx].symbol != "O":
            raise ValueError("The chosen atom is not oxygen.")
        del a[idx]
        filename = f"{rank:02d}-{row['site']}.vasp"
        write(folder / filename, a, format="vasp", sort=True, direct=True, vasp5=True)
        candidates.append(dict(row, file=filename))
    manifest = {
        "note": "Unrelaxed single vacancies. Charge is a ranking input only. Set electron count, supercell, spin, corrections and convergence settings separately. Indices refer to the zero-based input, before removal and sorting.",
        "host_atoms": len(atoms),
        "system": result["system"],
        "ranked_charge": result["charge"],
        "candidates": candidates,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
