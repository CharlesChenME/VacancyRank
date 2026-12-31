"""Periodic geometry and symmetry. All public atom indices are zero-based."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from ase import Atoms


@dataclass(frozen=True)
class Site:
    label: str
    index: int
    multiplicity: int


def check_cell(atoms: Atoms) -> None:
    if (
        not all(atoms.pbc)
        or not np.isfinite(atoms.cell.array).all()
        or abs(np.linalg.det(atoms.cell.array)) < 1e-6
    ):
        raise ValueError("An ordered, three-dimensional periodic crystal is required.")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("Non-finite coordinates.")
    if 8 not in atoms.numbers or len(set(atoms.numbers)) < 2:
        raise ValueError("Expected oxygen and at least one other element.")
    if len(atoms) > 5000:
        raise ValueError("Use a smaller cell (up to 5000 atoms).")
    # ASE can represent mixed sites by keeping only the majority species.
    for occ in atoms.info.get("occupancy", {}).values():
        if len(occ) != 1 or abs(float(next(iter(occ.values()))) - 1.0) > 1e-6:
            raise ValueError(
                "Mixed or partial occupancies are unsupported. Supply an ordered model."
            )


def read_crystal(path: str | Path) -> Atoms:
    from ase.io import read

    path = Path(path)
    if path.suffix.lower() == ".cif":
        mode = "cif"
    elif path.suffix.lower() in {".vasp", ".poscar", ".contcar"} or path.name.upper() in {
        "POSCAR",
        "CONTCAR",
    }:
        mode = "vasp"
    else:
        raise ValueError("Supply one CIF or POSCAR (.vasp) file.")
    frames = read(path, index=":", format=mode)
    if len(frames) != 1:
        raise ValueError("Expected a single ordered structure.")
    check_cell(frames[0])
    return frames[0]


def oxygen_sites(atoms: Atoms, symprec: float = 1e-3) -> list[Site]:
    import spglib

    check_cell(atoms)
    if not np.isfinite(symprec) or not 0 < symprec <= 0.2:
        raise ValueError("symprec must lie in (0, 0.2] angstrom.")
    # Newer spglib builds can raise a typed exception instead of returning None.
    spglib_error = getattr(spglib, "SpglibError", ())
    try:
        ds = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), symprec=symprec
        )
    except spglib_error as exc:
        raise ValueError(
            f"Could not resolve symmetry. Check coordinates and symprec. {exc}"
        ) from exc
    if ds is None:
        raise ValueError("Could not resolve symmetry. Check coordinates, duplicates and symprec.")
    eq = ds.equivalent_atoms
    oxy = np.flatnonzero(atoms.numbers == 8)
    orbits = {}
    for i in oxy:
        orbits.setdefault(int(eq[i]), []).append(int(i))
    return [Site(f"O{j + 1}", ids[0], len(ids)) for j, ids in enumerate(orbits.values())]


def neighbours(atoms: Atoms, index: int, cutoff: float):
    """Vectors to every periodic image in a sphere, even for skew cells.

    For any vector inside the sphere its ith fractional coordinate is bounded
    by cutoff times the norm of inverse-cell column i. Wrapping about zero
    before enumerating translations keeps the box small.
    """
    if not (0 <= index < len(atoms)) or atoms.numbers[index] != 8:
        raise ValueError("Expected an oxygen centre.")
    cell = atoms.cell.array
    inv = np.linalg.inv(cell)
    delta = (atoms.positions - atoms.positions[index]) @ inv
    delta -= np.rint(delta)
    bound = cutoff * np.linalg.norm(inv, axis=0)
    if (bound > 24).any() or np.prod(2 * np.floor(bound + 0.5) + 1) * len(atoms) > 1_500_000:
        raise ValueError("Extremely skew or small cell. Please reduce the basis.")
    ext = np.floor(bound + 0.5).astype(int)
    offsets = np.array(list(product(*(range(-n, n + 1) for n in ext))))
    df = delta[None, :, :] + offsets[:, None, :]
    rows = np.nonzero(np.all(np.abs(df) <= bound + 1e-10, axis=-1))
    vec = df[rows] @ cell
    dist = np.linalg.norm(vec, axis=1)
    if np.count_nonzero(dist < 1e-5) != 1:
        raise ValueError("Overlapping oxygen or duplicated sites.")
    use = np.flatnonzero((dist > 1e-5) & (dist < cutoff))
    use = use[np.argsort(dist[use], kind="stable")]
    return atoms.numbers[rows[1][use]], vec[use], dist[use]
