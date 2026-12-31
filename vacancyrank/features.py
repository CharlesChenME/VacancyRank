"""Local descriptors. Only the pristine geometry and element identities enter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers, covalent_radii

from .structure import check_cell, neighbours

ELEMENTS = json.loads((Path(__file__).parent / "data" / "elements.json").read_text())
CHI = np.zeros(len(covalent_radii))
for key, value in ELEMENTS.items():
    CHI[atomic_numbers[key]] = value

# A simple oxide prior. For charge neutrality, rescale all non-O proxies
# uniformly inside each cell. No site charges are fitted or read from DFT.
VALENCE = {
    "Ag": 1,
    "Al": 3,
    "As": 5,
    "Au": 1,
    "B": 3,
    "Ba": 2,
    "Be": 2,
    "Bi": 3,
    "Ca": 2,
    "Cd": 2,
    "Ce": 4,
    "Cr": 6,
    "Cs": 1,
    "Cu": 1,
    "Ga": 3,
    "Ge": 4,
    "Hf": 4,
    "Hg": 2,
    "In": 3,
    "K": 1,
    "La": 3,
    "Li": 1,
    "Mg": 2,
    "Mo": 6,
    "Na": 1,
    "Nb": 5,
    "O": -2,
    "Pb": 2,
    "Pd": 2,
    "Pt": 4,
    "Rb": 1,
    "Re": 7,
    "Sb": 5,
    "Sc": 3,
    "Si": 4,
    "Sn": 4,
    "Sr": 2,
    "Ta": 5,
    "Ti": 4,
    "Tl": 1,
    "V": 5,
    "W": 6,
    "Y": 3,
    "Zn": 2,
    "Zr": 4,
}
CUTOFF = 8.0


def proxy_charges(atoms):
    outside = sorted(set(atoms.get_chemical_symbols()) - set(VALENCE))
    if outside:
        raise ValueError(f"Elements outside the fitted domain: {', '.join(outside)}")
    charges = np.zeros_like(CHI)
    for k, v in VALENCE.items():
        charges[atomic_numbers[k]] = v
    total = charges[atoms.numbers]
    charges[charges > 0] *= -total[total < 0].sum() / total[total > 0].sum()
    return charges


def local_features(atoms, index, charges):
    z, v, r = neighbours(atoms, index, CUTOFF)
    c = z != 8
    if not c.any() or c.all() or r.min() < 0.7:
        raise ValueError("Check geometry. Need O and non-O neighbors within 8 Å and no clashes.")
    chi = CHI[z]
    q = charges[z]
    rad = covalent_radii[z]
    unit = v / r[:, None]
    rel = r / (rad + covalent_radii[8])
    # Continuous coordination proxy and a radially tapered Coulomb proxy.
    switch = np.clip((1.55 - rel) / 0.55, 0.0, 1.0)
    weight = switch**2 * (3 - 2 * switch) * c
    n = weight.sum()
    if n < 1e-4:
        raise ValueError("No plausible non-O coordination. Check units/structure.")
    w = weight / n
    result = {
        "coord": n,
        "nearest_cation": r[c].min(),
        "nearest_oxygen": r[~c].min(),
        "shortest_scaled": rel[c].min(),
        "asymmetry": np.linalg.norm(w @ unit),
        "angular_anisotropy": np.linalg.norm((unit.T * w) @ unit - np.eye(3) / 3),
        "valence_proxy_sum": float(weight @ q),
        "volume_per_atom": atoms.get_volume() / len(atoms),
        "oxygen_fraction": np.mean(atoms.numbers == 8),
    }
    for key, f in (
        ("r", r),
        ("relative", rel),
        ("valence", q),
        ("radius", rad),
        ("chi", chi),
        ("Z", z),
    ):
        avg = w @ f
        result[f"{key}_mean"] = avg
        result[f"{key}_std"] = np.sqrt(w @ ((f - avg) ** 2))
    for scale in (3.0, 5.0, 8.0):
        taper = 0.5 * (1 + np.cos(np.pi * np.minimum(r / scale, 1.0)))
        result[f"potential_{int(scale)}"] = float((q / r) @ taper)
        result[f"oxygen_{int(scale)}"] = float(taper @ (~c))
    for center in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        g = np.exp(-0.5 * ((r - center) / 0.32) ** 2)
        result[f"shell_{center}_cations"] = float(g @ c)
        result[f"shell_{center}_oxygen"] = float(g @ (~c))
        result[f"shell_{center}_charge"] = float(g @ q)
        result[f"shell_{center}_polarity"] = float(g @ (c * (CHI[8] - chi)))
    return {k: float(v) for k, v in result.items()}


def featurize(atoms, sites):
    check_cell(atoms)
    charges = proxy_charges(atoms)
    return [local_features(atoms, s.index, charges) for s in sites]
