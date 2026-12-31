"""Data access and deterministic folds, shared by the demo and the benchmark."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from ase import Atoms

from .features import featurize
from .structure import Site

DATA = Path(__file__).parent / "data"
N_FOLDS = 5


def system_id(symbols):
    return "-".join(sorted(set(symbols)))


def fold_of(system):
    return int(hashlib.sha256(system.encode()).hexdigest()[:10], 16) % N_FOLDS


@lru_cache(maxsize=1)
def hosts():
    with gzip.open(DATA / "hosts.json.gz", "rt") as file:
        return json.load(file)


def structure(host):
    atoms = Atoms(host["symbols"], scaled_positions=host["xyz"], cell=host["cell"], pbc=True)
    sites = [Site(s, *v) for s, v in host["sites"].items()]
    return atoms, sites


@dataclass
class Group:
    formula: str
    system: str
    q: int
    sites: list[str]
    x: np.ndarray
    y: np.ndarray

    @property
    def fold(self):
        return fold_of(self.system)


def groups():
    keys = None
    items = []
    for f, h in hosts().items():
        atoms, sites = structure(h)
        values = featurize(atoms, sites)
        if keys is None:
            keys = list(values[0])
        x = np.array([[r[k] for k in keys] for r in values])
        for q, y in h["energies"].items():
            items.append(
                Group(f, system_id(h["symbols"]), int(q), list(h["sites"]), x, np.array(y))
            )
    return keys, items
