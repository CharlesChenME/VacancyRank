"""Small charge-conditioned scorer. Inference uses only NumPy."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from .dataset import DATA, fold_of, system_id
from .features import featurize
from .structure import oxygen_sites


def standardize(x, state):
    return np.clip((x - np.asarray(state["mean"])) / np.asarray(state["scale"]), -5, 5)


def forward(x, params):
    for layer in params[:-1]:
        x = np.tanh(x @ np.asarray(layer["w"]) + np.asarray(layer["b"]))
    return x @ np.asarray(params[-1]["w"])


def predict(x, charge, fold):
    xs = standardize(x, fold)
    raw = np.array([forward(xs, p)[:, charge] for p in fold["ensemble"]])
    mean = raw.mean(axis=0)
    return mean - mean.min(), raw


@lru_cache(maxsize=1)
def checkpoint():
    return json.loads((DATA / "weights.json").read_text())


def rank_sites(atoms, charge, sites=None, symprec=1e-3):
    """Score one host at one fixed charge. Smaller scores rank earlier."""
    if type(charge) is not int or charge not in (0, 1, 2):
        raise ValueError("charge must be 0, 1 or 2")
    if sites is None:
        sites = oxygen_sites(atoms, symprec)
    if not sites or len({s.index for s in sites}) != len(sites):
        raise ValueError("Provide at least one distinct oxygen site.")
    key = system_id(atoms.get_chemical_symbols())
    split = fold_of(key)
    state = checkpoint()
    env = featurize(atoms, sites)
    x = np.array([[r[k] for k in state["features"]] for r in env])
    y, raw = predict(x, charge, state["folds"][split])
    order = np.argsort(y, kind="stable")
    delta = raw - raw[:, order[:1]]
    rows = [
        dict(
            site=sites[i].label,
            index=sites[i].index,
            multiplicity=sites[i].multiplicity,
            fractional=(atoms.get_scaled_positions()[sites[i].index]).round(8).tolist(),
            relative_score_eV=round(float(y[i]), 7),
            gap_sd_eV=round(float(delta[:, i].std()), 7),
            first_votes=int((raw.argmin(1) == i).sum()),
        )
        for i in order
    ]
    return dict(system=key, charge=charge, fold=split, members=len(raw), ranking=rows)
