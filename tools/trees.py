"""Extra Trees baseline using the exact same descriptors and folds as VacancyRank."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from vacancyrank.dataset import N_FOLDS, groups
from vacancyrank.fit import pair_data
from vacancyrank.metrics import assess, evaluate, interval
from vacancyrank.model import checkpoint


def pair_features(x, i, j):
    return np.hstack([x[i], x[j], x[i] - x[j]])


def score(model, x):
    """Antisymmetrize predicted differences and average over opponents."""
    pairs = np.asarray(list(combinations(range(len(x)), 2)))
    i, j = pairs.T
    z = np.vstack([pair_features(x, i, j), pair_features(x, j, i)])
    a, b = np.split(model.predict(z), 2)
    differences = np.zeros((len(x), len(x)))
    differences[i, j] = (a - b) / 2
    values = (differences - differences.T).mean(axis=1)
    return values - values.min()


def benchmark(out):
    from sklearn import __version__
    from sklearn.ensemble import ExtraTreesRegressor

    out.mkdir(exist_ok=True, parents=True)
    _, items = groups()
    rows = evaluate(items, checkpoint())
    output = []
    for fold in range(N_FOLDS):
        for charge in range(3):
            train = [g for g in items if g.fold != fold and g.q == charge]
            test = [k for k, g in enumerate(items) if g.fold == fold and g.q == charge]
            assert not ({g.system for g in train} & {items[k].system for k in test})
            x = np.vstack([g.x for g in train])
            i, j, _, target, w = pair_data(train)
            both = np.vstack([pair_features(x, i, j), pair_features(x, j, i)])
            reg = ExtraTreesRegressor(
                n_estimators=128, max_features=0.33, random_state=42, n_jobs=2
            )
            reg.fit(both, np.r_[target, -target], sample_weight=np.r_[w, w])
            # Use one thread for the tiny 2-4 site test groups.
            reg.n_jobs = 1
            for k in test:
                g = items[k]
                values = score(reg, g.x)
                rows[k]["methods"]["trees"] = assess(g.y, values)
                for name, v in zip(g.sites, values, strict=True):
                    output.append([g.formula, charge, g.system, fold, name, round(v, 8)])
        print(f"Completed fold {fold}", flush=True)
    metrics = np.mean([r["methods"]["trees"] for r in rows], axis=0)
    names = ["top1", "regret_eV", "within_50meV", "top2", "top2_regret_eV"]
    info = {
        "sklearn": __version__,
        "n": len(rows),
        "metrics": dict(zip(names, metrics.round(7).tolist(), strict=True)),
        "network_vs_trees_95ci": interval(rows, "trees"),
    }
    with (out / "trees.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["formula", "q", "system", "fold", "site", "trees_relative_eV"])
        writer.writerows(output)
    print(json.dumps(info, indent=2))
    (out / "trees.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/trees"))
    benchmark(parser.parse_args().out)
