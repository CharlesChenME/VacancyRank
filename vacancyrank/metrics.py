"""Out-of-fold, decision-level metrics. One vote per (host, charge)."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .model import predict, standardize

METHODS = ("random", "coordination", "electrostatic", "ridge", "network")


def assess(y, score):
    y = np.asarray(y) - np.min(y)
    if score is None:
        # Exact expectation over uniformly random, without-replacement shortlists.
        top2 = np.mean([min(y[i], y[j]) for i, j in combinations(range(len(y)), 2)])
        hit2 = np.mean([min(y[i], y[j]) < 1e-9 for i, j in combinations(range(len(y)), 2)])
        return [
            float((y < 1e-9).mean()),
            float(y.mean()),
            float((y <= 0.05).mean()),
            float(hit2),
            float(top2),
        ]
    order = np.argsort(score, kind="stable")
    one = float(y[order[0]])
    two = float(y[order[:2]].min())
    return [float(one < 1e-9), one, float(one <= 0.05), float(two < 1e-9), two]


def evaluate(groups, state):
    features = state["features"]
    output = []
    for g in groups:
        fold = state["folds"][g.fold]
        yhat, seeds = predict(g.x, g.q, fold)
        baselines = {
            "random": None,
            "coordination": g.x[:, features.index("coord")],
            "electrostatic": g.x[:, features.index("potential_8")],
            "ridge": (standardize(g.x, fold) @ np.asarray(fold["ridge"]))[:, g.q],
            "network": yhat,
        }
        output.append(
            dict(
                formula=g.formula,
                system=g.system,
                q=g.q,
                fold=g.fold,
                sites=g.sites,
                y=g.y.tolist(),
                scores=yhat.tolist(),
                votes=np.bincount(seeds.argmin(1), minlength=len(g.y)).tolist(),
                methods={key: assess(g.y, score) for key, score in baselines.items()},
            )
        )
    return output


def summary(rows):
    results = {}
    for m in METHODS:
        v = np.asarray([r["methods"][m] for r in rows])
        results[m] = dict(
            zip(
                ("top1", "regret_eV", "within_50meV", "top2", "top2_regret_eV"),
                np.round(v.mean(0), 7).tolist(),
                strict=True,
            )
        )
    return dict(n=len(rows), systems=len({r["system"] for r in rows}), metrics=results)


def interval(rows, comparator, n_boot=2000):
    """Paired, chemistry-cluster percentile bootstrap, positive means improvement."""
    keys = sorted({r["system"] for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    sums = np.zeros((len(keys), 3))
    for r in rows:
        a, b = r["methods"]["network"], r["methods"][comparator]
        sums[index[r["system"]]] += [a[0] - b[0], b[1] - a[1], 1.0]
    rng = np.random.default_rng(42)
    samples = sums[rng.integers(len(keys), size=(n_boot, len(keys)))].sum(1)
    ci = np.percentile(samples[:, :2] / samples[:, 2:], [2.5, 97.5], axis=0).T
    return {"top1_gain": ci[0].round(6).tolist(), "regret_saved_eV": ci[1].round(6).tolist()}


def report(rows):
    return dict(
        all=summary(rows),
        by_charge={str(q): summary([r for r in rows if r["q"] == q]) for q in (0, 1, 2)},
        by_size={str(k): summary([r for r in rows if len(r["y"]) == k]) for k in (2, 3, 4)},
        paired_95ci={m: interval(rows, m) for m in METHODS[:-1]},
    )
