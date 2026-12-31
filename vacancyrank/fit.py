"""Fit differences within host/charge groups, never absolute formation energies."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .model import standardize

EPOCHS = 160
SEEDS = (7, 19, 43, 83, 127)
WIDTH = (32, 16)
RIDGE = 1.0


def pair_data(groups):
    left, right, heads, diff, weights = [], [], [], [], []
    offset = 0
    for g in groups:
        n = len(g.sites)
        for i, j in combinations(range(n), 2):
            left.append(offset + i)
            right.append(offset + j)
            heads.append(g.q)
            diff.append(g.y[i] - g.y[j])
            weights.append(2 / (n * (n - 1)))
        offset += n
    return tuple(np.asarray(z) for z in (left, right, heads, diff, weights))


def train_fold(groups, seeds=SEEDS, epochs=EPOCHS):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    x = np.vstack([g.x for g in groups])
    fold = {"mean": x.mean(0).tolist(), "scale": np.maximum(x.std(0), 1e-5).tolist()}
    x = standardize(x, fold)
    i, j, q, d, w = pair_data(groups)
    base = []
    for charge in range(3):
        m = q == charge
        diff = x[i[m]] - x[j[m]]
        rhs = diff.T * w[m]
        base.append(np.linalg.solve(rhs @ diff + RIDGE * np.eye(diff.shape[1]), rhs @ d[m]))
    fold["ridge"] = np.stack(base).T.tolist()
    inputs = torch.tensor(x, dtype=torch.float32)
    left, right, head = [torch.tensor(t, dtype=torch.long) for t in (i, j, q)]
    target, weights = [torch.tensor(t, dtype=torch.float32) for t in (d, w)]
    ensemble = []
    for seed in seeds:
        torch.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(x.shape[1], WIDTH[0]),
            nn.Tanh(),
            nn.Linear(*WIDTH),
            nn.Tanh(),
            nn.Linear(WIDTH[1], 3, bias=False),
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.009, weight_decay=0.025)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            out = network(inputs)
            predicted = out[left, head] - out[right, head]
            penalty = nn.functional.smooth_l1_loss(predicted, target, reduction="none", beta=0.20)
            loss = (weights * penalty).sum() / weights.sum()
            loss.backward()
            optimizer.step()
        # JSON stores weights only, in NumPy's matrix convention. No pickle.
        params = [
            dict(
                w=m.weight.detach().numpy().T.tolist(),
                b=m.bias.detach().numpy().tolist() if m.bias is not None else None,
            )
            for m in network
            if isinstance(m, nn.Linear)
        ]
        from .model import forward

        np.testing.assert_allclose(
            forward(x, params), network(inputs).detach().numpy(), atol=5e-6, rtol=5e-6
        )
        ensemble.append(params)
    fold["ensemble"] = ensemble
    return fold


def fit(keys, groups, seeds=SEEDS, epochs=EPOCHS):
    from .dataset import N_FOLDS

    states = []
    for k in range(N_FOLDS):
        train = [g for g in groups if g.fold != k]
        test = [g for g in groups if g.fold == k]
        if {g.system for g in train} & {g.system for g in test}:
            raise RuntimeError("System leakage")
        print(f"Fold {k} · {len(train)} train / {len(test)} held out", flush=True)
        states.append(train_fold(train, seeds, epochs))
    return dict(features=keys, seeds=seeds, epochs=epochs, folds=states)
