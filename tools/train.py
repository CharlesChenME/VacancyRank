"""Train the five grouped folds on CPU. Defaults write only under runs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vacancyrank.dataset import groups
from vacancyrank.fit import fit
from vacancyrank.metrics import evaluate, report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/local"))
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    keys, items = groups()
    model = fit(keys, items)
    metrics = report(evaluate(items, model))
    (out / "weights.json").write_text(
        json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n"
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics["all"], indent=2))
