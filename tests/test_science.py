"""Protect the energy convention, fold boundary and published decisions."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from tools.prepare import parse_energies, screen
from tools.replay import policies
from vacancyrank.dataset import DATA, groups, hosts
from vacancyrank.fit import pair_data
from vacancyrank.metrics import assess, evaluate, report
from vacancyrank.model import checkpoint

ROOT = Path(__file__).resolve().parents[1]
BM = ROOT / "benchmarks"


def test_charges_can_be_in_any_order():
    def energy(x):
        return dict(
            formation_energy=x,
            energy_corrections={"pc term": 0.1, "alignment term": -0.04},
            is_shallow=False,
        )

    entry = {
        "atom_io": {"O": -1},
        "charges": [2, 0, 1],
        "defect_energies": [energy(3), energy(1), energy(2)],
    }
    doc = {
        "defect_energy_summary": {"defect_energies": {"Va_O1": entry}},
        "defect_details": {},
        "unusual_defects": {},
    }
    parsed = parse_energies(doc)
    assert sum(parsed["O1", 2][0]) == pytest.approx(3.06)
    assert sum(parsed["O1", 0][0]) == pytest.approx(1.06)
    entry["charges"] = [2, 2, 1]
    with pytest.raises(ValueError, match="Bad energy"):
        parse_energies(doc)


def test_missing_or_unreliable_site_excludes_entire_decision():
    host = hosts()["ZrO2"]
    records = {
        (n, 0): ([1.0, 0.0, 0.0], False, None, host["xyz"][idx])
        for n, (idx, _) in host["sites"].items()
    }
    ml = {("ZrO2", n, 0): 0.0 for n in host["sites"]}

    def flag():
        return screen("ZrO2", 0, host, records, ml)

    assert flag() == "kept"
    raw, _, _, coord = records["O2", 0]
    records["O2", 0] = (raw, False, ["flag"], coord)
    assert flag() == "flagged_by_source"
    records["O2", 0] = (raw, None, None, coord)
    assert flag() == "shallow_or_undetermined"
    del records["O2", 0]
    assert flag() == "missing_defect_energy"


def test_reference_audit():
    info = json.loads((BM / "audit.json").read_text())
    assert (
        hashlib.sha256(gzip.decompress((DATA / "hosts.json.gz").read_bytes())).hexdigest()
        == info["uncompressed_sha256"]
    )
    table = defaultdict(list)
    with (BM / "labels.csv").open() as stream:
        for r in csv.DictReader(stream):
            table[r["formula"], r["q"]].append(
                (
                    r["site"],
                    sum(float(r[k]) for k in ("raw_eV", "pc_eV", "alignment_eV")),
                    float(r["ml_table_eV"]),
                )
            )
    count = [0] * 3
    for (f, q), rows in table.items():
        labels, e, alt = zip(*rows, strict=True)
        assert list(labels) == list(hosts()[f]["sites"])
        np.testing.assert_allclose(np.array(e) - min(e), hosts()[f]["energies"][q], atol=1e-9)
        count[int(q)] += int(np.argmin(e) != np.argmin(alt))
    assert count == [0, 206, 157]
    assert len(table) == 1240


def test_random_expectation_and_energy_translation():
    r = assess([0.0, 0.04, 0.8], None)
    assert r == pytest.approx([1 / 3, 0.28, 2 / 3, 2 / 3, 0.04 / 3])
    assert assess([8.0, 9.0, 10.0], [2, 1, 3]) == [0, 1, 0, 1, 0]
    assert assess([0.0, 0.0, 0.1], None)[0] == pytest.approx(2 / 3)


@pytest.fixture(scope="module")
def benchmark():
    return groups()


def test_holdout_and_train_only_normalization(benchmark):
    keys, items = benchmark
    assert keys == checkpoint()["features"]
    assert len(items) == 1240 and len({g.formula for g in items}) == 601
    assert len({g.system for g in items}) == 519
    for k, fold in enumerate(checkpoint()["folds"]):
        train = [g for g in items if g.fold != k]
        test = [g for g in items if g.fold == k]
        assert {g.system for g in train}.isdisjoint({g.system for g in test})
        x = np.vstack([g.x for g in train])
        np.testing.assert_allclose(x.mean(0), fold["mean"], atol=1.0e-7)
        np.testing.assert_allclose(np.maximum(x.std(0), 1e-5), fold["scale"], atol=1.0e-7)
        assert pair_data(train)[-1].sum() == pytest.approx(len(train))


def test_replay_all_decisions(benchmark):
    rows = evaluate(benchmark[1], checkpoint())
    metrics = report(rows)
    original = json.loads((BM / "metrics.json").read_text())
    for method, stats in metrics["all"]["metrics"].items():
        assert stats == pytest.approx(original["all"]["metrics"][method], abs=1.0e-6)
    assert policies(rows) == json.loads((BM / "policy.json").read_text())["all"]
    assert policies(rows)["first"]["hits"] == 826
    probe = [r for r in rows if max(r["votes"]) == 5]
    assert len(probe) == 415 and policies(probe)["first"]["hits"] == 353


def test_tree_table_and_fold_comparison(benchmark):
    table = defaultdict(dict)
    with (BM / "trees.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = (r["formula"], int(r["q"]), int(r["fold"]))
            table[key][r["site"]] = float(r["trees_relative_eV"])
    values = []
    for g in benchmark[1]:
        score = table[g.formula, g.q, g.fold]
        values.append(assess(g.y, [score[n] for n in g.sites]))
    assert len(table) == 1240
    reference = json.loads((BM / "trees.json").read_text())["metrics"]
    assert np.mean(values, axis=0)[0] == pytest.approx(reference["top1"], abs=1.0e-6)


def test_offline_demo_matches_the_shipped_files(benchmark):
    text = (ROOT / "docs" / "data.js").read_text()
    content = json.loads(text.split("window.VR = ", 1)[1].strip().removesuffix(";"))
    assert set(content["geometry"]) == set(hosts())
    assert len(content["rows"]) == len(benchmark[1])
    for packed, r in zip(content["rows"], evaluate(benchmark[1], checkpoint()), strict=True):
        f, q, fold, s, y, votes = packed
        assert [f, q, fold] == [r["formula"], r["q"], r["fold"]]
        assert list(hosts()[f]["sites"]) == [f"O{i + 1}" for i in range(len(s))]
        np.testing.assert_allclose(s, r["scores"], atol=1.0e-7)
        assert votes == r["votes"] and y == r["y"]
