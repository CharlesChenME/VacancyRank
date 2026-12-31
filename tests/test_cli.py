import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from vacancyrank.cli import main
from vacancyrank.model import rank_sites
from vacancyrank.structure import read_crystal

TI = Path(__file__).resolve().parents[1] / "examples" / "TiO2.cif"


def test_rank_and_export_are_reproducible(tmp_path, capsys):
    out = tmp_path / "ranked"
    args = ["rank", str(TI), "-q", "2", "--json", "--export", str(out), "--top", "2"]
    assert main(args) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert "Charge" in captured.err
    assert [s["site"] for s in result["ranking"]] == ["O3", "O2", "O1", "O4"]
    assert sum(s["first_votes"] for s in result["ranking"]) == 5
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["ranked_charge"] == 2
    assert len(manifest["candidates"]) == 2
    original = read_crystal(TI)
    for row in manifest["candidates"]:
        a = read_crystal(out / row["file"])
        assert len(a) == len(original) - 1
        assert sum(a.numbers == 8) == 95
        np.testing.assert_allclose(a.cell, original.cell)
        xyz = np.delete(original.positions, row["index"], axis=0)
        np.testing.assert_allclose(np.sort(a.positions, axis=0), np.sort(xyz, axis=0), atol=1e-8)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "overwritten" in capsys.readouterr().err


def test_replay_labels_are_explicit(capsys):
    main(["replay", "Li2SiO3", "-q", "1", "--json"])
    data = json.loads(capsys.readouterr().out)
    first, second = data["ranking"]
    assert first["site"] == "O2"
    assert first["dft_relative_eV"] == 0
    assert second["dft_relative_eV"] == pytest.approx(1.1082, abs=1e-4)
    main(["rank", str(TI), "-q", "2", "--json"])
    prediction = json.loads(capsys.readouterr().out)
    assert "dft_relative_eV" not in prediction["ranking"][0]


@pytest.mark.parametrize(
    "args",
    [
        ["replay", "TiO2", "-q", "0"],
        ["replay", "FeO", "-q", "0"],
        ["rank", str(TI), "-q", "1", "--top", "2"],
        ["rank", str(TI), "-q", "-1"],
        ["rank", "missing.cif", "-q", "0"],
    ],
)
def test_invalid_args(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "error" in capsys.readouterr().err


def test_trivial_site_and_invalid_charge():
    a = Atoms("MgO", cell=[2.5] * 3, pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]])
    (row,) = rank_sites(a, 0)["ranking"]
    assert row["relative_score_eV"] == 0
    with pytest.raises(ValueError, match="charge"):
        rank_sites(a, True)
