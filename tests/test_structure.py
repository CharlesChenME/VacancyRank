"""Independent geometric checks for both file and Python entry points."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from vacancyrank.features import featurize
from vacancyrank.model import rank_sites
from vacancyrank.structure import check_cell, neighbours, oxygen_sites, read_crystal

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_skew_periodic_images_against_naive_sum():
    atoms = Atoms(
        "OMg",
        cell=[[2.7, 0, 0], [1.83, 2.1, 0], [-0.7, 0.4, 3.8]],
        scaled_positions=[[0.05, 0.5, 0.5], [1.8, 0.12, -0.2]],
        pbc=True,
    )
    z, vec, d = neighbours(atoms, 0, 5.1)
    brute = []
    for shift in product(range(-6, 7), repeat=3):
        for atom in atoms:
            v = atom.position + np.asarray(shift) @ atoms.cell.array - atoms[0].position
            if 1e-5 < np.linalg.norm(v) < 5.1:
                brute.append((atom.number, *np.round(v, 8)))
    assert sorted(brute) == sorted((n, *v.round(8)) for n, v in zip(z, vec, strict=True))
    assert np.all(np.diff(d) >= 0)


def test_features_invariant_to_origin_rotation_and_cell_repetition():
    atoms = read_crystal(EXAMPLES / "Li2SiO3.cif")
    sites = oxygen_sites(atoms)
    x = featurize(atoms, sites)
    a = atoms.copy()
    a.rotate(31, [1, 3, 7], rotate_cell=True)
    a.translate([9.0, 15.0, -4.3])
    a.wrap()
    for b in [a, atoms.repeat((2, 1, 1))]:
        for before, after in zip(x, featurize(b, sites), strict=True):
            assert list(before) == list(after)
            assert len(before) == 55
            np.testing.assert_allclose(list(before.values()), list(after.values()), atol=2e-8)


def test_reindexing_preserves_the_physical_winner():
    a = read_crystal(EXAMPLES / "TiO2.cif")
    b = a[::-1]
    result = rank_sites(a, 2)
    reverse = rank_sites(b, 2)

    def read_scores(r):
        return [s["relative_score_eV"] for s in r["ranking"]]

    np.testing.assert_allclose(read_scores(result), read_scores(reverse), atol=1.0e-6)
    assert result["ranking"][0]["index"] == 72
    assert sum(o["multiplicity"] for o in result["ranking"]) == 96


def test_poscar_roundtrip(tmp_path):
    a = read_crystal(EXAMPLES / "ZrO2.cif")
    write(tmp_path / "POSCAR", a, format="vasp", direct=True, vasp5=True)
    b = read_crystal(tmp_path / "POSCAR")
    assert oxygen_sites(b) == oxygen_sites(a)
    assert rank_sites(b, 0)["ranking"][0]["site"] == "O2"
    assert rank_sites(b, 2)["ranking"][0]["site"] == "O1"


@pytest.mark.parametrize("symprec", [0.0, -1.0, np.inf, np.nan, 0.3])
def test_bad_precision(symprec):
    with pytest.raises(ValueError, match="symprec"):
        oxygen_sites(read_crystal(EXAMPLES / "ZrO2.cif"), symprec)


def test_reject_unsupported_data():
    a = read_crystal(EXAMPLES / "TiO2.cif")
    b = a.copy()
    b[0].symbol = "Fe"
    with pytest.raises(ValueError, match="outside the fitted domain"):
        rank_sites(b, 2)
    a.info["occupancy"] = {"0": {"Ti": 0.5, "V": 0.5}}
    with pytest.raises(ValueError, match="partial"):
        check_cell(a)
    with pytest.raises(ValueError, match="periodic"):
        check_cell(Atoms("TiO2"))
    with pytest.raises(ValueError, match="oxygen"):
        check_cell(Atoms("Ti", cell=[5, 5, 5], pbc=True))
    with pytest.raises(ValueError, match="CIF"):
        read_crystal("file.xyz")


def test_reject_duplicate_coordinates_with_new_spglib(monkeypatch):
    monkeypatch.setenv("SPGLIB_OLD_ERROR_HANDLING", "0")
    a = read_crystal(EXAMPLES / "TiO2.cif")
    a.positions[4] = a.positions[3]
    with pytest.raises(ValueError, match="resolve symmetry"):
        oxygen_sites(a)
