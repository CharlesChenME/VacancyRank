# VacancyRank  [![Tests](https://github.com/CharlesChenME/VacancyRank/actions/workflows/test.yml/badge.svg)](https://github.com/CharlesChenME/VacancyRank/actions/workflows/test.yml)

**Which oxygen site would you remove first?** Give VacancyRank an ordered oxide and a vacancy charge. It finds symmetry-inequivalent oxygen sites, ranks them and can export unrelaxed vacancy structures for a DFT follow-up.

**601 oxide structures** · **1,240 decisions** · **519 held-out chemical systems across five folds** · **CPU inference**

**[Open interactive demo →](https://charleschenme.github.io/VacancyRank/)** · [中文说明](README.zh-CN.md) · [Data and label audit](DATA.md) · [Methods and limitations](METHODS.md) · [All held-out predictions](benchmarks/predictions.csv)

[![The offline explorer displays the oxygen environment of TiO2 and compares the four predicted site scores with corrected DFT energies.](docs/assets/explorer.png)](https://charleschenme.github.io/VacancyRank/)

### Try it in a minute

Download or clone this repository. Open [docs/index.html](docs/index.html) **from the downloaded folder** in a browser. The explorer works offline with no server. It replays held-out predictions. The command line below scores new files.

- **TiO₂, +2** — rotate the local environment, select another site, then hide or reveal the DFT results.
- **ZrO₂** — switch from neutral to +2. The preferred site changes.
- **Tl₂Pt₂O₇, neutral** — all five networks pick the wrong site. The miss is 1.286 eV.
- **Li₂SiO₃, +1** — see why the energy reference can reverse a ranking in the [label audit](DATA.md#one-ranking-that-changes).

### Run your own structure

From the repository root with Python 3.10+ in a fresh virtual environment, run

```bash
python -m pip install .
vacancyrank rank examples/TiO2.cif -q 2
vacancyrank rank examples/TiO2.cif -q 2 --top 2 --export runs/ti-shortlist
vacancyrank replay Li2SiO3 -q 1 --json
```

```text
O-Ti  q=+2  |  fold 0  |  5 networks
site   index   mult.   relative (eV)   votes
O3        72      24          0.0000       4
O2        60      24          0.3283       1
O1        48      24          0.8389       0
O4        96      24          0.9118       0
```

Here O3 means a symmetry orbit in this particular C2/m TiO₂ supercell. Atom 72 is its representative in the zero-based parsed input. Site labels can change after reordering atoms. `--export` creates a new directory, one VASP geometry per choice and a JSON manifest. Each file removes one oxygen from the input cell. **Set the physical cell size, charge, spin, functional and correction scheme yourself.** A POSCAR carries no vacancy charge.

Supported input is one ordered, periodic CIF or POSCAR with elements from [this list](vacancyrank/data/elements.json). The coverage is narrow. **Fe is absent.** A single oxygen orbit gives no ranking decision. Use `--symprec` in Å for the spglib symmetry tolerance, default 0.001. Check the detected orbits if using noisy experimental coordinates.

### What the benchmark says

One test case is a complete set of inequivalent sites for **one host at one fixed charge**. Success means the shortlist includes the minimum corrected DFT energy. Mean miss is the DFT energy penalty for selecting only the first site. Every method sees the same candidate sets.

| Method | First choice | Two choices | Mean miss |
|---|---:|---:|---:|
| Uniform random, exact expectation | 39.2% | 78.4% | 234.8 meV |
| Lowest smooth coordination | 46.5% | 84.4% | 202.7 meV |
| Lowest local potential proxy | 50.7% | 82.2% | 143.7 meV |
| Pairwise ridge | 60.4% | 87.6% | 96.8 meV |
| Pairwise Extra Trees | **68.8%** | 90.6% | **67.9 meV** |
| VacancyRank · five-seed neural ensemble | 66.6% | **91.5%** | 71.8 meV |

The neural model finds the minimum first in **826 of 1,240** decisions. Extra Trees has a higher observed first-choice rate. The network's paired 95% interval versus trees spans **−5.1 to +0.9 percentage points**. There is no clear winner between these two on this test.

**The two-choice number needs a denominator.** There are 570 cases with only two sites. Restricting evaluation to the 670 cases with three or four options, two neural picks recover **565 minima (84.3%)**. These are retrospective site counts. No DFT wall-time savings were measured.

### Reproduce the experiment

The compact source-derived structures, reference labels and fold checkpoints are included. No model download, CUDA, external API or license for a DFT code is needed.

```bash
python -m pip install ".[train,dev]"
python -m pytest -q
python -m tools.replay --out runs/replay
python -m tools.train --out runs/new
python -m tools.replay --weights runs/new/weights.json --out runs/new --demo runs/new/data.js
python -m tools.trees --out runs/trees
```

For the tested Python 3.12 environment, add `-c constraints.txt` to the install command. See [METHODS](METHODS.md) for the architecture, split, bootstrap, failure cases and inference contract. [DATA](DATA.md) describes how to rebuild from the original release.

### Scope and credit

This is a screening aid for ordering calculations. Scores are relative within a single host and charge. The project does not estimate equilibrium charge states, absolute formation energies, polaron configurations or stability in service. Training used filtered calculations on relaxed oxide structures. Candidate reconstructions and shallow states remain real risks in new structures.

Structures and reference data are adapted from [Kumagai, Tsunoda, Takahashi & Oba (2021)](https://doi.org/10.1103/PhysRevMaterials.5.123803), [oxygen vacancy database](https://github.com/kumagai-group/oxygen_vacancies_db), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include filtering, energy reconstruction, relative shifts, conversion and ranking. See [DATA.md](DATA.md) for provenance and attribution.
