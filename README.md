<p><a href="https://byhaochen.github.io/VacancyRank/"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/en-night-small.webp?v=e48d006521"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/en-day-small.webp?v=f79077cd0e"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/en-night.webp?v=eb6917e7d0"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/en-day.webp?v=d0a597dce9" alt="VacancyRank. Which oxygen site goes first? Orange marks two oxygen sites in ZrO₂. O1, left empty, has three zirconium neighbours. O2 has four. Open the interactive demo."></picture></a></p>

**[Try the demo](https://byhaochen.github.io/VacancyRank/)** · [中文](README.zh-CN.md) · [Methods](METHODS.md) · [Predictions](benchmarks/predictions.csv)

Give VacancyRank an oxide crystal and a vacancy charge. It ranks the distinct oxygen sites with a model trained in PyTorch and can export candidate structures for density functional theory (DFT) calculations.

The first two picks included the lowest-energy site in **565 of 670 tests (84.3%)** with three or four candidates. Inference runs on a CPU.

## One crystal, two answers

In [ZrO₂](examples/ZrO2.cif), O1 has three zirconium neighbours and O2 has four. The banner shows a vacancy at O1 (left) and an oxygen atom at O2 (right), both in orange. A neutral vacancy costs less to form at **O2**. At +1 and +2, **O1** is favoured.

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-en-night-small.svg?v=887e177dc5"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-en-day-small.svg?v=f65f2c81c6"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-en-night.svg?v=bfcad4516c"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-en-day.svg?v=a50c96beb0" alt="Energy of O1 relative to O2 in ZrO₂. At charges 0, +1 and +2, DFT gives +0.088, −0.410 and −0.774 eV. VacancyRank predicts +0.128, −0.248 and −0.541 eV."></picture></p>

Select **Charge reversal** in the [explorer](https://byhaochen.github.io/VacancyRank/) and switch from 0 to +2. The model picks the right site at all three charges. At +2, it underestimates the energy difference, predicting 0.541 eV against 0.774 eV from DFT.

[![The explorer compares four oxygen sites in TiO₂ with the DFT results.](docs/assets/explorer.png)](https://byhaochen.github.io/VacancyRank/)

<details>
<summary>Three more cases to try in the demo</summary>

- **TiO₂, +2** · Hide the DFT results, rotate the structure and pick one of four sites. Reveal the energies to check your choice.
- **Tl₂Pt₂O₇, neutral** · All five networks choose O1. O2 is lower by 1.286 eV. Unanimity can be misleading.
- **Li₂SiO₃, +1** · A change of energy reference reverses the order. [Inspect the two records.](DATA.md#one-ranking-that-changes)

</details>

The explorer replays saved predictions. Download the repository and open [docs/index.html](docs/index.html) to use it offline. Use the command line for a new structure.

## Rank a structure

Run these commands from the repository root in a fresh Python 3.10+ environment.

```bash
python -m pip install .
vacancyrank rank examples/TiO2.cif -q 2
vacancyrank rank examples/TiO2.cif -q 2 --top 2 --export runs/ti-shortlist
vacancyrank replay Li2SiO3 -q 1 --json
```

The first ranking command gives the following result for C2/m TiO₂.

```text
O-Ti  q=+2  |  fold 0  |  5 networks
site   index   mult.   relative (eV)   votes
O3        72      24          0.0000       4
O2        60      24          0.3283       1
O1        48      24          0.8389       0
O4        96      24          0.9118       0
```

**O3** is a set of 24 symmetry-equivalent oxygen atoms. Its representative is atom 72 in the parsed structure, counting from zero. Reordering atoms can change the labels. Four of the five networks chose O3 first.

`--export` writes one unrelaxed VASP geometry per choice and a JSON manifest to a new directory. Each geometry omits one oxygen. **A POSCAR carries no vacancy charge.** Choose the supercell, electron count, spin, functional and finite-size corrections before running DFT.

Use a single ordered, periodic CIF or POSCAR with [supported elements](vacancyrank/data/elements.json). **Fe is outside this model’s coverage.** A single oxygen orbit leaves no choice to rank. For noisy coordinates, check the symmetry groups and adjust `--symprec` if necessary. The default is 0.001 Å.

## What the model learns

**The energy reference matters.** In [the source data](DATA.md#one-ranking-that-changes), two energy conventions select different minima in **363 of 774 charged cases** and agree in all 466 neutral cases. I reconstructed the corrected energies from the formation energy, point-charge term and alignment term, then subtracted the minimum for each crystal and charge.

**Training and inference.** ASE reads the structure and spglib finds the symmetry-inequivalent sites. A [PyTorch network](vacancyrank/fit.py) learns energy differences between pairs of sites from [55 features](vacancyrank/features.py) of the pristine structure, with a separate output for each charge. The CLI averages five networks using the bundled weights. It runs without PyTorch.

## How often does the shortlist work?

The benchmark covers **1,240 decisions across 601 oxides**. All structures, sites and charges sharing an element set stay together in one of five folds. Each of the 519 chemical systems is held out once.

A hit means the chosen site or pair includes the corrected DFT minimum. Mean miss is the average energy penalty for trying only the first site.

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-en-night-small.svg?v=4436fada50"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-en-day-small.svg?v=4899afa95d"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-en-night.svg?v=5c64d7f349"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-en-day.svg?v=2769f7772c" alt="Hit rates and mean miss across 1,240 held-out oxygen-vacancy ranking decisions comparing VacancyRank, Pairwise Extra Trees, Pairwise ridge, local potential proxy, smooth coordination and random selection."></picture></p>

| Method | Top 1 | Top 2 | Mean miss |
|:--|--:|--:|--:|
| Random, exact expectation | 39.2% | 78.4% | 234.8 meV |
| Lowest smooth coordination | 46.5% | 84.4% | 202.7 meV |
| Lowest local potential proxy | 50.7% | 82.2% | 143.7 meV |
| Pairwise ridge | 60.4% | 87.6% | 96.8 meV |
| Pairwise Extra Trees | **68.8%** | 90.6% | **67.9 meV** |
| VacancyRank | 66.6% | **91.5%** | 71.8 meV |

**With one calculation per case**, Extra Trees has the best observed hit rate. VacancyRank gets 826 of 1,240 first choices right. The paired 95% bootstrap interval for the difference against trees runs from −5.1 to +0.9 percentage points, so the lead is uncertain.

**With two calculations per case**, the 570 cases with only two candidates are guaranteed hits. Removing them brings the neural model’s coverage from 91.5% to **84.3%**. These are retrospective site counts. DFT wall time was not measured.

[Benchmark details](METHODS.md#evaluation-contract) · [Per-site results](benchmarks/predictions.csv) · [Tree baseline](benchmarks/trees.json)

## Reproduce the experiment

The repository includes filtered structures, reference labels and checkpoints for each fold. Replay runs without a model download, CUDA or DFT software. To match the tested Python 3.12 environment, add `-c constraints.txt` to the install command.

```bash
python -m pip install ".[train,dev]"
python -m pytest -q
python -m tools.replay --out runs/replay
python -m tools.train --out runs/new
python -m tools.replay --weights runs/new/weights.json --out runs/new --demo runs/new/data.js
python -m tools.trees --out runs/trees
```

[Test runs](https://github.com/byhaochen/VacancyRank/actions/workflows/test.yml) · [Data audit](DATA.md) · [Rebuild the dataset](DATA.md#rebuild-from-source) · [Model and limitations](METHODS.md)

## Scope and credit

Scores compare sites within one crystal at a fixed charge. Comparing rows cannot tell you which charge is stable. The model cannot estimate absolute formation energies, charge transition levels, equilibrium concentrations, polaron configurations or stability in service. The dataset filters out some reconstructions and shallow states that can still occur in new calculations. Verify the shortlist with DFT.

Structures, energy records and the illustrated ZrO₂ environment are adapted from [Kumagai, Tsunoda, Takahashi & Oba (2021)](https://doi.org/10.1103/PhysRevMaterials.5.123803) and their [oxygen vacancy database](https://github.com/kumagai-group/oxygen_vacancies_db) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Changes](DATA.md) include filtering, energy reconstruction, relative shifts, conversion and ranking. The illustration uses the bulk atomic positions, with one oxygen removed from O1 and an O2 site highlighted before relaxation.
