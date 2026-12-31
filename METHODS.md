# Model card · choosing the next vacancy calculation

## Intended use

Given a **single ordered oxide** and q ∈ {0, +1, +2}, suggest which symmetry-inequivalent O sites to remove first. The model learns energy differences between candidates, with no identifiable absolute energy offset. Scores near zero merit attention. DFT determines the physical result.

## Structure to score

1. ASE reads a periodic CIF or POSCAR. spglib groups oxygen sites using geometric symmetry at 0.001 Å by default. Orbit names follow input order and multiplicity is metadata. Magnetic symmetry, disordered occupancy and polaron localization are outside this representation.
2. For each O, enumerate periodic images within 8 Å. Bounds on fractional offsets use inverse-cell column norms so skew triclinic cells are covered. A direct image sum in the tests checks this geometry.
3. Compute **55 scalars** from the pristine structure in [features.py](vacancyrank/features.py). Features include smooth coordination based on ASE covalent radii, radial statistics, local angular moments, species and Pauling electronegativity statistics, tapered potential proxies and Gaussian shells. Oxygen is assigned −2 for a heuristic potential. Nominal cation weights are rescaled uniformly for cell neutrality. They are proxies only. The model never reads Bader charges, defect geometries, DFT eigenvalues, host band gaps or source ML descriptors.
4. Calculate each feature's mean and standard deviation on training rows only. Floor the scale at 10⁻⁵ and clip standardized inputs to ±5.
5. The shared neural trunk is 55 → 32 → 16 with tanh nonlinearities. A three-output linear layer without bias provides one score per charge. Take the mean of five seed scores, then subtract the minimum over candidate sites. The NumPy inference path is checked against PyTorch during training.

`gap_sd_eV` describes the between-seed spread of the difference from the ensemble's chosen site. That site's own gap has zero spread by definition. `first_votes` counts networks choosing a site. Neither is a calibrated probability.

## Objective and comparisons

For each group of n sites, generate all unordered pairs. Fit the signed energy difference (scoreᵢ − scoreⱼ) to (Eᵢ − Eⱼ) with smooth L1 loss, β = 0.20 eV. Give each pair weight 2/[n(n−1)] so that every host–charge group contributes equally. Train 160 full-batch AdamW steps on CPU with learning rate 0.009, weight decay 0.025 and seeds 7, 19, 43, 83 and 127. See [fit.py](vacancyrank/fit.py).

- Uniform sampling without replacement uses exact expectations, including ties.
- Smooth coordination and 8 Å potential each select the smallest scalar.
- Ridge fits pair differences by charge with the same weighting, standardized descriptors and unit regularization.
- [Extra Trees](tools/trees.py) fits each charge independently on both orders of each pair. The input concatenates both feature vectors and their difference. We use 128 trees, a feature fraction of 0.33 and seed 42. Antisymmetrize the two directions and average over opponents. The trees are a separate comparison added after the initial neural benchmark. Their [predictions](benchmarks/trees.csv) are included for audit. The installed CLI uses only the compact neural ensemble.

## Evaluation contract

`system = "-".join(sorted(set(elements)))`. Take the first ten hexadecimal digits of SHA-256(system), convert to an integer and reduce modulo five. For each fold, all charges, sites and stoichiometries with the same element set stay together. The same deterministic routing selects the inference ensemble for a new file, so a replay never borrows models trained on its own system. Each fold fits on roughly 80% of eligible cases. There is no separate all-data production model.

Systems can share elements, prototypes and local motifs. This split tests chemical-system transfer within the source collection. The experiment has no external prospective test. Feature and baseline development used this collection, so the results are descriptive. A stronger test would lock the method before acquiring new structures, include difficult reconstructions and split by structural family.

### Decision metrics

First-choice success requires a corrected energy within 10⁻⁹ eV of the minimum. Within-50-meV success relaxes this to 0.05 eV. Mean miss is the average positive energy difference between the best shortlisted candidate and the true minimum. Every host–charge decision counts once, irrespective of how many sites or atoms it has. Predictions tied numerically use stable input order. See [metrics by size and charge](benchmarks/metrics.json).

| Charge | Decisions | Neural top 1 |
|---|---:|---:|
| 0 | 466 | 60.3% |
| +1 | 459 | 71.7% |
| +2 | 315 | 68.6% |

Two thousand paired bootstrap draws resample **chemical systems** with replacement, pooling their decisions. Predictions stay fixed. The 2.5th and 97.5th percentiles for neural minus ridge first-choice rate are +2.5 and +9.8 percentage points. For neural minus Extra Trees they are −5.1 and +0.9 points. This interval measures resampling variability, without retraining or adjustment for model exploration.

### Cost and failure analysis

| Inspection policy | Sites inspected | Minima recovered | Mean miss |
|---|---:|---:|---:|
| One per group | 1,240 | 826 | 71.8 meV |
| Two per group | 2,480 | 1,135 | 14.4 meV |
| One if unanimous, else two | 2,065 | 1,084 | 22.2 meV |
| All sites | 3,416 | 1,240 | 0 |

The adaptive rule was explored **after** evaluation. Five networks agree in 415 groups and still miss 62 minima, including Tl₂Pt₂O₇ at q = 0. The comparison counts geometries. It ignores per-job cost, relaxation failures, cell size, k-point density and the need for competing electronic initializations. See [policy.json](benchmarks/policy.json).

## Practical boundaries

Fe and many other elements are absent. Even supported symbols may occur in unfamiliar environments. The source host geometries are themselves calculated structures. No assessment has been made on highly distorted cells, changing spin states, additional dopants, finite-temperature effects or experimental disorder. A charge label does not guarantee thermodynamic stability at any Fermi level. Compare absolute energies, charge transition levels or defect populations only after appropriate physical calculations.

The package refuses unknown elements, partially occupied CIF sites detectable by ASE and malformed inputs. For large distortions check symmetry by hand. The viewer shows up to 12 nearest non-oxygen neighbors within 4 Å for clarity. This view is a subset of the full 8 Å feature calculation.
