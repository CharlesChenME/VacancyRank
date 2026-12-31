# Data card and target audit

The scientific decision is which symmetry-inequivalent O to remove first **in a given oxide at a specified vacancy charge**. The project reuses previously computed energies. It runs no new DFT calculations.

## Attribution and provenance

Yu Kumagai, Naoki Tsunoda, Akira Takahashi and Fumiyasu Oba, [*Insights into oxygen vacancies from high-throughput first-principles calculations*](https://doi.org/10.1103/PhysRevMaterials.5.123803), Physical Review Materials **5**, 123803 (2021). The [source oxygen vacancy database](https://github.com/kumagai-group/oxygen_vacancies_db/tree/e310353ecbf698499c85a5ec5416b76e82dcecfd) provides its data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The adapted data in `examples/`, `vacancyrank/data/hosts.json.gz`, `benchmarks/` and `docs/data.js` retain this attribution and data license. Changes include screening records, reconstructing corrected energies, subtracting group minima, extracting geometry, converting files, adding folds and evaluating predictions. The authors of the source data have not endorsed this project. The upstream data license concerns the data. No separate software license is granted here.

## Where the labels come from

1. Read the host supercell from `site_info.tar.gz`. Preserve the P1 row order. Match oxygen orbit indices in `cell_info.txt` to the representative coordinates, check the full partition and separately recover the same representatives and multiplicities with spglib.
2. In each host archive read `defect_visual_data.json`. Pair `charges` with `defect_energies` **by position**. The order can differ between sites. Only a removal with `atom_io = {"O": -1}` is accepted.
3. For each vacancy sum the stored `formation_energy`, `pc term` and `alignment term`. This follows the correction convention in [pydefect 0.3.5](https://pypi.org/project/pydefect/0.3.5/), `DefectEnergy.energy(with_correction=True)`. These three inputs are exposed side by side in [labels.csv](benchmarks/labels.csv).
4. Subtract the smallest corrected energy **within the same host and charge**. The common oxygen reservoir and Fermi-level terms then cancel. Only the within-group energy differences are supervised.

For site *i*, the reference is ΔEᵢ = Eᵢ + PCᵢ + Aᵢ − minⱼ(Eⱼ + PCⱼ + Aⱼ). Agreement with the minimum concerns this definition and the screened set of states.

## One ranking that changes

The source [ML release](https://github.com/kumagai-group/oxygen_vacancies_db#vacancy_formation_energy_ml-directory) describes an O-site local potential alignment and a ZnO VBM reference. Its target serves a different comparison. We use its rows as an eligibility check and retain the values for auditing. An O-site-dependent shift can change the relative order. A common shift of Fermi level alone cannot do that within a fixed charge.

For Li₂SiO₃ at q = +1, all numbers below are in eV. The final column is the training target.

| Site | Source ML table | Raw | Point charge | Alignment | Corrected sum | ΔE |
|---|---:|---:|---:|---:|---:|---:|
| O1 | 4.31928 | 2.91884 | 0.32686 | −0.07942 | 3.16628 | 1.10818 |
| O2 | 4.86660 | 1.80095 | 0.32686 | −0.06971 | 2.05810 | 0 |

Picking the smaller value in the ML table selects O1. Ranking the corrected records within this cell selects O2. This observation concerns target choice and makes no claim of an error in the original work. It also does not establish that all differences across records arise from a single mechanism.

| Vacancy charge | Eligible decisions | Minimum site differs between conventions |
|---|---:|---:|
| 0 | 466 | 0 |
| +1 | 459 | 206 |
| +2 | 315 | 157 |

`tests/test_science.py` reconstructs the totals from the exported terms and checks the counts. Try `vacancyrank replay Li2SiO3 -q 1`.

## Inclusion rules

Start with 937 archived hosts crossed with three charges and require at least two oxygen orbits. Keep a group only if **every** orbit has a defect energy, an explicit non-shallow status, an ML table row and no source flag for unusual behavior. Require the archived defect coordinate to agree with the intended oxygen site within 0.20 Å after periodic wrapping. This last check drops the q = +2 group for Na₂TiSiO₅.

| First disposition | 0 | +1 | +2 |
|---|---:|---:|---:|
| Single oxygen orbit | 288 | 288 | 288 |
| Missing energy | 14 | 18 | 57 |
| Shallow or undetermined | 159 | 153 | 93 |
| Missing ML record | 1 | 10 | 76 |
| Flagged by source | 9 | 9 | 107 |
| Unmatched center | 0 | 0 | 1 |
| **Retained** | **466** | **459** | **315** |

The result contains 601 host formulae, 1,678 inequivalent oxygen sites, 3,416 site–charge rows and 1,240 decisions. There are 519 distinct sets of elements. [exclusions.csv](benchmarks/exclusions.csv) records the first reason for each dropped group. Flags and shallow statuses are **known only after calculation**. As a result this retrospective benchmark is conditional on eligible groups. The predictor cannot recognize such failures in advance.

## Rebuild from source

The tracked data are enough to train. To audit the conversion separately, download the pinned release archive, about 956 MB, outside the tracked folders. Only read an archive from the trusted upstream.

```bash
mkdir -p runs
curl -fL 'https://codeload.github.com/kumagai-group/oxygen_vacancies_db/tar.gz/e310353ecbf698499c85a5ec5416b76e82dcecfd' -o runs/oxygen-db.tar.gz
python -m tools.prepare runs/oxygen-db.tar.gz --out runs/rebuilt
diff benchmarks/audit.json runs/rebuilt/benchmarks/audit.json
diff benchmarks/labels.csv runs/rebuilt/benchmarks/labels.csv
diff benchmarks/exclusions.csv runs/rebuilt/benchmarks/exclusions.csv
```

The converter reads regular members in memory and never executes source scripts or unpickles data. It checks a digest over the ordered input member names and hashes. [audit.json](benchmarks/audit.json) records the uncompressed compact JSON digest. Different archive packaging can trip the input check even with identical science. Inspect a difference before accepting it.
