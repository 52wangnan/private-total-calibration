# Private-total calibration

Code and results for the manuscript *Correcting selection bias caused by data erasure requests using differentially
private aggregate statistics* by Nan Wang and Kuankuan Sun (School of Economics and Management, Dalian University of
Technology). Citation details will be added on publication.

People can demand the erasure of their personal records. If those who do so differ from the others, the remaining records
no longer represent the original data, and their analysis suffers from selection bias. Private-total calibration (PTC)
corrects this bias in three steps:

1. Before the first erasure, the data holder stores a few totals, such as counts of people by treatment and outcome, with
   random noise that hides every single person (differential privacy).
2. After every round of erasures, the remaining records are weighted so that they reproduce the stored totals.
3. For every analysis, PTC corrects for the difference that remains between stored and weighted totals and states how far
   the result can be from the original one. Two tests show whether erasure was selective and whether the weights
   reproduce further stored totals.

The experiments simulate erasures in five health and survey data sets with 5,638 to 116,326 people and compare PTC with
other ways to weight the remaining records and with synthetic records.

## A minimal example

```bash
pip install -r requirements.txt
python code/example.py
```

The example needs no data. It creates artificial records of 20,000 patients, stores noisy totals, erases about 5% of the
records selectively, and estimates the difference in complications between two treatments, here in percentage points with
the standard error in parentheses:

| Patients | Original data | No correction | PTC |
|---|---|---|---|
| all (follows from the stored totals) | 2.00 (0.40) | 0.68 (0.40) | 2.05 (0.41) |
| women (needs the remaining records) | 1.53 (0.57) | 0.00 (0.57) | 1.30 (0.60) |

The method is the module `code/ptc.py`, which needs only NumPy and SciPy:

```python
import numpy as np
from ptc import noise_multiplier, private_totals, calibrate, complete

# before the first erasure: number of people per cell and covariate totals per block, both with noise
sigma = noise_multiplier(eps=1., delta=1e-6)*np.sqrt(2)
stored = private_totals(cell, n_cells, block, n_blocks, g, sigma, np.random.default_rng())

# after every round of erasures: weights of the remaining records R
w, fit = calibrate(cell[R], block[R], g[R], stored, sigma)

# for every analysis: estimate e from the weighted records with its influence values psi
estimate, standard_error, error_of_deviation = complete(e, psi, w, fit, sigma)
```

A cell is a group whose people are counted, for example the treated people with a complication. A block is a union of
cells in which covariate totals are stored. The covariate vector `g` of every record has a length of at most 1.

The code is meant for research. It draws continuous noise with NumPy, whose rounding can weaken the guarantee. In
practice, the covariates should be rounded to a fine grid and the noise drawn from a discrete normal distribution on this
grid (Appendix A.7 of the paper).

## Files

| Path | Contents |
|---|---|
| `code/ptc.py` | PTC: noise and stored totals (Step 1), weights (Step 2), standard errors and tests (Step 3) |
| `code/example.py` | the minimal example |
| `code/methods.py` | PTC and all other weighting methods |
| `code/mst.py` | synthetic records |
| `code/leaving.py` | the reasons for erasure |
| `code/studies.py` | the five data sets, their stored totals and their twelve analyses |
| `code/analyses.py` | estimates with influence values: means, ratios, risk differences, regressions, propensity weights |
| `code/run_main.py` | comparison of the methods (main scenarios, recorded departures, single reasons, settings) |
| `code/run_waves.py` | repeated rounds of erasures |
| `code/run_check.py` | test of the weights, and check totals added to the weights |
| `code/run_risk.py` | models trained after erasures |
| `code/run_attack.py` | what the stored totals reveal about erased people |
| `code/run_both.py`, `code/run_records.py` | cells divided by classes of both covariates; synthetic and artificial records with fewer classes or with little noise |
| `code/run_weights.py`, `code/waves_facts.py` | size of the weights; bias and lost records after ten rounds |
| `code/run_tradeoff.py` | attainable deviation by the size of the protected group |
| `code/predict.py`, `code/predict_sweeps.py`, `code/predict_cells.py` | deviations and errors that Theorem 3 predicts, also for ranges of settings and for cells divided by both covariates |
| `code/facts.py` | facts about the data sets that the paper quotes |
| `code/jobs.py`, `code/batch.py` | list of all runs, and a program that runs it in parallel |
| `code/collect.py`, `code/tables.py`, `code/figures.py` | from the results to the tables and figures of the paper and its supplement |
| `code/summary.py` | prints the sentences of the paper that quote results, with the numbers computed from the results |
| `code/prepare_mimic.py`, `code/prepare_eicu.py` | extraction of the three data sets from intensive care |
| `results/` | results of all runs |
| `requirements.txt` | versions of the packages |

## Results

The folder `results/` contains estimates and standard errors of every analysis in every replicate, but no records of
people. In most `.npz` files, the array `E` holds the estimate, its standard error and the standard error of its
deviation from the original result for every replicate, method and analysis, in the runs of `run_waves.py` also for every
round. The standard errors are rounded to 16 binary digits. Further arrays contain the names of the methods and analyses,
the settings and the P-values of the tests. The files in `attack`, `risk` and `risk_random` and the file `tradeoff.npz`
contain tables of their own (see `run_attack.py`, `run_risk.py` and `run_tradeoff.py`).

| Folder or file in `results/` | Experiment | Place in the paper |
|---|---|---|
| `main` | all methods in the 5% and the 15% scenario | Fig. 3, Tables 4, B.1, B.2 and S3 to S6 |
| `extra`, `living`, `classes` | further versions of synthetic and artificial records, and Laplace noise | Tables 4 and S3 to S6 |
| `reasons` | single reasons for erasure | Tables 5 and S8 |
| `histograms`, `both`, `cells_*.json` | histograms, and cells of both covariates, for two of the reasons | Section S6 |
| `check`, `check_long`, `weaker` | check totals; 5,000 replicates under random erasure; weaker influence of the variable that was not stored | Tables 5, S9 and S10, Section S6 |
| `standard`, `eps`, `size`, `stored` | privacy parameter, size of the data and number of covariates | Fig. 4, Table S7 |
| `waves` | rounds after which all erasures together follow the 15% scenario | Fig. 4, Section S7 |
| `waves_each`, `waves_true` | rounds that all have the reasons of the scenario; weights with the true probabilities | Figs. 5 and S2, Section S7 |
| `recorded` | recorded departures from the RAND health insurance experiment | Table S11 |
| `risk`, `risk_random` | trained models; the same after random erasure | Table S12, Section S8 |
| `attack` | decisions of an informed observer | Section S1 |
| `tradeoff.npz` | attainable deviation by the size of the protected group | Fig. 2 |
| `facts.json` | facts about the data sets | Tables 3, B.1 and B.2 |
| `prediction.json`, `sweeps_*.json` | predictions of Theorem 3 | Figs. 4 and S3, Section S5 |
| `weights.json`, `waves_facts.json` | size of the weights; causes of the error after ten rounds | Sections S3 and S7 |

The runs in `strength` are not reported in the paper. They repeat the 15% scenario with influences on erasure that are 0,
0.5 and 1.5 times as strong. With 0 and 0.5, none of the 60 results of PTC typically deviated from the original one by more
than one standard error. With 1.5, 11 results did, compared with 18 with the noisy counts alone and 49 without a
correction.

## Reproducing the paper

We used Python 3.14 and the package versions in `requirements.txt`. The tables, the figures and the numbers in the text
follow from the stored results, without access to the data:

```bash
python code/tables.py tables
python code/figures.py figures
python code/summary.py
```

`figures.py` uses the font Times New Roman or, if it is not installed, the font STIX that comes with matplotlib.

The experiments need the data (see below) and about 40 hours of computing time in total:

```bash
python code/facts.py results/facts.json
python code/predict.py results/prediction.json survey rand ppi albumin eicu
python code/run_tradeoff.py results/tradeoff.npz
python code/run_weights.py results/weights.json
python code/waves_facts.py results/waves_facts.json
for s in survey rand ppi albumin eicu; do
  python code/predict_sweeps.py results/sweeps_$s.json $s
  python code/predict_cells.py results/cells_$s.json $s
done
python code/jobs.py ../results > jobs.txt
python code/batch.py jobs.txt 5          # 5 processes
```

Paths in `jobs.txt` refer to the folder `code/`. A run whose output exists is skipped, so that an interrupted batch can be
started again. To repeat a run, move its stored output to another place first. Every method has its own stream of random
numbers, and all methods and scenarios see the same original data, so that differences between methods do not depend on
which others are run.

## Data

This repository contains no records of people.

- The magazine survey and the data of the RAND health insurance experiment are part of the Python package statsmodels.
- MIMIC-IV 3.1 and the eICU Collaborative Research Database 2.0 are available from [PhysioNet](https://physionet.org) under
  a data use agreement. With access, two programs write three tables into the folder `data/`:

  ```bash
  # DATABASE: DuckDB database of MIMIC-IV with the derived tables of the MIMIC Code Repository
  python code/prepare_mimic.py DATABASE data
  # FOLDER: folder with the csv.gz files of eICU
  python code/prepare_eicu.py FOLDER data
  ```

  These tables contain one row per patient and must not be shared, so `.gitignore` excludes them. A repeated extraction
  can differ in the last albumin value of up to five patients, because MIMIC-IV contains different values with the same
  time.

In the data from intensive care, only the survivors can request erasure. No totals are stored for the dead, and their
records keep the weight one with every method. If whole hospitals request erasure, the totals contain all patients, and
the standard errors are computed by hospital.

## Names in the code and terms of the paper

| Code and result files | Paper |
|---|---|
| `ppi`, `albumin`, `eicu` | ICU drug data, ICU albumin data, ICU benchmark |
| `moderate`, `strong` | 5% scenario, 15% scenario |
| `wave`, `left` | round of erasures, erased share of a cell |
| `planned`, `unplanned` | results that follow from the stored totals, results that need the remaining records |
| `original cohort`, `remaining records` | original data, no correction |
| `noisy counts`, `finer noisy counts` | PTC with counts only, PTC with counts by severity class |
| `single totals` | histograms of all variables |
| `PTC after repair` | PTC after the check totals were added |
| `PTC without penalty` | PTC that reproduces all totals exactly |
| `PTC without misfit term` | PTC without the correction term |
| `distance` | deviation from the original result in standard errors of this result |
| `rel` | relative error |
| `unstored`, `extremes`, `groups` | erasure depends on a variable that was not stored, on very high or very low severity, or concerns whole hospitals |

Methods whose names end in `(Laplace)` use Laplace noise with the same ε and δ = 0; all others use normal noise. Names that
end in `of the living` stand for records that were generated for the survivors only and joined with the real records of
the dead.

## License

MIT (see `LICENSE`).
