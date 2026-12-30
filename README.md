# Private-total calibration

Code and results for the manuscript *Correcting selection bias caused by data erasure requests using differentially
private aggregate statistics* by Nan Wang and Kuankuan Sun (School of Economics and Management, Dalian University of
Technology). Citation details will be added on publication.

People can demand the erasure of their personal records. If those who do so differ from the others, the remaining records
no longer represent the original data, and their analysis suffers from selection bias. The manuscript asks what can be
known about the original results after erasures whose reasons are partly unknown, and which statistics should therefore be
stored before the first erasure. The answers lead to private-total calibration (PTC), a method in three steps:

1. Before the first erasure, the data holder stores totals of the original data, that is, counts of people and sums of
   variables, with random noise that hides every single person (differential privacy). The totals are chosen for a list of
   planned results with the help of a small pilot sample, so that the reasons for erasure need not be known.
2. After every round of erasures, the remaining records are weighted so that they reproduce the stored totals.
3. Every result is reported with an interval that accounts for the noise and for reasons that the stored totals miss, if
   these reasons change the odds of a request by at most a factor L. Further totals that do not enter the weights give a
   lower bound of this factor.

The experiments simulate erasure requests in five health and survey data sets with 5,638 to 116,326 people and compare PTC
with other choices of the totals, with synthetic records and with a direct release of the planned results.

## A minimal example

```bash
pip install -r requirements.txt
python code/example.py
```

The example needs no data. It creates an artificial registry of 20,000 patients, chooses and stores private totals, erases
records selectively, and prints three results with and without a correction:

```
standard deviation of the noise: 5.97
stored counts: [9210.4  792.6 9005.5  992.3]
stored feature totals: [-73.7  18.1 -48.8]
933 of 20000 patients request erasure; difference between the treatments in percentage points (standard error or interval):
  all patients: original data 2.09 (0.40), no correction 0.34, PTC 2.00 (0.08), interval 1.85 to 2.15
  women: original data 1.97 (0.57), no correction -0.38, PTC 2.17 (0.21), interval 0.75 to 2.52
  patients aged 70 and over: original data 2.43 (0.86), no correction 0.02, PTC 2.20 (0.30), interval 1.45 to 2.97
```

The method consists of the modules `code/ptc.py` (noise and stored totals, weights, standard errors, ranges and the lower
bound of the strength of unstored reasons) and `code/choice.py` (choice of the totals from a pilot sample), which need only
NumPy and SciPy. `code/example.py` shows how they are used.

The code is meant for research. It draws continuous noise with NumPy, whose rounding can weaken the guarantee. In
practice, the features should be rounded to a fine grid and the noise drawn from a discrete normal distribution on this
grid (Section S1.9 of Supplementary File 1).

## Files

| Path | Contents |
|---|---|
| `code/ptc.py` | PTC: noise and stored totals (Step 1), weights (Step 2), standard errors, ranges and lower bound of the strength of unstored reasons (Step 3) |
| `code/choice.py` | choice of the totals from a pilot sample (Theorem 2), and the simpler rules for comparison |
| `code/exact.py` | smallest possible value of the criterion with a certified lower bound |
| `code/example.py` | the minimal example |
| `code/studies.py`, `code/analyses.py` | the five data sets and their twelve analyses; estimates with influence values |
| `code/leaving.py` | the reasons for erasure |
| `code/methods.py`, `code/mst.py` | stored totals and weights of all methods; synthetic records (maximum spanning tree) |
| `code/run_totals.py` | comparison of the choices of the totals: main scenarios, single reasons, protection, size of the data, pilot sample, recorded departures |
| `code/run_direct.py` | planned results that are computed once with noise before the first erasure (direct release) |
| `code/run_unplanned.py`, `code/run_absent.py` | results that were not planned; results that contain the unexpected reason and were not planned, also if the reason had not been recorded |
| `code/run_strength.py`, `code/run_worst.py`, `code/run_box.py` | check totals and the lower bound of the strength; least favourable reasons for erasure; intervals of the existing method with bounded weights |
| `code/run_waves.py` | repeated rounds of erasures |
| `code/run_risk.py` | models trained after erasures |
| `code/run_attack.py` | what the stored totals reveal about single people |
| `code/run_person.py` | influence of the settings of the choice |
| `code/run_main.py`, `code/run_records.py` | functions that all experiments use; synthetic and artificial records |
| `code/predict.py`, `code/facts.py` | weights in the limit of large data; facts about the data sets that the paper quotes |
| `code/jobs.py`, `code/batch.py` | list of all runs, and a program that runs it in parallel |
| `code/collect.py`, `code/tables.py`, `code/figures.py`, `code/registry.py` | from the results to the tables and figures of the paper and its supplement; the example of Section 1 |
| `code/numbers_.py`, `code/text_numbers.py`, `code/text_numbers.txt` | the sentences of the paper that quote results, with the numbers computed from the results |
| `code/prepare_mimic.py`, `code/prepare_eicu.py` | extraction of the three data sets from intensive care |
| `results/` | results of all runs |
| `requirements.txt` | versions of the packages |

## Results

The folder `results/` contains estimates and standard errors of every analysis in every replicate, but no records of
people. In the `.npz` files, `E` holds the estimate, its standard error and the standard error of its deviation from the
original result for every replicate, method and result, `G` the limits of the range and their standard errors for every
factor L, and `B` the design error, the unexplained share of the contributions and the squared length of the coefficients.
The arrays `T`, `D` and `V` are described at the head of the program that writes them.

| Folder or file in `results/` | Experiment | Place in the paper |
|---|---|---|
| `main` | all choices of the totals in the three scenarios | Fig. 3, Tables 4 to 6, S1, S2, S7 and S8 |
| `direct` | direct release | Tables 4 and 5, Section 5.2 |
| `generated`, `generated_classes`, `generated_living` | synthetic and artificial records | Table 4 |
| `unplanned`, `absent` | results that were not planned; results with the unexpected reason not planned or the reason recorded later | Tables 4 and 5 |
| `pilot`, `shift`, `person`, `exact.json` | size and origin of the pilot sample; settings of the choice; smallest possible value of the criterion | Section 5.3, Fig. 3, Section S4 |
| `worst`, `box` | least favourable reasons; existing method with bounded weights | Section 5.4, Section S4 |
| `strength` | check totals and lower bound of the strength | Section 5.4, Table S12 |
| `eps`, `size`, `parts`, `waves` | privacy parameter, size of the data, rounds of erasures | Fig. 4 |
| `reasons`, `recorded` | single reasons and whole hospitals; recorded departures from the RAND experiment | Tables S9 and S10 |
| `risk`, `risk_random` | trained models; the same after random erasures | Fig. 4, Table S11 |
| `penalty_*`, `weight_*` | penalty of the weights; weight of the recorded variables in the choice of the totals | Table S13, Section S4 |
| `attack` | decisions of an informed observer | Section S1.5 |
| `facts.json` | facts about the data sets | Table 3 |

## Reproducing the paper

We used Python 3.14 and the package versions in `requirements.txt`. The tables, the figures and the numbers in the text
follow from the stored results, without access to the data:

```bash
python code/tables.py tables
python code/figures.py figures
python code/text_numbers.py
```

`figures.py` uses the font Times New Roman or, if it is not installed, the font STIX that comes with matplotlib.

The experiments need the data (see below) and about 50 hours of computing time in total:

```bash
python code/exact.py results/exact.json survey rand ppi albumin eicu
python code/jobs.py ../results > jobs.txt
python code/batch.py jobs.txt 5          # 5 processes
python code/facts.py results/facts.json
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
| `moderate`, `strong`, `strong and unstored` | 5% scenario, 15% scenario, stress test |
| `unstored`, `extremes`, `groups` | a tenth of the people requests erasure for the unexpected reason, for very high or very low severity, or whole hospitals do so |
| `original cohort`, `remaining records` | original data, no correction |
| `covariate weights` | covariate totals without outcome |
| `counts only` | private counts |
| `counts with severity classes` | counts by severity class |
| `planned results only` | PTC without the totals of the recorded variables |
| `pilot`, `share`, `L`, `general` | people in the pilot sample, expected share of erased records, factor L (`strength` in `run_strength.py`), weight of the recorded variables |
| `penalty` | multiple of the variance of the noise that is used as penalty of the weights |
| `bound`, `best` | criterion of Theorem 2 in standard errors of the original results |
| `waves` | rounds of erasures |
| `direct release (…)` | the versions of the direct release |

## License

MIT (see `LICENSE`).
