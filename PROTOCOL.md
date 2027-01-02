# Protocol of a validation on four public data sets

This file was published before the four data sets were downloaded for this work. It fixes the data, the results, the random
patterns of erasure requests, the methods with all settings, and the measures. The variables were defined from the web pages of
the data sets and the data descriptor of the Open University data. The data sets are widely used, so that general facts about
them, such as the numbers of people, were known, but no file had been opened and no setting was chosen for them. All results will
be reported, whether or not they favour private-total calibration (PTC), and every departure from this file will be listed with
its reason.

## 1 Purpose

PTC stores noisy totals of the original data before the first erasure, weights the records that remain after erasures so that
they reproduce these totals, and reports every result with an interval. The totals are chosen for a list of planned results.
Three questions are examined.

1. Do the intervals contain the results of the original data, also when the reasons for erasure are unknown?
2. Are the intervals narrower than with other choices of the stored totals?
3. How do the results compare with a direct release of the planned results with noise before the first erasure, and with private
   synthetic records?

All settings were chosen in trial runs on five other data sets (a magazine survey, the RAND Health Insurance Experiment, two
groups of patients from MIMIC-IV, and the eICU Collaborative Research Database) and on artificial tables. These tables have
the documented columns of the four data sets of this protocol, and their values were drawn at random to resemble the public
descriptions. Nothing will be tuned on the four data sets themselves. The folders `code` and `results` of this repository
contain an earlier version of the program and its results on the five data sets. The version of this protocol differs from it
in the choice of the totals (private pilot sample, least favourable pattern of requests, noise of the counts) and in a
corrected and stronger direct release.

## 2 Data

All four data sets come from the UCI Machine Learning Repository (licence CC BY 4.0).

| Name | Data set | File | DOI |
|---|---|---|---|
| Bank | Bank Marketing (Moro, Rita and Cortez) | `bank+marketing.zip`, in it `bank-full.csv` | 10.24432/C5K306 |
| Credit | Default of Credit Card Clients (Yeh) | `default+of+credit+card+clients.zip` | 10.24432/C55S3H |
| Diabetes | Diabetes 130-US Hospitals for Years 1999-2008 (Clore, Cios, DeShazo and Strack) | `diabetes+130-us+hospitals+for+years+1999-2008.zip` | 10.24432/C5230J |
| Students | Open University Learning Analytics (Kuzilek, Hlosta and Zdrahal) | `open+university+learning+analytics+dataset.zip` | 10.24432/C5KK69 |

**People.** Bank, Credit: all rows. Diabetes: the encounter with the smallest number of every patient, without patients whose
discharge disposition contains the word "expired" or "hospice". Students: one registration per student, namely the one in the
earliest presentation (if there are several, the first module in alphabetical order).

**Variables.** Every data set has a group *t*, a main outcome *y*, a second outcome *o*, and three subgroups.

| | Bank | Credit | Diabetes | Students |
|---|---|---|---|---|
| group *t* | contacted in an earlier campaign (`pdays` not -1) | limit of at least 200,000 NT dollars | glycated haemoglobin measured (`A1Cresult` not None) | more than 60 credits |
| outcome *y* | term deposit subscribed | default in the next month | readmission within 30 days | result Pass or Distinction |
| second outcome *o* | three or more calls in this campaign | September statement above half of the limit | hospital stay of five or more days | result Withdrawn |
| subgroup 1 (part of the cells) | married | women | aged 70 and over | women |
| subgroup 2 | tertiary education | married | women | aged 35 and over |
| subgroup 3 | job blue-collar | graduate school | African American | declared disability |

Recorded variables, which are also the covariates of all regressions. Numerical covariates enter the regressions as (value -
centre)/unit, cut at -4 and 4, with the centre and unit in parentheses. Nominal variables are marked with * and enter as
indicators of all classes except the first one; a class with less than 1% of the people is joined with the most frequent class
before anything else is computed. The joined classes, the medians for missing values and the numbers of people in the data sets
are regarded as public. All other variables are zero or one. Artificial records take the values of the classes that are listed in
`public_data.py`.

- Bank: age (40, 10), job* (12 classes), marital status* (3), education* (4), credit in default, balance in thousands of euros
  (1, 3), housing loan, personal loan, type of contact* (3), month of the last call* (12).
- Credit: sex, education* (graduate school, university, high school, others), marriage* (married, single, others), age (35,
  10), payment delay of at least one month in April, May, June, July and August (five variables), statement divided by the
  limit in April, June and August, cut at 0 and 1.5 (0.5, 0.5), decimal logarithm of one plus the payment in April, June and
  August (3, 1).
- Diabetes: age as the middle of the ten-year class (60, 10), sex, race* (Caucasian, African American, Hispanic, Asian, other or
  missing), admission type* (emergency, urgent, elective, other), admission from the emergency room, discharge to home, number of
  laboratory tests (40, 20), procedures (1, 2) and medications (15, 8), numbers of outpatient, emergency and inpatient visits in
  the year before, each cut at 4 (0, 1), number of diagnoses, cut at 9 (7, 2), main diagnosis* (by ICD-9 code: 390-459 and 785
  circulatory, 460-519 and 786 respiratory, 520-579 and 787 digestive, 250 diabetes, 800-999 injury, 710-739 musculoskeletal,
  580-629 and 788 genitourinary, 140-239 neoplasms, all others), insulin* (no, steady, up, down), metformin, change of
  medication, diabetes medication, glucose serum test measured.
- Students: sex, region* (13 classes), highest education* (5), decile of the deprivation index, 0 to 9 (4.5, 2.5; 4.5 if missing),
  deprivation index missing, age 25, 45 or 60 for the classes below 35, 35 to 55 and above (35, 10), at least one previous
  attempt, declared disability, module* (7), presentation* (4), day of registration relative to the start (-60, 50; median if
  missing).

Variables that the data holder is assumed not to have. They are used by no method and no result, but requests can depend on
them.

- Bank: logarithm of one plus the duration of the last call, logarithm of one plus the number of earlier contacts.
- Credit: payment delay of at least one month in September, decimal logarithm of one plus the payment in September.
- Diabetes: indicators of the most frequent recorded payer code and of the most frequent recorded medical specialty.
- Students: logarithm of one plus the number of clicks before day 28 of the presentation, mean assessment score (0 without
  assessment).

## 3 Results

The same twelve results are computed in every data set.

1. difference in *y* between the groups
2. difference in *y* in subgroup 1
3. difference in *y* in subgroup 2
4. mean of *y*
5. mean of *y* in subgroup 3
6. difference in *o* between the groups
7. mean of *o* in subgroup 2
8. difference in *y* adjusted for all covariates by inverse probability weighting (logistic regression of *t* on all
   covariates, probabilities cut at 0.02 and 0.98)
9. the same in subgroup 2
10. log odds ratio of the group in a logistic regression of *y* on the group and all covariates
11. log odds ratio of a first covariate in this regression: housing loan (Bank), delay in August (Credit), discharge to home
    (Diabetes), previous attempt (Students)
12. log odds ratio of a second covariate in this regression: age (Bank, Credit), inpatient visits (Diabetes), deprivation
    (Students)

Results 1 to 7 are called simple results, results 8 to 12 regression results. All regressions contain a constant and a ridge
penalty of 10^-6. Adjusted differences take the estimation of the probabilities into account in their standard errors.

## 4 Requests for erasure

In every replicate, the original data are drawn from the data set with replacement, with the size of the data set. Then a new
pattern of requests is drawn as follows.

- One to six variables (each number with equal probability) are drawn without replacement from *t*, *y*, the recorded variables,
  the second outcome and the variables that the data holder does not have. All variables are standardised and cut at -2 and 2;
  the classes of nominal variables get random normal scores.
- The logarithm of the odds of a request has one of three forms with equal probability: a linear function with normal
  coefficients, in which half of the variables (rounded up) also interact with *t* or *y*; a random tree with three levels of
  splits at the values of random people and normal values in the leaves; or minus the mean squared distance from a random person.
  Variables and tree are drawn again if the tree does not split the people.
- The standard deviation of the log odds is uniform between 0.25 and 1.5, and the expected share of the erased records is uniform
  between 3% and 25%.
- Every recorded variable, including the second outcome, is left out of the choice of the totals with probability 1/5, as if the
  data holder did not think of it.

Six of the twelve results are drawn as planned results, for which the totals are chosen. The other six are reported separately
as results that were not planned.

In a second scenario, the probability of a request is proportional to the published shares of patients who opted out of the use
of their data in England, by age and sex (Tazare et al., BJGP Open 2024, doi 10.3399/BJGPO.2024.0020) and by ethnic group (Piel et
al., Journal of Public Health 2018, doi 10.1093/pubmed/fdy059), as far as a data set contains these variables. The expected share
of erased records is 5%. The planned results and the variables that are left out are drawn as before.

## 5 Methods

All stored information of a method together satisfies differential privacy with epsilon = 1 and delta = 10^-6 (addition or
removal of one person). Apart from the synthetic records, only normal noise is used, and its standard deviation follows from the
exact formula for the Gaussian mechanism: 4.2247 for a sensitivity of one.

**PTC.** The cells are formed by *t*, *y* and subgroup 1 (8 cells). The numbers of people in the cells and the totals of a
vector *g* of features, whose length is at most one for every person, are stored with noise. The features are chosen in three
steps.

- Pilot sample. 3,000 artificial records are drawn from a normal copula. Every variable is a monotone function of a normal
  variable. A nominal variable has one normal variable per class except the first one, and its class is the one with the largest
  sum of this variable and a constant; the constants reproduce the noisy distribution of the classes. The distributions of the
  variables and the matrix of the correlations of their normal scores are computed from the original data with noise. They use
  one tenth of the privacy budget (inverse variance of the noise), one quarter of it for the distributions and three quarters for
  the matrix. The totals use the other nine tenths. No other data are needed.
- Contributions. For every record, a vector **y** holds the contributions (influence values) to the planned results, with the
  estimates of the pilot sample (ridge penalty 0.01 in regressions) and divided by their standard deviations, and the recorded
  variables that are not left out, separately for the four groups of *t* and *y*. The recorded variables together have one quarter
  of the weight of the planned results.
- Criterion. The features minimise, over the features *g* and the coefficients *B* and *d*,

  kappa^2 max E_Q |**y** - d_c - B g|^2 + sigma^2/n^2 (|B|^2 + |d|^2),   kappa^2 = rho^2 (L - 1/L)^2/4 + rho/((1 - 2 rho) n).

  Here *d_c* are constants for the cells, sigma is the standard deviation of the noise, *n* is the noisy number of people from the
  statistics of the pilot sample (with external pilot samples, it is taken as public), rho = 0.1 and L = 2. The maximum is taken
  over all distributions Q of the erased records in which no group of people has more than twice its share in the data. The
  solution is the projection of the contributions onto an ellipsoid, which is computed by a quasi-Newton method. A planned result
  that cannot be computed in a pilot sample, for example because a group is empty, is left out of the criterion.

As a variant, the maximum is replaced by the mean over all people (with 1 - rho in place of 1 - 2 rho), and the term with *d* is
left out.

The remaining records get the weights 1 + exp(a + b'g) that reproduce the stored totals up to the noise, and results are
corrected for the remaining difference. The reported interval assumes that unknown reasons change the odds of a request by a
factor of at most L = 2 and has a nominal coverage of 95%. L = 1.5 and L = 3 are reported in addition in the main run.

**Other choices of the totals.** They use the same cells, weights, corrections and intervals.

- Counts only: the numbers of people in the cells.
- Expected covariates: counts and the totals of two covariates in each of the four groups of *t* and *y*. Bank: age, balance.
  Credit: age, statement in August. Diabetes: age, inpatient visits. Students: deprivation, day of registration. They are scaled
  to the range from -1 to 1 with the constants in `public_data.py`.
- Selected covariates: counts and the totals of up to eight variables in each of the four groups, chosen one after the other so
  that they explain the planned results best in the pilot sample (a further variable has to raise the explained share of the
  variance by at least 0.02). The recorded variables and the two expected covariates are offered, as far as they are not left out.
- One total per result: counts and one total of the contributions to every planned result, all with the same relative
  precision, which is chosen with the criterion of the variant of PTC that takes the mean over all people.
- Release-optimal totals: counts and the features of the contributions to the planned results that minimise the error of the
  noisy totals themselves, E|**y** - d_c - B g|^2 + sigma^2/n^2 (|B|^2 + |d|^2), that is, as if no record remained after the
  erasures. This is the optimal release of means with normal noise (Nikolov and Tang, 2024).

The last three rules use the same private pilot sample as PTC, with the same part of the budget.

**Direct release.** The planned results are computed once with noise, with the same total budget and an external pilot sample of
1,000 people from the same population, which is an advantage over the other methods.

- Regressions. The coefficients of the pilot sample (ridge penalty 0.01) are improved by two noisy Newton steps with the original
  data, in coordinates in which the second derivatives of the pilot sample are the unit matrix. The contribution of every person is
  limited in its length. The limit is the quantile of the pilot sample (80, 90, 95, 98, 99, 99.5 or 100%) with the smallest sum of
  the squared errors from the noise and from the parts that are cut off, whose mean is supplied by the pilot sample. (For the
  second derivatives, the noise of a single element of their matrix is counted.) The second derivatives come from the original
  data, with at most 15% of the budget, if the expected norm of the error of their noise is at most 0.5, and from the pilot sample
  otherwise (in this case, the steps are shortened to 0.7). The pilot sample also supplies their change between the steps, and
  eigenvalues below 0.2 are raised to 0.2. The steps share what remains of 35% of the budget.
- Results. Given these coefficients, every planned result is a function of totals: numbers of people and sums of outcomes in the
  groups, the same with inverse probability weights, and the sums of the influence values that carry out a further step of the
  coefficients. These totals receive 65% of the budget, or the whole budget if no regression result is planned. They are stored as
  counts of the cells and as release-optimal totals for the contributions to the planned results and, with a weight of 0.03, the
  totals themselves. In this choice, one person is added whose contributions are 1.5 times those of a random pilot record, because
  large data can contain larger contributions than a small pilot sample. A regression in the pilot sample expresses all totals by
  the stored ones.
- Intervals. The whole procedure, with the same features, is repeated 200 times with original data and pilot samples that are
  drawn from the pilot sample. The half width of the interval is the 95% quantile of the absolute errors of these repetitions
  (without those in which a result cannot be computed). It thus contains the noise, the limits and the error of the pilot sample.

**Private synthetic records.** Records from an adaptive tree of noisy two-way marginals (MST, McKenna, Miklau and Sheldon) with
the whole budget replace the original data. They come without intervals.

**Remaining records.** The results without any correction.

**PTC with other pilot samples.** To examine the role of the pilot sample, PTC is also run with external pilot samples of 1,000
people from other sources, without the private sample and with the whole budget for the totals: the same population; another
population (Bank: clients aged 45 and over; Credit: clients aged 40 and over; Diabetes: the first tenth of the rows by time;
Students: presentation 2013B); another composition (probabilities proportional to the exponential of a random linear function of
all recorded variables with a standard deviation of one); the same population with outcomes that are exchanged at random between
the people (*y* and *o* together); the same population with every variable exchanged at random (*y* and *o* together). The direct
release uses the same external sample from the same population.

## 6 Measures

All deviations and half widths are divided by the standard error of the result in the original data.

- Coverage: share of the intervals that contain the result of the original data.
- Precision: mean half width of the intervals, and in addition the median, because a few very wide intervals can determine the
  mean.
- Deviation: root mean square deviation of the estimate from the result of the original data, and the share of estimates that
  deviate by more than one standard error.

They are computed in every data set, separately for planned and not planned results, and for the direct release also separately
for simple and regression results. Methods are compared by the ratio of their mean half widths and of their root mean square
deviations, with 95% intervals from 2,000 bootstrap samples of the replicates. Results for which a method gives no estimate or no
interval are left out of its averages, and their number is reported.

The expectations for the main run (Section 7) are:

1. The intervals of PTC for L = 2 contain the original results in at least 95% of the cases in every data set, for planned and for
   not planned results. Since 95% is also the nominal value, the expectation counts as met if 95% is not above the upper end of
   the 95% interval of the coverage (from the same bootstrap samples).
2. For planned results, the mean half width of PTC is smaller than that of each of the five other choices of the totals in every
   data set, and the 95% interval of the ratio excludes one.

The expectation for the run on pilot samples is that the intervals of PTC also contain at least 95% of the original results with
every other source of the pilot sample, in the same sense.

No expectation is stated for the root mean square deviation. In the trial runs, it was similar for PTC and for the best of the
other choices, because many of the random patterns are harmless for most results. No expectation is stated for the comparison
with the direct release either, because it was improved shortly before this protocol. Expectations that are not met will be
reported as such.

## 7 Runs

| Run | Replicates per data set | Seeds | Methods |
|---|---|---|---|
| main | 200 | 0 to 199 | all methods of Section 5, but of the external pilot samples only the one from the same population |
| published pattern | 50 | 1000 to 1049 | the same |
| privacy parameter | 50 each for epsilon = 0.25, 0.5, 2, 4 | 2000 to 2049 | PTC and the five other choices of the totals |
| pilot samples | 50 | 3000 to 3049 | PTC with the six pilot samples |

## 8 Program

The program was finished before the download and tested with artificial files that have the documented columns. It will be
published in this repository together with the results. SHA-256 hashes of its files at the time of this protocol:

| File | SHA-256 |
| --- | --- |
| `analyses.py` | `0651f3df3ae6c4fed4dc9035c0575af5e983f95837560e139e7afd27eecb2cb4` |
| `batch.py` | `d872ad5cee372e1b63e2a2343576e300cc1070d1648bc59c72a5043f839d6724` |
| `choice.py` | `4a3c9fa3a7bd91b68c43277f9aa74168f66d3963555e8c2e0e736cdca0a27248` |
| `copula.py` | `9367dd59be407b04e7b04038e28996a8fb9f3670435dcfc5369ef5b3ec05d5ac` |
| `direct.py` | `00c468ae8beb94fdaf1d919e9216f129c4dfd52985646b28e889cbad01f708ba` |
| `evaluate.py` | `d24317256d29409557f22cb419494054dedc990e73e54d5036071897cf10fc38` |
| `jobs_validation.py` | `d642141b4eea0f294c6acb03e30e6846b0db84da55745edff41b9a93bdef65f0` |
| `leaving.py` | `e5a63ad92f7d8b43d9543f5e2aaece27f16f0d33a8cda03c8a960e8e999b5dac` |
| `mechanisms.py` | `a6de506e67b6c7071e6356da941dd70fb022918d520ca72510a1cf6f819243f8` |
| `methods.py` | `5c3a22170aa7ea6a13457ab8de715fc26a073b86314d081af4e964320810ec29` |
| `mst.py` | `04b4a04fbe845955e07afd2d00d37c917e5743ff530fc5c77bea28fb08c217a8` |
| `pilot.py` | `9a6b60d21545f05204e628c338c739c264fb60b18f71068fdd50d86274f66306` |
| `prepare_public.py` | `840ccc32730dc2d9577a8dc3318679ece8c7ecd176820657c512b98ff6765409` |
| `ptc.py` | `cd3afa4fd01d59efe42c65f526cc83aacb5d1109b1eb9df4e2f59aa808723fdd` |
| `public_data.py` | `25acd71833dc40df8e162be3325e1c71974751cea3bf7eca9e3949267f2fd2bc` |
| `run_main.py` | `6e1daabb30e2705472ca700aa149ce85c503c76e42f23ccac5113e06df145f88` |
| `run_validation.py` | `634861f26a50cbd4f73cd4d9dfed4be44be3b13f1ebd45d90ced72a251f5bca1` |
| `studies.py` | `1e17e8a4a131d6f1ca952a35107487d6ef2b322c9be3e725c017f4b2bf9a888e` |

If an original file does not have the documented form, only the lines that read it will be changed, and the change will be listed.
