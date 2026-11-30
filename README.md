# Reproducibility files

**Gender, Achievement, and Field of Study among 2022 Exit-Assessment Takers in Colombia: Evidence from Linked National Assessments**

(Version 1 title: *Gender, Achievement, and Horizontal Stratification in Higher Education: Field-Specific Evidence from Large-Scale National Assessments in Colombia*.)

Ricardo L. Gómez (corresponding author, rleon.gomez@udea.edu.co) and
Ana María Suárez-Mesa
College of Education, University of Antioquia, Medellín, Colombia 050013

This repository contains the de-identified data, analysis code, and complete
output required to reproduce every result reported in the article. No external
data download, registration, or permission is required for the version 1 analyses or for scripts 05-08. Scripts 00, 09 and 10 need the Icfes source files.

---

## Version 2 (revision after peer review, November 2026)

Version 2 of the article studies the field of study of **students who took the
higher education exit assessment (Saber Pro) in 2022**. The files described
further below reproduce version 1 and are kept for the record.

**Correction.** The Saber Pro 2022-2 source file lists 2,735 records twice.
Version 1 kept both copies for linked students, so its analytic file has
126,366 rows for 124,342 students. Use the files ending in `_dedup.csv`.
Saber Pro takers may not yet have graduated (institutions may register students
with at least 75 percent of credits), so taking the assessment does not show
that a degree was completed, as version 1 stated.

| Script (in `02_Code/Python/`) | Purpose | Needs raw files |
|---|---|---|
| `00_sample_flow.py` | De-duplicated sample, denominators, flow counts | yes |
| `multinomial.py` | Multinomial model shared by 05-07 | |
| `05_fit_multinomial.py` | NUTS fit, with and without socioeconomic level | no |
| `06_revision_estimates.py` | Average marginal effects, equivalence, offsets, calibration | no |
| `07_sensitivity.py` | Laplace, priors, repeated records, weighting, tipping point | no |
| `08_revision_figures.py` | Sample-flow, difference, and risk-ratio figures | no |
| `09_extract_extended.py` | School, institution, department, age, continuous scores | yes |
| `10_extended_sensitivity.py` | Covariates, splines, clustering, fixed effects | yes (via 09) |

```bash
pip install -r 02_Code/Python/requirements.txt
python 02_Code/Python/05_fit_multinomial.py
python 02_Code/Python/06_revision_estimates.py
python 02_Code/Python/07_sensitivity.py
python 02_Code/Python/08_revision_figures.py
```

Tested with Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, JAX 0.12.1,
NumPyro 0.22.0. Seed 20260616. With the raw files, first run
`00_sample_flow.py`, then `09_extract_extended.py` and
`10_extended_sensitivity.py`, setting `ICFES_RAW_ROOT`. Script 09 writes to
`01_Data/restricted/`, which is excluded from version control and must not be
shared. Outputs are in `03_Results/Tables/revision/` and
`03_Results/Figures/revision/`.

**Re-identification.** The released files carry no names or identifiers, but
some combinations of variables are rare. Do not attempt to identify anyone.

---

## Quick start (version 1)

From this directory:

```bash
pip install -r 02_Code/Python/requirements.txt

python 02_Code/Python/01_fit_disaggregated.py     # field-specific models
python 02_Code/Python/02_selection_weighting.py   # population benchmarking and reweighting
python 02_Code/Python/04_make_figures.py          # figures
```

Total runtime is approximately two minutes on a standard laptop. The scripts
overwrite the contents of `03_Results/`, which are supplied pre-computed so
that results can be inspected without running anything.

An R implementation of the same models is provided in `02_Code/R/` for readers
who prefer it. The two implementations agree to within Monte Carlo error.

---

## Contents

```text
.
|-- README.md                      This file
|-- CODEBOOK.md                    Variable definitions and construction rules
|-- MANIFEST.md                    Complete file listing
|-- 01_Data/
|   |-- analytic_model_field_data.csv    Main analytic file, knowledge area outcome
|   |-- analytic_model_data.csv          Same sample, binary STEM outcome
|   |-- analytic_model_cell_counts.csv   Cell counts, binary outcome
|   |-- selection_cell_counts.csv        Population denominators by cell
|   `-- selection_rates_marginal.csv     Population denominators, marginal
|-- 02_Code/
|   |-- Python/
|   |   |-- bayes_model.py               Model implementation
|   |   |-- 01_fit_disaggregated.py      Field-specific models
|   |   |-- 02_selection_weighting.py    Benchmarking and reweighting
|   |   |-- 03_population_scan.py        Builds denominators from raw records
|   |   |-- 04_make_figures.py           Figures
|   |   `-- requirements.txt
|   `-- R/
|       |-- 00_install_packages.R
|       |-- 01_build_from_raw_and_analyze.R
|       |-- 02_reproduce_from_processed.R
|       `-- 03_disaggregated_by_field.R
|-- 03_Results/
|   |-- Tables/{aggregate,disaggregated,selection}/
|   `-- Figures/{aggregate,disaggregated,selection}/
`-- 04_Model/
    `-- bayesian_logistic_laplace_fit.rds
```

---

## Data

### analytic_model_field_data.csv

The primary analytic file. One row per student, 126,366 rows, 8 columns.

| Variable | Type | Description |
|---|---|---|
| `gender` | factor | `Men` or `Women` |
| `nse_model` | factor | Individual socioeconomic index from the secondary examination; `NO INFO` where missing |
| `sb11_period` | factor | Secondary examination administration, `20142` through `20182` |
| `math_q` | ordered | Within-cohort mathematics quintile, `Q1` to `Q5` |
| `science_q` | ordered | Within-cohort natural sciences quintile |
| `language_q` | ordered | Within-cohort language quintile |
| `STEM_AREA` | binary | 1 if the programme falls in the conventional STEM grouping |
| `area_conocimiento` | factor | Knowledge area, eight categories |

Quintiles are computed on the **full population of examinees in each secondary
administration**, before linkage to higher education records. `Q5` therefore
denotes the top fifth of all students taking the examination in that cohort,
not the top fifth of this sample. This property is what makes the population
benchmarking in `02_selection_weighting.py` possible.

### selection_cell_counts.csv

Population denominators. One row per combination of gender, all three
achievement quintiles, and cohort, with 2,119 cells covering 2,792,844
secondary examinees.

| Variable | Description |
|---|---|
| `N_pop` | Examinees in the cell, full secondary cohort |
| `n_linked` | Of those, the number appearing in the analytic sample |

The ratio `n_linked / N_pop` is the probability that a student with those
characteristics takes the exit assessment and enters the analytic population.
This file contains counts only, no individual records.

### Privacy

All individual identifiers have been removed. The files contain no student
identification numbers, no assessment linkage keys, no institution names, no
programme names, and no geographic identifiers. Cell counts in
`selection_cell_counts.csv` are aggregates.

---

## Code

### bayes_model.py

Bayesian logistic regression with a Laplace approximation. The linear
predictor is

```text
logit(p) = b0 + b1*Women
           + MathQ + SciQ + LangQ + NSE + Cohort
           + Women x MathQ + Women x SciQ + Women x LangQ
```

with treatment contrasts throughout, reference categories `Men` and `Q1`.
Priors are Normal(0, 2.5) for the intercept, Normal(0, 1.5) for main effects,
and Normal(0, 1.0) for interactions. The posterior mode is located by
penalised Newton-Raphson using the analytic Hessian, and the posterior is
approximated by a multivariate normal centred at the mode with covariance
equal to the inverse Hessian. Default 8,000 draws, seed 20260616.

### 01_fit_disaggregated.py

Fits one model per knowledge area, with the outcome defined as enrolment in
that area versus any other area, for all eight areas. Writes predicted
probabilities, same-quintile gender contrasts, one-quintile offset contrasts,
and the region of practical equivalence probabilities.

### 02_selection_weighting.py

Computes the probability of entering the analytic population for each gender
and achievement quintile against the full secondary cohort, then constructs
inverse probability weights at the joint cell level, trims them at the 99th
percentile, normalises them to preserve sample size, and refits the four STEM
field models weighted.

### 03_population_scan.py

Documents how `selection_cell_counts.csv` was constructed from the raw
secondary examination files. **Not required for reproduction**, since its
output is already supplied. Included for transparency. Requires authorized
access to the raw records; see below.

### Reproducibility controls

| Environment variable | Meaning | Default |
|---|---|---|
| `STEM_SEED` | Random seed | `20260616` |
| `STEM_DRAWS` | Posterior draws | `8000` |
| `STEM_ROPE` | Equivalence threshold, probability points | `0.01` |
| `STEM_WEIGHT_TRIM` | Weight trimming percentile | `99` |

Example:

```bash
STEM_DRAWS=2000 python 02_Code/Python/01_fit_disaggregated.py
```

---

## Results

### 03_Results/Tables/disaggregated/

| File | Content |
|---|---|
| `01_field_shares_by_gender.csv` | Unadjusted enrolment shares by field and gender |
| `03_field_predicted_probabilities.csv` | Predicted enrolment probability by field, gender, quintile |
| `04_field_gender_contrasts_same_quintile.csv` | Gender differences at equal achievement, with equivalence probabilities |
| `05_field_offset_contrasts.csv` | Women at quintile k+1 versus men at quintile k |
| `06_field_fit_status.csv` | Field sizes, base rates, convergence |
| `08_run_info.csv` | Seed, draws, sample size |

### 03_Results/Tables/selection/

| File | Content |
|---|---|
| `01_selection_rate_by_gender_quintile.csv` | Probability of entering the analytic population |
| `02_ipw_vs_unweighted_contrasts.csv` | Primary and reweighted estimates side by side |

### 03_Results/Tables/aggregate/

Results from the pooled binary STEM specification, retained so that the
consequences of aggregation can be inspected directly.

### Figures

| File | Content |
|---|---|
| `disaggregated/fig01_gender_gap_by_field` | Gender differences by field and quintile, all eight areas |
| `disaggregated/fig02_predicted_probability_stem_fields` | Predicted probabilities, four STEM fields |
| `selection/fig03_population_and_reweighting` | Population composition and reweighted engineering estimates |

All figures are supplied in PNG and PDF.

---

## Rebuilding from raw records

The raw assessment files are not redistributed here because they are large and
contain student-level linkage keys. They are available from the Colombian
Institute for Educational Evaluation open data repository at
https://www.icfes.gov.co/data-icfes/.

To rebuild from raw records, arrange them as follows:

```text
<root>/
|-- dataSaber11/          SB11_20142.txt ... SB11_20182.TXT
|-- dataSaberPro/         assessment files and programas_SNIES.xlsx
`-- cruces-SB11-SBPRO/    linkage key files
```

then run `02_Code/R/01_build_from_raw_and_analyze.R` to regenerate the
analytic file, and

```bash
ICFES_RAW_ROOT=<root> python 02_Code/Python/03_population_scan.py
```

to regenerate the population denominators. Delimiters differ across cohort
files and are detected automatically from the header line.

---

## Scope

The analytic population consists of students who took the higher education exit
assessment (Saber Pro) in 2022 and whose Saber 11 record, from the nine
administrations between 2014-2 and 2018-2, could be linked. Taking Saber Pro is
a graduation requirement, but students may take it before graduating, so these
records do not show degree completion. Only one exit year is observed. The
results describe this population; they are not estimates of enrolment among all
secondary leavers.

The secondary cohort provides a denominator that shows how the linked sample
differs from it. Weighting to that denominator
(`02_selection_weighting.py` for version 1, `07_sensitivity.py` for version 2)
is a check of sensitivity to composition and does not correct selection related
to field of study or to unmeasured traits.

---

## Reporting checklists

`05_Reporting_checklists/` holds the completed STROBE checklist for
cross-sectional studies and the completed SAGER checklist for the reporting of
sex and gender information, each provided in Word and PDF. Locations are given
as section names, since the article has no page numbers.

## How to cite

Published article (version 1):

Gómez, R. L., & Suárez-Mesa, A. M. (2026). Gender, achievement, and horizontal
stratification in higher education: Field-specific evidence from large-scale
national assessments in Colombia. *F1000Research*.
https://doi.org/10.12688/f1000research.189385.1

A revised version (version 2, title above) is in preparation and corrects the
sample used in version 1. This section will be updated when it is published.

To cite these materials, use the Zenodo record for the release you used.
Machine-readable metadata is in `CITATION.cff`.

---

## Contact

Ricardo L. Gómez, College of Education, University of Antioquia, Medellín,
Colombia 050013. Email: rleon.gomez@udea.edu.co
