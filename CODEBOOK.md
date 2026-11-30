# Codebook

**Disaggregating the STEM Gender Gap: Field-Specific Evidence from Large-Scale National Assessments in Colombia**

---

## 0. Version 2 changes

- `analytic_model_field_data_dedup.csv` (124,342 rows, one per student) and
  `selection_cell_counts_dedup.csv` replace the version 1 files, which counted
  2,024 students twice.
- The higher education assessment is taken near the end of undergraduate study;
  taking it does not show that a degree was completed.
- The four-area STEM grouping, including health sciences, is a classification
  adopted by the authors; no official source for it was confirmed.
- Estimates are average marginal effects from one multinomial model. The
  "held at Q3" and modal-category conventions in section 5 apply to version 1
  (and to `conditional_profile_*.csv`).
- Revision tables: `diff` is women minus men in percentage points; `rr` is the
  risk ratio women/men; `lo`, `hi`, `rr_lo`, `rr_hi` bound 95 percent
  intervals; `pr_rr_080_125` (and similar) is the posterior probability that
  `rr` lies in that range; `pr_abs_1pp` that the absolute difference is under
  one point. `_ses` and `_noses` mark models with and without socioeconomic
  level.

## 1. Data sources

Two compulsory national assessments administered by the Colombian Institute for
Educational Evaluation:

- A **secondary exit examination**, taken at the end of high school by
  students completing secondary education.
- A **higher education competency assessment**, taken near the end of an
  undergraduate programme, which is a graduation requirement.

Individual records are linked through official crosswalk files supplied by the
institute. The analytic sample covers students who took the higher education
assessment in 2022 and whose secondary records fall in the nine administrations
from 2014 second semester through 2018 second semester.

| Population | N |
|---|---|
| Secondary examinees, nine cohorts, valid gender and achievement | 2,792,844 |
| Linked to a 2022 higher education record and analysable (version 1 file, with repeated records) | 126,366 |
| Distinct students, version 2 | 124,342 |

---

## 2. Variables in `analytic_model_field_data.csv`

### gender

Factor with levels `Men`, `Women`. Taken from the secondary examination
record. Source values are normalised: `M`, `MASCULINO`, `HOMBRE`, `MALE` map to
`Men`; `F`, `FEMENINO`, `MUJER`, `FEMALE` map to `Women`. Records with no
resolvable value are excluded.

`Men` is the reference category in all models.

### nse_model

Factor. The individual socioeconomic index recorded in the secondary
examination, with levels `NO INFO`, `NSE1`, `NSE2`, `NSE3`, `NSE4`, where
higher numbers indicate higher socioeconomic standing. Missing values are
coded `NO INFO` and retained as a category rather than dropped. The first
sorted level is the model reference.

### sb11_period

Factor identifying the secondary examination administration, one of `20142`,
`20151`, `20152`, `20161`, `20162`, `20171`, `20172`, `20181`, `20182`. The
first four digits are the calendar year and the fifth is the semester. Included
as a covariate to absorb cohort effects. The first sorted level is the model
reference.

### math_q, science_q, language_q

Ordered factors with levels `Q1` through `Q5`, constructed from the continuous
scores in mathematics, natural sciences, and critical reading respectively.

**Construction.** Within each secondary administration, the continuous score
distribution of **all examinees in that administration** is divided at the
20th, 40th, 60th, and 80th percentiles. Quintiles are assigned before linkage
to higher education records.

This ordering matters. Because quintiles are computed on the full cohort rather
than on the linked subsample, `Q5` denotes the top fifth of all students taking
the examination in that cohort. The analytic sample is consequently not evenly
distributed across quintiles: it contains 5.3 percent `Q1` and 38.8 percent
`Q5` on mathematics, reflecting that higher-achieving students are more likely
to complete a degree. Population-referenced quintiles are what permit the
denominators in `selection_cell_counts.csv` to be defined.

Percentile cutpoints use the standard linear interpolation definition
(equivalent to R's `quantile` type 7). Intervals are closed on the right and
include the lowest value. Where ties produce fewer than five distinct
cutpoints, quintiles are assigned on average ranks instead.

`Q1` is the reference category in all models.

### STEM_AREA

Binary. Takes the value 1 if the programme falls in the conventional STEM
grouping adopted here, which comprises engineering
and architecture, health sciences, mathematics and natural sciences, and
agronomy and veterinary sciences. Takes the value 0 otherwise. Retained so that
the pooled specification can be compared against the disaggregated one.

### area_conocimiento

Factor with eight levels, assigned by merging the programme code against the
national higher education information system registry.

| Level (as stored) | English label | STEM |
|---|---|---|
| Ingeniería, arquitectura, urbanismo y afines | Engineering, architecture and urbanism | Yes |
| Ciencias de la salud | Health sciences | Yes |
| Matemáticas y ciencias naturales | Mathematics and natural sciences | Yes |
| Agronomía, veterinaria y afines | Agronomy and veterinary sciences | Yes |
| Economía, administración, contaduría y afines | Economics, business and accounting | No |
| Ciencias sociales y humanas | Social sciences and humanities | No |
| Ciencias de la educación | Education | No |
| Bellas artes | Fine arts | No |

Records with no resolvable area are excluded. Scripts normalise these labels by
stripping accents and upper-casing before matching, so encoding differences do
not affect results.

---

## 3. Variables in `selection_cell_counts.csv`

One row per combination of `gender`, `math_q`, `science_q`, `language_q`, and
`sb11_period`. 2,119 cells.

| Variable | Description |
|---|---|
| `gender`, `math_q`, `science_q`, `language_q`, `sb11_period` | Cell definition, coded as above |
| `N_pop` | Number of secondary examinees in the cell across the full cohort |
| `n_linked` | Number of those who appear in the analytic sample |

The quantity `n_linked / N_pop` estimates the probability that a student with
those characteristics reaches degree completion and enters the analytic
population. Its inverse is used as a weight in
`02_Code/Python/02_selection_weighting.py`.

`selection_rates_marginal.csv` collapses these cells to one achievement
dimension at a time and adds `selection_rate_pct`, the percentage form of the
same quantity.

---

## 4. Variables in results tables

### Contrast tables

| Variable | Description |
|---|---|
| `field_id`, `field_label` | Knowledge area |
| `subject`, `subject_label` | Achievement dimension varied in the comparison |
| `quintile` | Achievement quintile at which the comparison is made |
| `diff_pp` | Posterior median difference in predicted enrolment probability, women minus men, in percentage points |
| `lo_pp`, `hi_pp` | Bounds of the 95 percent credible interval |
| `pr_women_higher` | Posterior probability that women's enrolment probability exceeds men's |
| `pr_rope` | Posterior probability that the absolute difference is below one percentage point |
| `spec` | In reweighting output, `unweighted` or `IPW` |

`pr_rope` supports positive statements of equivalence. A value near 1 indicates
the difference is credibly within one percentage point of zero, which is a
stronger claim than failing to detect a difference.

### Offset contrast table

`comparison` reads, for example, `Women Q4 vs Men Q3`, and `diff_pp` is the
difference in predicted probability between women at the higher quintile and
men at the lower one. Negative values mean that women who outperform men by a
full quintile remain less likely to enrol.

### Predicted probability table

`median`, `lo`, `hi` are the posterior median and 95 percent credible interval
of the predicted enrolment probability, expressed as percentages, at the
covariate profile described below.

---

## 5. Model conventions

All models hold the two non-focal achievement dimensions at `Q3` and set the
socioeconomic index and cohort to their modal values in the estimation sample.
The focal achievement dimension varies from `Q1` to `Q5`.

Predicted probabilities from the eight separately fitted field models are not
constrained to sum to unity. Across gender and quintile combinations they sum
to between 98.8 and 104.2 percent.

---

## 6. Exclusions

Records are excluded if gender cannot be resolved, if any of the three
achievement quintiles is missing, or if the knowledge area is missing or
recorded as unavailable. No other exclusions are applied.
