# Manifest

Complete listing of files in this bundle. Sizes in kilobytes.

| File | Size (KB) | Description |
|---|---|---|
| `01_Data/analytic_model_cell_counts.csv` | 9 | Cell counts for the binary outcome |
| `01_Data/analytic_model_data.csv` | 3,360 | Same sample with the binary STEM outcome |
| `01_Data/analytic_model_field_data.csv` | 8,007 | Primary analytic file, one row per student, knowledge area outcome |
| `01_Data/selection_cell_counts.csv` | 55 | Population denominators by joint cell, 2,792,844 examinees |
| `01_Data/selection_rates_marginal.csv` | 1 | Population denominators collapsed to one achievement dimension |
| `02_Code/Python/01_fit_disaggregated.py` | 5 | Fits one model per knowledge area |
| `02_Code/Python/02_selection_weighting.py` | 5 | Population benchmarking and inverse probability weighting |
| `02_Code/Python/03_population_scan.py` | 6 | Builds population denominators from raw records, not required |
| `02_Code/Python/04_make_figures.py` | 7 | Generates all figures |
| `02_Code/Python/bayes_model.py` | 7 | Bayesian logistic regression with Laplace approximation |
| `02_Code/Python/requirements.txt` | 0 | Python dependencies |
| `02_Code/R/00_install_packages.R` | 2 | Installs required R packages |
| `02_Code/R/01_build_from_raw_and_analyze.R` | 30 | Rebuilds the analytic file from raw records |
| `02_Code/R/02_reproduce_from_processed.R` | 18 | Pooled binary STEM analysis |
| `02_Code/R/03_disaggregated_by_field.R` | 22 | Field-specific models, R implementation |
| `03_Results/Figures/aggregate/01_observed_stem_rate_by_quintile_gender.pdf` | 20 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/01_observed_stem_rate_by_quintile_gender.png` | 380 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/02_bayesian_predicted_probability_by_quintile_gender.pdf` | 19 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/02_bayesian_predicted_probability_by_quintile_gender.png` | 441 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/03_bayesian_gender_difference_same_quintile.pdf` | 17 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/03_bayesian_gender_difference_same_quintile.png` | 220 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/04_one_quintile_offset_contrast.pdf` | 18 | Figures from the pooled specification |
| `03_Results/Figures/aggregate/04_one_quintile_offset_contrast.png` | 252 | Figures from the pooled specification |
| `03_Results/Figures/disaggregated/fig01_gender_gap_by_field.pdf` | 41 | Field-specific figures |
| `03_Results/Figures/disaggregated/fig01_gender_gap_by_field.png` | 280 | Field-specific figures |
| `03_Results/Figures/disaggregated/fig02_predicted_probability_stem_fields.pdf` | 39 | Field-specific figures |
| `03_Results/Figures/disaggregated/fig02_predicted_probability_stem_fields.png` | 438 | Field-specific figures |
| `03_Results/Figures/selection/fig03_population_and_reweighting.pdf` | 26 | Population composition and reweighting figure |
| `03_Results/Figures/selection/fig03_population_and_reweighting.png` | 153 | Population composition and reweighting figure |
| `03_Results/Tables/aggregate/00_key_saberpro2022_by_saber11_period.csv` | 0 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/01_saberpro2022_area_counts.csv` | 0 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/03_sample_summary_by_gender.csv` | 0 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/04_observed_beta_binomial_stem_rates.csv` | 3 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/05_observed_beta_binomial_gender_contrasts.csv` | 1 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/06_bayesian_logistic_coefficients.csv` | 4 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/07_bayesian_predicted_probabilities.csv` | 2 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/08_bayesian_gender_contrasts_same_quintile.csv` | 1 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/09_bayesian_one_quintile_offset_contrasts.csv` | 1 | Results from the pooled binary STEM specification |
| `03_Results/Tables/aggregate/10_run_info.csv` | 0 | Results from the pooled binary STEM specification |
| `03_Results/Tables/disaggregated/01_field_shares_by_gender.csv` | 1 | Field-specific model results |
| `03_Results/Tables/disaggregated/03_field_predicted_probabilities.csv` | 29 | Field-specific model results |
| `03_Results/Tables/disaggregated/04_field_gender_contrasts_same_quintile.csv` | 16 | Field-specific model results |
| `03_Results/Tables/disaggregated/05_field_offset_contrasts.csv` | 14 | Field-specific model results |
| `03_Results/Tables/disaggregated/06_field_fit_status.csv` | 1 | Field-specific model results |
| `03_Results/Tables/disaggregated/08_run_info.csv` | 0 | Field-specific model results |
| `03_Results/Tables/selection/01_selection_rate_by_gender_quintile.csv` | 1 | Population composition and reweighted estimates |
| `03_Results/Tables/selection/02_ipw_vs_unweighted_contrasts.csv` | 17 | Population composition and reweighted estimates |
| `04_Model/bayesian_logistic_laplace_fit.rds` | 6,996 | Saved fitted model object from the pooled specification |
| `CODEBOOK.md` | 7 | Variable definitions and construction rules |
| `README.md` | 9 | Overview, quick start, and full documentation |

**50 files, 20.5 MB total.**

## Reproduction status

All values reported in the article were regenerated from this bundle and
matched to within Monte Carlo error (maximum absolute discrepancy 0.004
percentage points across twelve checked quantities). Run the three Python
scripts listed in README.md to repeat the check.
| `05_Reporting_checklists/STROBE_checklist_cross_sectional.docx` | 40 | Completed STROBE checklist, 22 items, cross-sectional studies |
| `05_Reporting_checklists/STROBE_checklist_cross_sectional.pdf` | 88 | Same checklist as PDF |
| `05_Reporting_checklists/SAGER_checklist.docx` | 38 | Completed SAGER checklist for sex and gender reporting |
| `05_Reporting_checklists/SAGER_checklist.pdf` | 46 | Same checklist as PDF |

## Version 2 additions

| File | Size (KB) |
|---|---|
| `01_Data/analytic_model_field_data_dedup.csv` | 7,858 |
| `01_Data/selection_cell_counts_dedup.csv` | 55 |
| `02_Code/Python/00_sample_flow.py` | 11 |
| `02_Code/Python/05_fit_multinomial.py` | 1 |
| `02_Code/Python/06_revision_estimates.py` | 5 |
| `02_Code/Python/07_sensitivity.py` | 4 |
| `02_Code/Python/08_revision_figures.py` | 6 |
| `02_Code/Python/09_extract_extended.py` | 3 |
| `02_Code/Python/10_extended_sensitivity.py` | 9 |
| `02_Code/Python/multinomial.py` | 8 |
| `03_Results/Figures/revision/fig1_sample_flow.pdf` | 16 |
| `03_Results/Figures/revision/fig1_sample_flow.png` | 288 |
| `03_Results/Figures/revision/fig1_sample_flow.tiff` | 418 |
| `03_Results/Figures/revision/fig2_differences.pdf` | 28 |
| `03_Results/Figures/revision/fig2_differences.png` | 263 |
| `03_Results/Figures/revision/fig2_differences.tiff` | 481 |
| `03_Results/Figures/revision/fig2_differences_noses.pdf` | 28 |
| `03_Results/Figures/revision/fig2_differences_noses.png` | 263 |
| `03_Results/Figures/revision/fig2_differences_noses.tiff` | 481 |
| `03_Results/Figures/revision/fig3_ratios.pdf` | 30 |
| `03_Results/Figures/revision/fig3_ratios.png` | 289 |
| `03_Results/Figures/revision/fig3_ratios.tiff` | 558 |
| `03_Results/Figures/revision/fig3_ratios_noses.pdf` | 29 |
| `03_Results/Figures/revision/fig3_ratios_noses.png` | 288 |
| `03_Results/Figures/revision/fig3_ratios_noses.tiff` | 558 |
| `03_Results/Tables/revision/by_ses_level.csv` | 10 |
| `03_Results/Tables/revision/calibration_noses.csv` | 8 |
| `03_Results/Tables/revision/calibration_ses.csv` | 8 |
| `03_Results/Tables/revision/conditional_profile_noses.csv` | 30 |
| `03_Results/Tables/revision/conditional_profile_ses.csv` | 30 |
| `03_Results/Tables/revision/math_vs_language_noses.csv` | 7 |
| `03_Results/Tables/revision/math_vs_language_ses.csv` | 7 |
| `03_Results/Tables/revision/mcmc_diagnostics.csv` | 1 |
| `03_Results/Tables/revision/offsets_noses.csv` | 26 |
| `03_Results/Tables/revision/offsets_ses.csv` | 26 |
| `03_Results/Tables/revision/overall_noses.csv` | 2 |
| `03_Results/Tables/revision/overall_ses.csv` | 2 |
| `03_Results/Tables/revision/same_quintile_noses.csv` | 31 |
| `03_Results/Tables/revision/same_quintile_ses.csv` | 31 |
| `03_Results/Tables/revision/sample_flow.csv` | 1 |
| `03_Results/Tables/revision/sens_extended.csv` | 145 |
| `03_Results/Tables/revision/sens_extended_noses.csv` | 145 |
| `03_Results/Tables/revision/sens_fixed_effects.csv` | 2 |
| `03_Results/Tables/revision/sens_fixed_effects_noses.csv` | 2 |
| `03_Results/Tables/revision/sens_math_quintile.csv` | 30 |
| `03_Results/Tables/revision/sens_tipping_point_noses.csv` | 1 |
| `03_Results/Tables/revision/sens_tipping_point_ses.csv` | 1 |
| `03_Results/Tables/revision/sens_weight_diagnostics.csv` | 1 |
