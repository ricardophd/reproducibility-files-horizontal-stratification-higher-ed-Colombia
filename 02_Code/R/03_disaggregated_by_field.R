# Disaggregated analysis: gender differences in field-of-study selection
# by knowledge area, conditional on high school performance quintile.
#
# Motivation: the binary STEM/non-STEM outcome aggregates engineering with
# health sciences. Because health sciences enrolment is heavily female in
# Colombia, the aggregate contrast can conceal a much larger engineering gap
# and a possibly reversed health gap. This script fits one Bayesian logistic
# model per knowledge area (area vs. all other areas), using the same priors,
# seed, posterior draws, and estimands as the binary STEM analysis, so that
# results are directly comparable to the main specification.
#
# Input : outputs/tables/02_analysis_data_minimal.csv  (preferred)
#         or data/processed/analytic_model_field_data.csv (de-identified)
# Output: outputs/tables/disaggregated/*.csv
#         outputs/figures/disaggregated/*.png|pdf
#         data/processed/analytic_model_field_data.csv (de-identified export)

find_repo_root <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[[1]]), winslash = "/"))
    return(normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = FALSE))
  }
  sourced_file <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
  if (!is.null(sourced_file)) {
    script_dir <- dirname(normalizePath(sourced_file, winslash = "/"))
    return(normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = FALSE))
  }
  normalizePath(getwd(), winslash = "/", mustWork = FALSE)
}

ROOT <- find_repo_root()

LOCAL_LIB <- file.path(ROOT, "r_libs")
if (dir.exists(LOCAL_LIB)) {
  .libPaths(c(normalizePath(LOCAL_LIB, winslash = "/"), .libPaths()))
}

required_packages <- c("data.table", "ggplot2", "scales", "MASS")
missing_packages <- setdiff(required_packages, rownames(installed.packages()))
if (length(missing_packages) > 0) {
  stop(
    "Missing packages: ", paste(missing_packages, collapse = ", "), "\n",
    "Run scripts/00_install_packages.R first."
  )
}

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(scales)
})

set.seed(as.integer(Sys.getenv("BAYES_STEM_SEED", "20260616")))
POSTERIOR_DRAWS <- as.integer(Sys.getenv("BAYES_STEM_DRAWS", "8000"))
ROPE <- as.numeric(Sys.getenv("BAYES_STEM_ROPE", "0.01"))
MIN_CELL_N <- as.integer(Sys.getenv("BAYES_STEM_MIN_FIELD_N", "1500"))

OUT_DIR <- file.path(ROOT, "outputs")
FIG_DIR <- file.path(OUT_DIR, "figures", "disaggregated")
TABLE_DIR <- file.path(OUT_DIR, "tables", "disaggregated")
PROCESSED_DIR <- file.path(ROOT, "data", "processed")
dir.create(FIG_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(TABLE_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(PROCESSED_DIR, recursive = TRUE, showWarnings = FALSE)

quintile_levels <- paste0("Q", 1:5)
subject_specs <- data.table(
  subject = c("math", "science", "language"),
  model_col = c("math_q", "science_q", "language_q"),
  label = c("Mathematics", "Natural sciences", "Language")
)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

normalize_label <- function(x) {
  y <- enc2utf8(as.character(x))
  y <- iconv(y, from = "UTF-8", to = "ASCII//TRANSLIT", sub = "")
  y <- toupper(trimws(y))
  gsub("\\s+", " ", y)
}

candidate_inputs <- c(
  file.path(OUT_DIR, "tables", "02_analysis_data_minimal.csv"),
  file.path(ROOT, "02_analysis_data_minimal.csv"),
  file.path(PROCESSED_DIR, "analytic_model_field_data.csv")
)
DATA_FILE <- candidate_inputs[file.exists(candidate_inputs)][1]

if (is.na(DATA_FILE)) {
  stop(
    "Could not find an input file with knowledge-area labels.\n",
    "Looked for:\n  ", paste(candidate_inputs, collapse = "\n  "), "\n\n",
    "The de-identified analytic_model_data.csv only contains the binary\n",
    "STEM_AREA outcome and cannot support field-level disaggregation.\n",
    "Copy 02_analysis_data_minimal.csv (written by\n",
    "scripts/01_build_from_raw_and_analyze.R) into outputs/tables/."
  )
}

message("Reading: ", DATA_FILE)
raw <- fread(DATA_FILE)

if (!"area_conocimiento" %in% names(raw)) {
  stop("Input file lacks the 'area_conocimiento' column: ", DATA_FILE)
}

model_dt <- raw[, .(
  gender,
  nse_model,
  sb11_period,
  math_q,
  science_q,
  language_q,
  STEM_AREA,
  area_conocimiento
)]

model_dt <- model_dt[
  !is.na(gender) & !is.na(math_q) & !is.na(science_q) &
    !is.na(language_q) & !is.na(area_conocimiento)
]
model_dt[, area_key := normalize_label(area_conocimiento)]
model_dt <- model_dt[area_key != "SIN INFORMACION" & area_key != ""]

model_dt[, gender := factor(gender, levels = c("Men", "Women"))]
model_dt[, nse_model := factor(nse_model)]
model_dt[, sb11_period := factor(sb11_period)]
for (col in c("math_q", "science_q", "language_q")) {
  set(model_dt, j = col, value = factor(model_dt[[col]], levels = quintile_levels))
}


# ---------------------------------------------------------------------------
# Field taxonomy
# ---------------------------------------------------------------------------
# Each SNIES knowledge area is treated as a separate binary outcome
# (this area vs. all other areas). Reporting non-STEM areas alongside the
# STEM areas shows where students who do not enter STEM actually go, which is
# the horizontal stratification question.

field_specs <- data.table(
  area_key = normalize_label(c(
    "Ingenieria, arquitectura, urbanismo y afines",
    "Ciencias de la salud",
    "Matematicas y ciencias naturales",
    "Agronomia, veterinaria y afines",
    "Economia, administracion, contaduria y afines",
    "Ciencias sociales y humanas",
    "Ciencias de la educacion",
    "Bellas artes"
  )),
  field_id = c(
    "engineering", "health", "math_natsci", "agronomy",
    "economics_business", "social_sciences", "education", "fine_arts"
  ),
  field_label = c(
    "Engineering, architecture and urbanism",
    "Health sciences",
    "Mathematics and natural sciences",
    "Agronomy and veterinary sciences",
    "Economics, business and accounting",
    "Social sciences and humanities",
    "Education",
    "Fine arts"
  ),
  is_stem = c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE, FALSE, FALSE)
)

observed_areas <- model_dt[, .N, by = area_key]
field_specs <- merge(field_specs, observed_areas, by = "area_key", all.x = TRUE)
field_specs[is.na(N), N := 0L]

unmapped <- observed_areas[!area_key %in% field_specs$area_key]
if (nrow(unmapped) > 0L) {
  message("Note: unmapped knowledge areas present in the data:")
  print(unmapped)
}

fields_to_fit <- field_specs[N >= MIN_CELL_N][order(-N)]
message(
  "Fitting ", nrow(fields_to_fit), " field models ",
  "(minimum n = ", MIN_CELL_N, "):"
)
print(fields_to_fit[, .(field_label, N, is_stem)])


# ---------------------------------------------------------------------------
# Model machinery (identical specification to the binary STEM analysis)
# ---------------------------------------------------------------------------

posterior_interval <- function(draws) {
  c(
    median = stats::median(draws),
    lower = stats::quantile(draws, 0.025, names = FALSE),
    upper = stats::quantile(draws, 0.975, names = FALSE)
  )
}

make_positive_definite <- function(vcov_mat) {
  eig <- eigen(vcov_mat, symmetric = TRUE)
  values <- pmax(eig$values, 1e-8)
  eig$vectors %*% diag(values, nrow = length(values)) %*% t(eig$vectors)
}

draw_mvn <- function(mu, vcov_mat, ndraws) {
  vcov_pd <- make_positive_definite(vcov_mat)
  z <- matrix(rnorm(ndraws * length(mu)), nrow = ndraws, ncol = length(mu))
  draws <- sweep(z %*% chol(vcov_pd), 2, mu, "+")
  colnames(draws) <- names(mu)
  draws
}

# Generalised version of the main-analysis fitter: takes an arbitrary binary
# outcome column rather than the hard-coded STEM_AREA.
fit_field_logistic_laplace <- function(dt, outcome_col) {
  cells <- dt[, .(
    hits = sum(get(outcome_col)),
    n = .N
  ), by = .(gender, math_q, science_q, language_q, nse_model, sb11_period)]
  cells[, misses := n - hits]
  cells <- droplevels(cells)

  rhs_formula <- ~ gender * math_q + gender * science_q + gender * language_q +
    nse_model + sb11_period
  X_full <- model.matrix(rhs_formula, data = cells)
  keep_cols <- colSums(abs(X_full)) > 0
  keep_cols["(Intercept)"] <- TRUE
  X <- X_full[, keep_cols, drop = FALSE]
  y <- cells$hits
  n <- cells$n

  prior_sd <- rep(1.5, ncol(X))
  names(prior_sd) <- colnames(X)
  prior_sd["(Intercept)"] <- 2.5
  prior_sd[grepl(":", names(prior_sd), fixed = TRUE)] <- 1.0

  log1pexp <- function(z) ifelse(z > 0, z + log1p(exp(-z)), log1p(exp(z)))

  neg_logpost <- function(beta) {
    eta <- as.vector(X %*% beta)
    if (any(!is.finite(eta))) return(Inf)
    log_lik <- sum(y * eta - n * log1pexp(eta))
    log_prior <- sum(stats::dnorm(beta, mean = 0, sd = prior_sd, log = TRUE))
    -(log_lik + log_prior)
  }

  neg_grad <- function(beta) {
    eta <- as.vector(X %*% beta)
    p <- stats::plogis(eta)
    grad_logpost <- as.vector(crossprod(X, y - n * p)) - beta / (prior_sd^2)
    -grad_logpost
  }

  start <- rep(0, ncol(X))
  names(start) <- colnames(X)
  glm_fit <- try(
    glm(cbind(hits, misses) ~ gender * math_q + gender * science_q +
          gender * language_q + nse_model + sb11_period,
        data = cells, family = binomial()),
    silent = TRUE
  )
  if (!inherits(glm_fit, "try-error")) {
    glm_coef <- coef(glm_fit)
    common <- intersect(names(start), names(glm_coef))
    start[common] <- ifelse(is.finite(glm_coef[common]), glm_coef[common], 0)
  }

  opt <- optim(
    par = start, fn = neg_logpost, gr = neg_grad, method = "BFGS",
    control = list(maxit = 1000, reltol = 1e-9)
  )
  converged <- opt$convergence == 0L
  if (!converged) {
    warning("optim did not fully converge for ", outcome_col,
            ". Code: ", opt$convergence)
  }

  beta_hat <- opt$par
  eta_hat <- as.vector(X %*% beta_hat)
  p_hat <- stats::plogis(eta_hat)
  weights <- n * p_hat * (1 - p_hat)
  hessian <- crossprod(X * weights, X) + diag(1 / (prior_sd^2), nrow = length(prior_sd))
  vcov_mat <- tryCatch(solve(hessian), error = function(e) MASS::ginv(hessian))
  beta_draws <- draw_mvn(beta_hat, vcov_mat, POSTERIOR_DRAWS)

  coef_summary <- data.table(
    term = names(beta_hat),
    estimate = as.numeric(beta_hat),
    sd = sqrt(diag(vcov_mat)),
    lower_95 = beta_hat + stats::qnorm(0.025) * sqrt(diag(vcov_mat)),
    upper_95 = beta_hat + stats::qnorm(0.975) * sqrt(diag(vcov_mat)),
    prior_sd = prior_sd
  )

  list(
    formula = rhs_formula,
    coef_summary = coef_summary,
    beta_mode = beta_hat,
    vcov = vcov_mat,
    beta_draws = beta_draws,
    coef_names = names(beta_hat),
    converged = converged
  )
}

newdata_for_subject <- function(dt, subject_id) {
  row <- subject_specs[subject == subject_id]
  if (nrow(row) != 1L) stop("Unknown subject: ", subject_id)

  out <- CJ(
    gender = factor(c("Men", "Women"), levels = levels(dt$gender)),
    quintile = quintile_levels,
    sorted = FALSE
  )
  out[, math_q := factor("Q3", levels = quintile_levels)]
  out[, science_q := factor("Q3", levels = quintile_levels)]
  out[, language_q := factor("Q3", levels = quintile_levels)]
  out[, (row$model_col) := factor(quintile, levels = quintile_levels)]
  out[, nse_model := factor(names(which.max(table(dt$nse_model))),
                            levels = levels(dt$nse_model))]
  out[, sb11_period := factor(names(which.max(table(dt$sb11_period))),
                              levels = levels(dt$sb11_period))]
  out[, subject := row$subject]
  out[, subject_label := row$label]
  out[]
}

predict_posterior <- function(fit, newdata) {
  X_new_full <- model.matrix(fit$formula, data = newdata)
  missing_cols <- setdiff(fit$coef_names, colnames(X_new_full))
  if (length(missing_cols) > 0L) {
    X_new_full <- cbind(
      X_new_full,
      matrix(0, nrow = nrow(X_new_full), ncol = length(missing_cols),
             dimnames = list(NULL, missing_cols))
    )
  }
  X_new <- X_new_full[, fit$coef_names, drop = FALSE]
  stats::plogis(X_new %*% t(fit$beta_draws))
}

summarise_field <- function(fit, dt, field_id, field_label) {
  pred_rows <- list()
  contrast_rows <- list()
  offset_rows <- list()

  for (s in subject_specs$subject) {
    nd <- newdata_for_subject(dt, s)
    draws <- predict_posterior(fit, nd)

    for (i in seq_len(nrow(nd))) {
      ci <- posterior_interval(draws[i, ])
      pred_rows[[length(pred_rows) + 1L]] <- data.table(
        field_id = field_id, field_label = field_label,
        subject = nd$subject[i], subject_label = nd$subject_label[i],
        gender = as.character(nd$gender[i]), quintile = nd$quintile[i],
        median = ci[["median"]], lower_95 = ci[["lower"]], upper_95 = ci[["upper"]]
      )
    }

    # Same-quintile gender contrast: women minus men at identical quintile
    for (q in quintile_levels) {
      idx_w <- which(nd$gender == "Women" & nd$quintile == q)
      idx_m <- which(nd$gender == "Men" & nd$quintile == q)
      diff <- draws[idx_w, ] - draws[idx_m, ]
      ci <- posterior_interval(diff)
      contrast_rows[[length(contrast_rows) + 1L]] <- data.table(
        field_id = field_id, field_label = field_label,
        subject = s, subject_label = subject_specs[subject == s, label],
        quintile = q,
        diff_pp = 100 * ci[["median"]],
        lower_95_pp = 100 * ci[["lower"]],
        upper_95_pp = 100 * ci[["upper"]],
        pr_women_higher = mean(diff > 0),
        pr_practical_equivalence = mean(abs(diff) < ROPE)
      )
    }

    # One-quintile offset contrast: women at Q(k+1) vs men at Q(k)
    for (k in 1:4) {
      idx_w <- which(nd$gender == "Women" & nd$quintile == quintile_levels[k + 1])
      idx_m <- which(nd$gender == "Men" & nd$quintile == quintile_levels[k])
      diff <- draws[idx_w, ] - draws[idx_m, ]
      ci <- posterior_interval(diff)
      offset_rows[[length(offset_rows) + 1L]] <- data.table(
        field_id = field_id, field_label = field_label,
        subject = s, subject_label = subject_specs[subject == s, label],
        comparison = paste0("Women ", quintile_levels[k + 1],
                            " vs Men ", quintile_levels[k]),
        diff_pp = 100 * ci[["median"]],
        lower_95_pp = 100 * ci[["lower"]],
        upper_95_pp = 100 * ci[["upper"]],
        pr_women_higher = mean(diff > 0)
      )
    }
  }

  list(
    predictions = rbindlist(pred_rows),
    contrasts = rbindlist(contrast_rows),
    offsets = rbindlist(offset_rows)
  )
}


# ---------------------------------------------------------------------------
# Descriptive: enrolment share by gender and field
# ---------------------------------------------------------------------------

descriptives <- model_dt[, .N, by = .(gender, area_key)]
descriptives <- merge(descriptives, field_specs[, .(area_key, field_id, field_label, is_stem)],
                      by = "area_key")
descriptives[, total_gender := sum(N), by = gender]
descriptives[, share := N / total_gender]

desc_wide <- dcast(descriptives, field_label + is_stem ~ gender,
                   value.var = c("N", "share"))
setnames(desc_wide,
         old = c("N_Men", "N_Women", "share_Men", "share_Women"),
         new = c("n_men", "n_women", "share_men", "share_women"),
         skip_absent = TRUE)
desc_wide[, gap_pp := 100 * (share_women - share_men)]
desc_wide <- desc_wide[order(-as.integer(is_stem), -n_men)]
fwrite(desc_wide, file.path(TABLE_DIR, "01_field_shares_by_gender.csv"))

message("\nObserved enrolment share by gender and field:")
print(desc_wide[, .(field_label, is_stem,
                    share_men = round(100 * share_men, 1),
                    share_women = round(100 * share_women, 1),
                    gap_pp = round(gap_pp, 1))])


# ---------------------------------------------------------------------------
# Fit one model per field
# ---------------------------------------------------------------------------

all_coefs <- list()
all_preds <- list()
all_contrasts <- list()
all_offsets <- list()
fit_status <- list()

for (i in seq_len(nrow(fields_to_fit))) {
  fid <- fields_to_fit$field_id[i]
  flab <- fields_to_fit$field_label[i]
  fkey <- fields_to_fit$area_key[i]

  message("\n[", i, "/", nrow(fields_to_fit), "] Fitting: ", flab)

  dt_f <- copy(model_dt)
  dt_f[, outcome := as.integer(area_key == fkey)]

  fit <- fit_field_logistic_laplace(dt_f, "outcome")
  summ <- summarise_field(fit, dt_f, fid, flab)

  coefs <- copy(fit$coef_summary)
  coefs[, `:=`(field_id = fid, field_label = flab)]
  all_coefs[[fid]] <- coefs
  all_preds[[fid]] <- summ$predictions
  all_contrasts[[fid]] <- summ$contrasts
  all_offsets[[fid]] <- summ$offsets

  fit_status[[fid]] <- data.table(
    field_id = fid, field_label = flab,
    n_in_field = sum(dt_f$outcome),
    base_rate = mean(dt_f$outcome),
    converged = fit$converged
  )

  message("  n in field: ", sum(dt_f$outcome),
          " | base rate: ", sprintf("%.1f%%", 100 * mean(dt_f$outcome)),
          " | converged: ", fit$converged)
}

coef_all <- rbindlist(all_coefs)
pred_all <- rbindlist(all_preds)
contrast_all <- rbindlist(all_contrasts)
offset_all <- rbindlist(all_offsets)
status_all <- rbindlist(fit_status)

fwrite(coef_all, file.path(TABLE_DIR, "02_field_coefficients.csv"))
fwrite(pred_all, file.path(TABLE_DIR, "03_field_predicted_probabilities.csv"))
fwrite(contrast_all, file.path(TABLE_DIR, "04_field_gender_contrasts_same_quintile.csv"))
fwrite(offset_all, file.path(TABLE_DIR, "05_field_one_quintile_offset_contrasts.csv"))
fwrite(status_all, file.path(TABLE_DIR, "06_field_fit_status.csv"))


# ---------------------------------------------------------------------------
# Headline comparison table: aggregate STEM gap vs field-specific gaps
# ---------------------------------------------------------------------------

headline <- contrast_all[
  , .(
    mean_gap_pp = mean(diff_pp),
    min_gap_pp = min(diff_pp),
    max_gap_pp = max(diff_pp),
    pr_women_higher_min = min(pr_women_higher),
    pr_women_higher_max = max(pr_women_higher)
  ),
  by = .(field_id, field_label, subject_label)
]
setorder(headline, subject_label, mean_gap_pp)
fwrite(headline, file.path(TABLE_DIR, "07_headline_gap_by_field.csv"))

message("\nMean same-quintile gender gap (pp, women minus men) by field:")
print(headline[subject_label == "Mathematics",
               .(field_label, mean_gap_pp = round(mean_gap_pp, 1))])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

theme_publication <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold"),
      strip.text = element_text(face = "bold"),
      axis.title = element_text(face = "bold")
    )
}

save_plot <- function(plot, filename, width = 10, height = 6.5) {
  ggsave(file.path(FIG_DIR, paste0(filename, ".png")), plot,
         width = width, height = height, dpi = 320)
  ggsave(file.path(FIG_DIR, paste0(filename, ".pdf")), plot,
         width = width, height = height)
}

field_order <- status_all[order(-base_rate), field_label]
contrast_plot_dt <- copy(contrast_all)
contrast_plot_dt[, field_label := factor(field_label, levels = field_order)]
contrast_plot_dt[, subject_label := factor(subject_label, levels = subject_specs$label)]

p_contrast <- ggplot(
  contrast_plot_dt,
  aes(x = quintile, y = diff_pp, group = field_label)
) +
  geom_hline(yintercept = 0, linewidth = 0.4, colour = "grey40") +
  geom_errorbar(aes(ymin = lower_95_pp, ymax = upper_95_pp),
                width = 0.12, linewidth = 0.4) +
  geom_point(size = 1.9) +
  facet_grid(field_label ~ subject_label, scales = "free_y",
             labeller = label_wrap_gen(width = 22)) +
  labs(
    x = "High school performance quintile",
    y = "Difference in predicted enrolment probability\n(women minus men, percentage points)"
  ) +
  theme_publication() +
  theme(strip.text.y = element_text(angle = 0, size = 8))

save_plot(p_contrast, "05_gender_contrast_by_field", width = 10, height = 12)

pred_plot_dt <- copy(pred_all)
pred_plot_dt[, field_label := factor(field_label, levels = field_order)]
pred_plot_dt[, subject_label := factor(subject_label, levels = subject_specs$label)]

p_pred <- ggplot(
  pred_plot_dt,
  aes(x = quintile, y = 100 * median, colour = gender, group = gender)
) +
  geom_line(linewidth = 0.6) +
  geom_point(size = 1.7) +
  geom_errorbar(aes(ymin = 100 * lower_95, ymax = 100 * upper_95),
                width = 0.12, linewidth = 0.35) +
  facet_grid(field_label ~ subject_label, scales = "free_y",
             labeller = label_wrap_gen(width = 22)) +
  scale_colour_grey(start = 0.1, end = 0.55) +
  labs(
    x = "High school performance quintile",
    y = "Predicted enrolment probability (%)"
  ) +
  theme_publication() +
  theme(strip.text.y = element_text(angle = 0, size = 8))

save_plot(p_pred, "06_predicted_probability_by_field", width = 10, height = 12)


# ---------------------------------------------------------------------------
# De-identified export for supplementary materials
# ---------------------------------------------------------------------------

export_dt <- model_dt[, .(
  gender, nse_model, sb11_period, math_q, science_q, language_q,
  STEM_AREA, area_conocimiento
)]
fwrite(export_dt, file.path(PROCESSED_DIR, "analytic_model_field_data.csv"))

run_info <- data.table(
  item = c("posterior_draws", "rope_probability_points", "random_seed",
           "min_field_n", "analytic_n", "n_fields_fitted"),
  value = c(
    as.character(POSTERIOR_DRAWS),
    as.character(ROPE),
    Sys.getenv("BAYES_STEM_SEED", "20260616"),
    as.character(MIN_CELL_N),
    as.character(nrow(model_dt)),
    as.character(nrow(fields_to_fit))
  )
)
fwrite(run_info, file.path(TABLE_DIR, "08_run_info.csv"))

message("\nDone.")
message("Tables:  ", TABLE_DIR)
message("Figures: ", FIG_DIR)
message("De-identified field-level data: ",
        file.path(PROCESSED_DIR, "analytic_model_field_data.csv"))
