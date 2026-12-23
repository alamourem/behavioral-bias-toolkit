#!/usr/bin/env Rscript
# Base-R companion script for 2x2 Within-Subjects Accuracy (MAE) vs. Directional Bias ANOVA
# Zero external CRAN dependencies — cross-validates the Python bias_toolkit module.

args <- commandArgs(trailingOnly = TRUE)
csv_path <- if (length(args) >= 1) args[1] else "data/synthetic_replication_demo.csv"

df <- read.csv(csv_path, stringsAsFactors = FALSE)
df$signed_err <- df$estimated_value - df$ground_truth
df$abs_err <- abs(df$signed_err)

agg_bias <- aggregate(signed_err ~ subject_id + face_gender + mode, data = df, FUN = mean)
agg_mae  <- aggregate(abs_err ~ subject_id + face_gender + mode, data = df, FUN = mean)

agg_bias$subject_id  <- factor(agg_bias$subject_id)
agg_bias$face_gender <- factor(agg_bias$face_gender, levels = c("male", "female"))
agg_bias$mode        <- factor(agg_bias$mode, levels = c("static", "dynamic"))

agg_mae$subject_id   <- factor(agg_mae$subject_id)
agg_mae$face_gender  <- factor(agg_mae$face_gender, levels = c("male", "female"))
agg_mae$mode         <- factor(agg_mae$mode, levels = c("static", "dynamic"))

extract_rm <- function(fit, label) {
  s <- summary(fit)
  cat(sprintf("=== %s ===\n", label))
  for (nm in names(s)) {
    if (grepl("face_gender|mode", nm)) {
      tab <- s[[nm]][[1]]
      f_val <- tab[["F value"]][1]
      p_val <- tab[["Pr(>F)"]][1]
      ss_eff <- tab[["Sum Sq"]][1]
      ss_err <- tab[["Sum Sq"]][2]
      eta_p <- ss_eff / (ss_eff + ss_err)
      cat(sprintf("%-38s F=%.4f  p=%.6f  eta2p=%.4f\n", nm, f_val, p_val, eta_p))
    }
  }
}

fit_mae  <- aov(abs_err ~ face_gender * mode + Error(subject_id / (face_gender * mode)), data = agg_mae)
fit_bias <- aov(signed_err ~ face_gender * mode + Error(subject_id / (face_gender * mode)), data = agg_bias)

extract_rm(fit_mae, "ACCURACY_MAE")
extract_rm(fit_bias, "DIRECTIONAL_BIAS")
