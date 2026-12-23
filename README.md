# Behavioral Bias Toolkit (`Python` + `R`)

A lightweight, zero-bloat quantitative toolkit for **2×2 within-subjects perceptual & human-AI estimation experiments**, decomposing participant responses into **Overall Accuracy (Mean Absolute Error)** versus **Directional Bias (Signed Error)**.

**Author:** [Mohammed Alamour](https://alamourem.com) — M.A. Student in Clinical Psychology · Behavioral Researcher

---

## Research Motivation

In my undergraduate face-perception experiment at Ben-Gurion University ([full case study](https://alamourem.com/research/face-perception-age-estimation/)), dynamic facial motion produced **no statistically significant gain in overall age-estimation accuracy** (`F(1,16) = 0.012, p = .914`), yet **both face gender (`p = .007, η² = .126`) and presentation mode (`p = .048, η² = .080`) significantly shifted directional bias**.

Reporting aggregate accuracy alone conceals systematic directional biases—a lesson directly relevant to cognitive psychology, UX research, and computer-vision / AI fairness audits. This toolkit turns that analytic workflow into a reusable, cross-verified **Python + R** pipeline.

---

## What's Included

1. **Exact 2×2 Repeated-Measures ANOVA (`src/bias_toolkit/anova.py`):**
   - Computes subject-level cell means, SDs, and **Cousineau–Morey within-subjects 95% confidence intervals** for both **MAE (Accuracy)** and **Signed Error (Directional Bias)**.
   - Exact Type-III sums of squares, $F$, $p$ (via regularized incomplete beta), partial $\eta^2_p$, generalized $\eta^2_G$, and paired Cohen's $d_z$.
   - Automatic **Accuracy-vs-Bias Divergence Detector**.
2. **Base-R Cross-Validation Companion (`r/bias_analysis.R`):**
   - Runs the identical 2×2 repeated-measures ANOVA in base R (`stats::aov`) with zero external CRAN packages.
   - Automated unit tests verify exact numerical agreement between Python and R (`F`, `p`, and $\eta^2_p$).
3. **Qualtrics Export Cleaner (`src/bias_toolkit/qualtrics.py`):**
   - Converts wide counterbalanced Set A / Set B Qualtrics exports into tidy long trial tables with completion-ratio screening and range checks.
4. **Monte Carlo Power & Sample-Size Simulator (`src/bias_toolkit/power.py`):**
   - Estimates statistical power for main effects and interactions across target sample sizes (`N = 17, 24, 36, 48, 64`), addressing small-sample replication planning.

> **Data Transparency Note:** `data/synthetic_replication_demo.csv` is a **deterministically generated synthetic dataset** (`N = 24`) included for reproducible testing and Python/R parity verification—not raw human participant data.

---

## Quickstart

```bash
# 1. Run unit test suite (including live Python <-> R aov() parity check)
python3 -m unittest discover -s tests -v

# 2. Generate synthetic demo data & run full Accuracy vs. Bias report
PYTHONPATH=src python3 -m bias_toolkit.cli simulate --out data/synthetic_replication_demo.csv
PYTHONPATH=src python3 -m bias_toolkit.cli analyze --input data/synthetic_replication_demo.csv

# 3. Cross-check identical ANOVA results in base R
Rscript r/bias_analysis.R data/synthetic_replication_demo.csv

# 4. Run Monte Carlo power curve across sample sizes
PYTHONPATH=src python3 -m bias_toolkit.cli power --ns 17 24 36 48 64 --sims 300
```
