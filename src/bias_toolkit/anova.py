"""Exact 2x2 Repeated-Measures ANOVA and Accuracy vs. Directional Bias decomposition.

Implements exact F-distribution p-values via regularized incomplete beta (Lentz continued
fraction), Type-III within-subjects ANOVA (A, B, A x B), partial & generalized eta-squared,
Cousineau–Morey within-subjects 95% confidence intervals, and paired Cohen's d_z —
using only Python's standard library + NumPy, cross-checked against base R's aov().
"""
from __future__ import annotations

import csv
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function I_x(a, b) via modified Lentz."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def f_sf(f_stat: float, df1: int, df2: int) -> float:
    """Upper-tail survival function (p-value) for the F(df1, df2) distribution."""
    if f_stat <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    return max(0.0, min(1.0, betainc(df2 / 2.0, df1 / 2.0, x)))


def t_crit_95(df: int) -> float:
    """Two-tailed 95% Student-t critical value via bisection on exact F(1, df) p-value."""
    lo, hi = 1.9, 15.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f_sf(mid * mid, 1, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class AnovaEffect:
    factor: str
    f_stat: float
    df1: int
    df2: int
    p_value: float
    eta_sq_partial: float
    eta_sq_generalized: float
    cohens_dz: float

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def rm_anova_2x2(
    data: np.ndarray,
    factor_a_name: str = "FactorA",
    factor_b_name: str = "FactorB",
    a_levels: tuple[str, str] = ("A0", "A1"),
    b_levels: tuple[str, str] = ("B0", "B1"),
) -> dict[str, Any]:
    """Run exact 2x2 within-subjects ANOVA on array of shape (N, 2, 2).

    Axis 0: subjects (N >= 3)
    Axis 1: Factor A (2 levels)
    Axis 2: Factor B (2 levels)
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 3 or arr.shape[1:] != (2, 2):
        raise ValueError("Input array must have shape (N_subjects, 2, 2).")
    n = arr.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 subjects for 2x2 repeated-measures ANOVA.")

    df1 = 1
    df2 = n - 1
    grand_mean = float(arr.mean())
    subj_means = arr.mean(axis=(1, 2), keepdims=True)
    a_means = arr.mean(axis=(0, 2), keepdims=True)
    b_means = arr.mean(axis=(0, 1), keepdims=True)
    ab_means = arr.mean(axis=0, keepdims=True)
    sa_means = arr.mean(axis=2, keepdims=True)
    sb_means = arr.mean(axis=1, keepdims=True)

    ss_s = float(np.sum((subj_means - grand_mean) ** 2) * 4)
    ss_a = float(np.sum((a_means - grand_mean) ** 2) * 2 * n)
    ss_b = float(np.sum((b_means - grand_mean) ** 2) * 2 * n)
    ss_ab = float(np.sum((ab_means - a_means - b_means + grand_mean) ** 2) * n)

    ss_sa = float(np.sum((sa_means - subj_means - a_means + grand_mean) ** 2) * 2)
    ss_sb = float(np.sum((sb_means - subj_means - b_means + grand_mean) ** 2) * 2)
    ss_sab = float(
        np.sum((arr - sa_means - sb_means - ab_means + subj_means + a_means + b_means - grand_mean) ** 2)
    )

    ss_err_total = ss_s + ss_sa + ss_sb + ss_sab

    def _build_effect(name: str, ss_eff: float, ss_err: float, contrast: np.ndarray) -> AnovaEffect:
        f_val = (ss_eff / df1) / (ss_err / df2) if ss_err > 0.0 else 0.0
        p_val = f_sf(f_val, df1, df2)
        eta_p = ss_eff / (ss_eff + ss_err) if (ss_eff + ss_err) > 0.0 else 0.0
        eta_g = ss_eff / (ss_eff + ss_err_total) if (ss_eff + ss_err_total) > 0.0 else 0.0
        sd_diff = float(np.std(contrast, ddof=1))
        dz = float(np.mean(contrast)) / sd_diff if sd_diff > 0.0 else 0.0
        return AnovaEffect(
            factor=name,
            f_stat=round(f_val, 4),
            df1=df1,
            df2=df2,
            p_value=round(p_val, 6),
            eta_sq_partial=round(eta_p, 4),
            eta_sq_generalized=round(eta_g, 4),
            cohens_dz=round(dz, 4),
        )

    contrast_a = arr[:, 0, :].mean(axis=1) - arr[:, 1, :].mean(axis=1)
    contrast_b = arr[:, :, 0].mean(axis=1) - arr[:, :, 1].mean(axis=1)
    contrast_ab = (arr[:, 0, 0] - arr[:, 0, 1]) - (arr[:, 1, 0] - arr[:, 1, 1])

    effects = [
        _build_effect(factor_a_name, ss_a, ss_sa, contrast_a),
        _build_effect(factor_b_name, ss_b, ss_sb, contrast_b),
        _build_effect(f"{factor_a_name} × {factor_b_name}", ss_ab, ss_sab, contrast_ab),
    ]

    # Cousineau–Morey within-subjects 95% CIs (k = 4 cells, Morey factor sqrt(k / (k - 1)))
    flat = arr.reshape(n, 4)
    normed = flat - flat.mean(axis=1, keepdims=True) + grand_mean
    morey = math.sqrt(4.0 / 3.0)
    t_val = t_crit_95(df2)

    cells: dict[str, dict[str, float]] = {}
    idx = 0
    for i, a_lbl in enumerate(a_levels):
        for j, b_lbl in enumerate(b_levels):
            col = arr[:, i, j]
            se_ws = float(np.std(normed[:, idx], ddof=1)) * morey / math.sqrt(n)
            cells[f"{a_lbl}_{b_lbl}"] = {
                "mean": round(float(col.mean()), 4),
                "sd": round(float(col.std(ddof=1)), 4),
                "ci95_within": round(t_val * se_ws, 4),
            }
            idx += 1

    return {
        "n_subjects": n,
        "grand_mean": round(grand_mean, 4),
        "cells": cells,
        "effects": effects,
    }


def analyze_long_trials(
    rows: list[dict[str, Any]],
    *,
    subject_col: str = "subject_id",
    factor_a_col: str = "face_gender",
    factor_b_col: str = "mode",
    estimated_col: str = "estimated_value",
    truth_col: str = "ground_truth",
    a_levels: tuple[str, str] = ("male", "female"),
    b_levels: tuple[str, str] = ("static", "dynamic"),
) -> dict[str, Any]:
    """Aggregate trial-level rows into subject-level MAE (Accuracy) & Signed Bias 2x2 ANOVAs."""
    grouped: dict[str, dict[tuple[str, str], list[float]]] = {}
    for row in rows:
        sid = str(row[subject_col])
        fa = str(row[factor_a_col])
        fb = str(row[factor_b_col])
        if fa not in a_levels or fb not in b_levels:
            continue
        signed_err = float(row[estimated_col]) - float(row[truth_col])
        grouped.setdefault(sid, {}).setdefault((fa, fb), []).append(signed_err)

    complete_subjects = sorted(
        sid
        for sid, cell_map in grouped.items()
        if all((a, b) in cell_map and len(cell_map[(a, b)]) > 0 for a in a_levels for b in b_levels)
    )
    if len(complete_subjects) < 3:
        raise ValueError(f"Found only {len(complete_subjects)} complete subjects; need >= 3.")

    n = len(complete_subjects)
    mae_arr = np.zeros((n, 2, 2), dtype=float)
    bias_arr = np.zeros((n, 2, 2), dtype=float)

    for s_idx, sid in enumerate(complete_subjects):
        for i, a in enumerate(a_levels):
            for j, b in enumerate(b_levels):
                errs = np.asarray(grouped[sid][(a, b)], dtype=float)
                mae_arr[s_idx, i, j] = float(np.mean(np.abs(errs)))
                bias_arr[s_idx, i, j] = float(np.mean(errs))

    acc_res = rm_anova_2x2(mae_arr, factor_a_col, factor_b_col, a_levels, b_levels)
    bias_res = rm_anova_2x2(bias_arr, factor_a_col, factor_b_col, a_levels, b_levels)

    acc_any_sig = any(e.significant for e in acc_res["effects"])
    bias_any_sig = any(e.significant for e in bias_res["effects"])

    return {
        "n_complete_subjects": n,
        "n_total_subjects_seen": len(grouped),
        "accuracy_mae": acc_res,
        "directional_bias": bias_res,
        "divergence_detected": (not acc_any_sig) and bias_any_sig,
    }


def load_trial_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
