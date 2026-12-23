"""Synthetic data generator and Monte Carlo power simulation for 2x2 within-subjects bias designs."""
from __future__ import annotations

import numpy as np

from .anova import rm_anova_2x2


def simulate_2x2_experiment(
    *,
    n_subjects: int = 24,
    trials_per_cell: int = 15,
    cell_bias_means: tuple[tuple[float, float], tuple[float, float]] = ((3.1, 0.75), (0.4, -0.2)),
    subject_bias_sd: float = 3.2,
    trial_noise_sd: float = 8.4,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Generate a clearly synthetic 2x2 within-subjects estimation dataset.

    Demonstrates accuracy-vs-directional-bias divergence: large symmetric trial noise
    keeps MAE (~8.5–9.0 yrs) flat across cells while modest systematic bias shifts
    appear clearly in signed error.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    genders = ("male", "female")
    modes = ("static", "dynamic")

    for s in range(1, n_subjects + 1):
        sid = f"SYN-{s:03d}"
        subj_offset = float(rng.normal(0.0, subject_bias_sd))
        for i, gender in enumerate(genders):
            for j, mode in enumerate(modes):
                bias_mu = cell_bias_means[i][j]
                for t in range(1, trials_per_cell + 1):
                    true_age = float(rng.integers(20, 75))
                    err = subj_offset + bias_mu + float(rng.normal(0.0, trial_noise_sd))
                    est_age = max(12.0, round(true_age + err, 1))
                    rows.append({
                        "subject_id": sid,
                        "trial_id": f"{gender[0].upper()}{mode[0].upper()}-{t:02d}",
                        "face_gender": gender,
                        "mode": mode,
                        "ground_truth": true_age,
                        "estimated_value": est_age,
                    })
    return rows


def monte_carlo_power_curve(
    *,
    sample_sizes: list[int],
    cell_means: tuple[tuple[float, float], tuple[float, float]] = ((3.13, 0.76), (0.39, -0.18)),
    subject_sd: float = 4.2,
    residual_sd: float = 2.6,
    n_sims: int = 300,
    alpha: float = 0.05,
    seed: int = 2026,
) -> list[dict[str, float]]:
    """Estimate statistical power for Factor A, Factor B, and A x B across sample sizes."""
    rng = np.random.default_rng(seed)
    means_arr = np.asarray(cell_means, dtype=float)
    results: list[dict[str, float]] = []

    for n in sample_sizes:
        hits = [0, 0, 0]
        for _ in range(n_sims):
            subj = rng.normal(0.0, subject_sd, size=(n, 1, 1))
            noise = rng.normal(0.0, residual_sd, size=(n, 2, 2))
            sim = means_arr[None, :, :] + subj + noise
            out = rm_anova_2x2(sim, "Gender", "Mode")
            for idx, eff in enumerate(out["effects"]):
                if eff.p_value < alpha:
                    hits[idx] += 1
        results.append({
            "n_subjects": n,
            "power_factor_a": round(hits[0] / n_sims, 3),
            "power_factor_b": round(hits[1] / n_sims, 3),
            "power_interaction": round(hits[2] / n_sims, 3),
        })
    return results
