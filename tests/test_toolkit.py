"""Unit tests cross-validating Python 2x2 RM-ANOVA directly against base R aov()."""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bias_toolkit.anova import analyze_long_trials
from bias_toolkit.power import monte_carlo_power_curve, simulate_2x2_experiment
from bias_toolkit.qualtrics import StimulusMeta, clean_qualtrics_wide_export, write_tidy_csv


class TestBehavioralBiasToolkit(unittest.TestCase):
    def test_accuracy_bias_divergence_and_r_cross_validation(self) -> None:
        rows = simulate_2x2_experiment(n_subjects=24, trials_per_cell=15, seed=42)
        res = analyze_long_trials(rows)
        self.assertEqual(res["n_complete_subjects"], 24)
        self.assertTrue(res["divergence_detected"], "Expected flat MAE with significant directional bias.")

        # Cross-validate exact F, p, and partial eta^2 directly against base R aov()
        rscript = shutil.which("Rscript")
        self.assertIsNotNone(rscript, "Rscript expected for Python/R parity verification.")
        tmp_csv = ROOT / "data" / "synthetic_replication_demo.csv"
        write_tidy_csv(rows, tmp_csv)

        r_out = subprocess.check_output([rscript, str(ROOT / "r/bias_analysis.R"), str(tmp_csv)], text=True)
        # Parse DIRECTIONAL_BIAS block from R output
        bias_section = r_out.split("=== DIRECTIONAL_BIAS ===")[1]
        r_matches = re.findall(r"F=([0-9.]+)\s+p=([0-9.]+)\s+eta2p=([0-9.]+)", bias_section)
        self.assertEqual(len(r_matches), 3)

        for py_eff, (r_f, r_p, r_eta) in zip(res["directional_bias"]["effects"], r_matches):
            self.assertAlmostEqual(py_eff.f_stat, float(r_f), places=3)
            self.assertAlmostEqual(py_eff.p_value, float(r_p), places=4)
            self.assertAlmostEqual(py_eff.eta_sq_partial, float(r_eta), places=3)

    def test_qualtrics_wide_to_long_cleaner(self) -> None:
        key = {
            "Q1": StimulusMeta("Q1", "male", "static", 30.0),
            "Q2": StimulusMeta("Q2", "male", "dynamic", 30.0),
            "Q3": StimulusMeta("Q3", "female", "static", 30.0),
            "Q4": StimulusMeta("Q4", "female", "dynamic", 30.0),
        }
        wide = [
            {"ResponseId": "R_1", "Finished": "1", "Q1": "34", "Q2": "31", "Q3": "30", "Q4": "29"},
            {"ResponseId": "R_2", "Finished": "0", "Q1": "32", "Q2": "", "Q3": "", "Q4": ""},
            {"ResponseId": "R_3", "Finished": "1", "Q1": "999", "Q2": "31", "Q3": "30", "Q4": "29"},
        ]
        tidy, stats = clean_qualtrics_wide_export(wide, key, min_completion_ratio=0.90)
        self.assertEqual(stats["kept_subjects"], 1)
        self.assertEqual(stats["dropped_incomplete"], 2)
        self.assertEqual(len(tidy), 4)
        self.assertEqual(tidy[0]["signed_error"], 4.0)
        self.assertEqual(tidy[0]["abs_error"], 4.0)

    def test_power_increases_with_sample_size(self) -> None:
        curve = monte_carlo_power_curve(sample_sizes=[12, 48], n_sims=120, seed=7)
        self.assertGreater(curve[1]["power_factor_a"], curve[0]["power_factor_a"])
        self.assertGreater(curve[1]["power_factor_b"], curve[0]["power_factor_b"])


if __name__ == "__main__":
    unittest.main()
