"""Command-line interface for behavioral-bias-toolkit."""
from __future__ import annotations

import argparse
import json
import pathlib

from .anova import analyze_long_trials, load_trial_csv
from .power import monte_carlo_power_curve, simulate_2x2_experiment
from .qualtrics import write_tidy_csv


def format_markdown_summary(res: dict) -> str:
    lines = [
        f"# 2×2 Within-Subjects Accuracy vs. Directional Bias Report (N = {res['n_complete_subjects']})",
        "",
        f"- **Accuracy vs. Bias Divergence Detected:** `{'YES' if res['divergence_detected'] else 'NO'}`",
        "",
    ]
    for title, key in (
        ("Accuracy — Mean Absolute Error (Lower = Better)", "accuracy_mae"),
        ("Directional Bias — Signed Error (+ Overestimation / − Underestimation)", "directional_bias"),
    ):
        block = res[key]
        lines.extend([
            f"## {title}",
            "",
            "| Cell | Mean | SD | ±95% Within-Subjects CI |",
            "|---|---:|---:|---:|",
        ])
        for cell_name, c in block["cells"].items():
            lines.append(f"| `{cell_name}` | {c['mean']:.2f} | {c['sd']:.2f} | ±{c['ci95_within']:.2f} |")
        lines.extend([
            "",
            "| Factor | F | df | p | η²p | η²G | Cohen's dz |",
            "|---|---:|---|---:|---:|---:|---:|",
        ])
        for eff in block["effects"]:
            sig = " *" if eff.significant else ""
            lines.append(
                f"| {eff.factor} | {eff.f_stat:.3f} | ({eff.df1}, {eff.df2}) | "
                f"{eff.p_value:.4f}{sig} | {eff.eta_sq_partial:.3f} | "
                f"{eff.eta_sq_generalized:.3f} | {eff.cohens_dz:+.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bias-toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sim = sub.add_parser("simulate", help="Generate a synthetic 2x2 replication CSV.")
    p_sim.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/synthetic_replication_demo.csv"))
    p_sim.add_argument("--n-subjects", type=int, default=24)
    p_sim.add_argument("--seed", type=int, default=42)

    p_ana = sub.add_parser("analyze", help="Run 2x2 RM-ANOVA on Accuracy (MAE) & Directional Bias.")
    p_ana.add_argument("--input", type=pathlib.Path, required=True)
    p_ana.add_argument("--json", action="store_true")

    p_pow = sub.add_parser("power", help="Run Monte Carlo power curve across sample sizes.")
    p_pow.add_argument("--ns", type=int, nargs="+", default=[17, 24, 36, 48, 64])
    p_pow.add_argument("--sims", type=int, default=250)

    args = parser.parse_args(argv)

    if args.cmd == "simulate":
        rows = simulate_2x2_experiment(n_subjects=args.n_subjects, seed=args.seed)
        write_tidy_csv(rows, args.out)
        print(f"Wrote {len(rows)} synthetic trials ({args.n_subjects} subjects) to {args.out}")
        return 0

    if args.cmd == "analyze":
        rows = load_trial_csv(args.input)
        res = analyze_long_trials(rows)
        if args.json:
            serializable = {
                **res,
                "accuracy_mae": {
                    **res["accuracy_mae"],
                    "effects": [e.__dict__ for e in res["accuracy_mae"]["effects"]],
                },
                "directional_bias": {
                    **res["directional_bias"],
                    "effects": [e.__dict__ for e in res["directional_bias"]["effects"]],
                },
            }
            print(json.dumps(serializable, indent=2))
        else:
            print(format_markdown_summary(res))
        return 0

    if args.cmd == "power":
        curve = monte_carlo_power_curve(sample_sizes=args.ns, n_sims=args.sims)
        print(json.dumps(curve, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
