"""Qualtrics counterbalanced Set A / Set B export cleaner for estimation experiments."""
from __future__ import annotations

import csv
import pathlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StimulusMeta:
    item_id: str
    face_gender: str
    mode: str
    ground_truth: float


def clean_qualtrics_wide_export(
    wide_rows: list[dict[str, str]],
    stimulus_key: dict[str, StimulusMeta],
    *,
    subject_col: str = "ResponseId",
    finished_col: str = "Finished",
    min_completion_ratio: float = 0.90,
    min_valid_value: float = 1.0,
    max_valid_value: float = 120.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Transform wide Qualtrics response rows into tidy long trials with quality screening."""
    tidy: list[dict[str, Any]] = []
    stats = {"total_rows": len(wide_rows), "kept_subjects": 0, "dropped_incomplete": 0, "dropped_trials": 0}
    expected_items = len(stimulus_key)

    for row in wide_rows:
        # Skip standard Qualtrics metadata headers if present
        sid = str(row.get(subject_col, "")).strip()
        if not sid or sid.startswith("{") or sid == "Response ID":
            continue
        finished = str(row.get(finished_col, "1")).strip().lower()
        if finished in ("0", "false"):
            stats["dropped_incomplete"] += 1
            continue

        subj_trials: list[dict[str, Any]] = []
        for item_id, meta in stimulus_key.items():
            raw_val = row.get(item_id, "")
            if raw_val is None or str(raw_val).strip() == "":
                continue
            try:
                val = float(str(raw_val).strip())
            except ValueError:
                stats["dropped_trials"] += 1
                continue
            if not (min_valid_value <= val <= max_valid_value):
                stats["dropped_trials"] += 1
                continue
            subj_trials.append({
                "subject_id": sid,
                "item_id": item_id,
                "face_gender": meta.face_gender,
                "mode": meta.mode,
                "estimated_value": val,
                "ground_truth": meta.ground_truth,
                "signed_error": round(val - meta.ground_truth, 4),
                "abs_error": round(abs(val - meta.ground_truth), 4),
            })

        if expected_items > 0 and (len(subj_trials) / expected_items) < min_completion_ratio:
            stats["dropped_incomplete"] += 1
            continue

        stats["kept_subjects"] += 1
        tidy.extend(subj_trials)

    return tidy, stats


def write_tidy_csv(rows: list[dict[str, Any]], path: pathlib.Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
