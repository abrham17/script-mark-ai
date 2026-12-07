"""Track 4: OCR error propagation into grading accuracy (SO6 / H5).

For a fixed scorer, a fixed normalisation mode and a fixed engine, the same
held-out samples are scored three ways:

    gt_text          -> upper bound (perfect transcription)
    ocr_prep_<e>     -> preprocessed-image OCR
    ocr_raw_<e>      -> raw-image OCR

and the analysis reports

    dMAE_prep = MAE(ocr_prep) - MAE(gt_text)
    dMAE_raw  = MAE(ocr_raw)  - MAE(gt_text)

with a two-sided paired Wilcoxon signed-rank test on **per-sample absolute
errors** (the plan's test), Holm adjustment over the family of tests, and the
same delta stratified by answer category so negation-damaged answers can be
separated from merely noisy ones.

Only samples present in *all* compared conditions enter a comparison, which is
why this is computed here rather than by subtracting two independent summary
rows.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from src.common.stats import cohens_d_paired, holm_adjust, paired_wilcoxon

from .scoring_metrics import fmt_metric

_OCR_CONDITION_PREFIXES: tuple[tuple[str, str], ...] = (
    ("ocr_prep_gray_", "prep_gray"),
    ("ocr_prep_binary_", "prep_binary"),
    ("ocr_preprocessed_", "preprocessed"),
    ("ocr_prep_", "prep"),
    ("ocr_raw_", "raw"),
)


def _split_ocr_source(source: str) -> tuple[str, str]:
    """Parse ``ocr_<condition>_<engine>`` cleanly even when condition contains ``_``."""
    for prefix, condition in _OCR_CONDITION_PREFIXES:
        if source.startswith(prefix):
            return condition, source[len(prefix) :]
    remainder = source[len("ocr_") :] if source.startswith("ocr_") else source
    condition, _, engine = remainder.partition("_")
    return condition, engine


def absolute_errors(
    rows: Sequence[dict[str, Any]], human_by_sample: dict[str, float]
) -> dict[str, float]:
    """Per-sample absolute error for one homogeneous prediction group."""
    return {
        str(row["sample_id"]): abs(float(row["pred_score_norm"]) - human_by_sample[str(row["sample_id"])])
        for row in rows
    }


def propagate(
    rows: Sequence[dict[str, Any]],
    human_by_sample: dict[str, float],
    category_by_sample: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute the propagation table and the significance table.

    ``rows`` must contain the prediction contract rows annotated with
    ``gold_concepts`` (used only for the concept-recall delta) and restricted to
    the held-out test split.
    """
    category_by_sample = category_by_sample or {}
    # Index: (scorer, norm_mode, condition, engine) -> sample -> row
    index: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        source = str(row["text_source"])
        if not source.startswith("ocr_"):
            continue
        condition, engine = _split_ocr_source(source)
        index[(str(row["scorer"]), str(row["norm_mode"]), condition, engine)][str(row["sample_id"])] = row

    gt_index: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if str(row["text_source"]) == "gt_text":
            gt_index[(str(row["scorer"]), str(row["norm_mode"]))][str(row["sample_id"])] = row

    table: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []

    for (scorer, norm_mode, condition, engine), condition_rows in sorted(index.items()):
        gt_rows = gt_index.get((scorer, norm_mode), {})
        shared = sorted(set(condition_rows) & set(gt_rows))
        if not shared:
            continue

        gt_errors = np.array(
            [abs(float(gt_rows[sid]["pred_score_norm"]) - human_by_sample[sid]) for sid in shared]
        )
        cond_errors = np.array(
            [abs(float(condition_rows[sid]["pred_score_norm"]) - human_by_sample[sid]) for sid in shared]
        )

        mae_gt = float(gt_errors.mean())
        mae_cond = float(cond_errors.mean())
        delta = mae_cond - mae_gt
        test = paired_wilcoxon(cond_errors, gt_errors)

        concept_recall_gt = math.nan
        concept_recall_cond = math.nan
        if all(gt_rows[sid].get("gold_concepts") for sid in shared):
            def recall(rows_map: dict[str, dict[str, Any]]) -> float:
                tp = fn = 0
                for sid in shared:
                    predicted = rows_map[sid].get("pred_concepts") or {}
                    for concept_id, gold in rows_map[sid]["gold_concepts"].items():
                        if int(gold) == 1:
                            if int(predicted.get(concept_id, 0)) == 1:
                                tp += 1
                            else:
                                fn += 1
                return tp / (tp + fn) if (tp + fn) else math.nan

            concept_recall_gt = recall(gt_rows)
            concept_recall_cond = recall(condition_rows)

        table.append(
            {
                "scorer": scorer,
                "norm_mode": norm_mode,
                "condition": condition,
                "engine": engine,
                "n": len(shared),
                "mae_gt_text": mae_gt,
                "mae_condition": mae_cond,
                "delta_mae": delta,
                "relative_delta_pct": (delta / mae_gt * 100.0) if mae_gt > 0 else math.nan,
                "concept_recall_gt": concept_recall_gt,
                "concept_recall_condition": concept_recall_cond,
                "concept_recall_delta": concept_recall_cond - concept_recall_gt,
            }
        )

        family = "primary" if norm_mode == "meaning_preserving" else "exploratory"
        tests.append(
            {
                "scorer": scorer,
                "norm_mode": norm_mode,
                "family": family,
                "condition": condition,
                "engine": engine,
                "comparison": f"{condition}_{engine} vs gt_text (absolute error)",
                "n_pairs": test["n_pairs"],
                "n_nonzero": test["n_nonzero"],
                "mean_error_gt": float(gt_errors.mean()),
                "mean_error_condition": float(cond_errors.mean()),
                "difference_mean": float(cond_errors.mean() - gt_errors.mean()),
                "cohens_d": cohens_d_paired(cond_errors, gt_errors),
                "statistic": test["statistic"],
                "p_value": test["p_value"],
                "method": test["method"],
                "note": test["note"],
            }
        )

    # Holm-correct independently within primary (meaning_preserving) vs exploratory (naive) families.
    for family_name in ("primary", "exploratory"):
        indices = [idx for idx, row in enumerate(tests) if row["family"] == family_name]
        if not indices:
            continue
        adjusted = holm_adjust([float(tests[idx]["p_value"]) for idx in indices])
        for idx, adjusted_p in zip(indices, adjusted):
            tests[idx]["p_value_holm"] = adjusted_p
            tests[idx]["significant_0_05_holm"] = int(adjusted_p < 0.05)

    for row in table:
        row["delta_mae"] = fmt_metric(row["delta_mae"])
        row["relative_delta_pct"] = fmt_metric(row["relative_delta_pct"])

    return table, tests


def propagation_by_category(
    rows: Sequence[dict[str, Any]],
    human_by_sample: dict[str, float],
    category_by_sample: dict[str, str],
) -> list[dict[str, Any]]:
    """Stratified delta-MAE so negation-damaged answers are visible separately."""
    gt_index: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    ocr_index: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (str(row["scorer"]), str(row["norm_mode"]))
        if row["text_source"] == "gt_text":
            gt_index[key][str(row["sample_id"])] = row
            continue
        condition, engine = _split_ocr_source(str(row["text_source"]))
        ocr_index[(*key, condition, engine)][str(row["sample_id"])] = row

    output: list[dict[str, Any]] = []
    for (scorer, norm_mode, condition, engine), ocr_rows in sorted(ocr_index.items()):
        gt_rows = gt_index.get((scorer, norm_mode), {})
        shared = sorted(set(ocr_rows) & set(gt_rows))
        if not shared:
            continue
        categories: dict[str, list[str]] = defaultdict(list)
        for sid in shared:
            categories[category_by_sample.get(sid, "unknown")].append(sid)
        for category, sample_ids in sorted(categories.items()):
            errors_gt = np.array(
                [abs(float(gt_rows[sid]["pred_score_norm"]) - human_by_sample[sid]) for sid in sample_ids]
            )
            errors_cond = np.array(
                [abs(float(ocr_rows[sid]["pred_score_norm"]) - human_by_sample[sid]) for sid in sample_ids]
            )
            output.append(
                {
                    "scorer": scorer,
                    "norm_mode": norm_mode,
                    "condition": condition,
                    "engine": engine,
                    "answer_category": category,
                    "n": len(sample_ids),
                    "mae_gt_text": float(errors_gt.mean()),
                    "mae_condition": float(errors_cond.mean()),
                    "delta_mae": float(errors_cond.mean() - errors_gt.mean()),
                }
            )
    return output


def negation_impact(
    rows: Sequence[dict[str, Any]],
    human_by_sample: dict[str, float],
    category_by_sample: dict[str, str],
) -> list[dict[str, Any]]:
    """MAE and signed bias on ``incorrect_negated`` samples per condition.

    This is the H2 payoff: a grader that strips negations should score these
    samples *higher* than the human did, producing a positive bias.
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["norm_mode"]), str(row["scorer"]), str(row["text_source"]))].append(row)

    output: list[dict[str, Any]] = []
    for (norm_mode, scorer, source), group in sorted(grouped.items()):
        negated = [row for row in group if category_by_sample.get(str(row["sample_id"])) == "incorrect_negated"]
        if not negated:
            continue
        errors = [float(row["pred_score_norm"]) - human_by_sample[str(row["sample_id"])] for row in negated]
        output.append(
            {
                "norm_mode": norm_mode,
                "scorer": scorer,
                "text_source": source,
                "n": len(negated),
                "mae": float(np.mean(np.abs(errors))),
                "signed_bias": float(np.mean(errors)),
                "mean_prediction": float(np.mean([float(row["pred_score_norm"]) for row in negated])),
                "mean_human": float(np.mean([human_by_sample[str(row["sample_id"])] for row in negated])),
            }
        )
    return output
