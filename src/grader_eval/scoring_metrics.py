"""Track 4 scoring accuracy and rubric-concept detection metrics.

Everything is computed per ``(scorer, norm_mode, text_source)`` group so that
the clean-text result (``gt_text``) and the OCR conditions are directly
comparable on **identical** held-out samples, which is what the error-propagation
analysis in ``error_propagation.py`` depends on.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

MIN_SAMPLES_FOR_CORRELATION = 3


def fmt_metric(value: float | int | None) -> float | str:
    """Format a metric for CSV: finite floats only, otherwise an empty cell."""
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    return float(value)


def score_metrics(predictions: Sequence[float], targets: Sequence[float]) -> dict[str, Any]:
    """MAE / RMSE / correlations / bias / tolerance hit-rate for one group."""
    from scipy import stats

    pred = np.asarray(predictions, dtype=float)
    gold = np.asarray(targets, dtype=float)
    if pred.size != gold.size:
        raise ValueError("score_metrics requires aligned predictions and targets")
    if pred.size == 0:
        return {
            "n": 0,
            "mae": math.nan,
            "rmse": math.nan,
            "spearman_rho": math.nan,
            "pearson_r": math.nan,
            "bias": math.nan,
            "within_0_10": math.nan,
            "within_0_20": math.nan,
            "max_abs_error": math.nan,
        }

    errors = pred - gold
    absolute = np.abs(errors)
    spearman = math.nan
    pearson = math.nan
    if pred.size >= MIN_SAMPLES_FOR_CORRELATION and not np.allclose(pred, pred[0]) and not np.allclose(gold, gold[0]):
        spearman = float(stats.spearmanr(pred, gold).statistic)
        pearson = float(stats.pearsonr(pred, gold).statistic)

    return {
        "n": int(pred.size),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "spearman_rho": spearman,
        "pearson_r": pearson,
        "bias": float(errors.mean()),
        "within_0_10": float(np.mean(absolute <= 0.10)),
        "within_0_20": float(np.mean(absolute <= 0.20)),
        "max_abs_error": float(absolute.max()),
    }


def concept_metrics(
    predicted_maps: Sequence[dict[str, int]],
    gold_maps: Sequence[dict[str, int]],
) -> dict[str, Any]:
    """Micro and macro precision/recall/F1 over all (sample, concept) pairs."""
    if len(predicted_maps) != len(gold_maps):
        raise ValueError("concept_metrics requires aligned predictions and labels")

    tp = fp = fn = tn = 0
    per_concept: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})

    for predicted, gold in zip(predicted_maps, gold_maps):
        for concept_id, gold_label in gold.items():
            predicted_label = int(predicted.get(concept_id, 0))
            gold_label = int(gold_label)
            bucket = per_concept[concept_id]
            if predicted_label and gold_label:
                tp += 1
                bucket["tp"] += 1
            elif predicted_label and not gold_label:
                fp += 1
                bucket["fp"] += 1
            elif not predicted_label and gold_label:
                fn += 1
                bucket["fn"] += 1
            else:
                tn += 1
                bucket["tn"] += 1

    def prf(tp_v: int, fp_v: int, fn_v: int) -> tuple[float, float, float]:
        precision = tp_v / (tp_v + fp_v) if (tp_v + fp_v) else 0.0
        recall = tp_v / (tp_v + fn_v) if (tp_v + fn_v) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    micro_precision, micro_recall, micro_f1 = prf(tp, fp, fn)
    macro_values = [
        prf(bucket["tp"], bucket["fp"], bucket["fn"])
        for bucket in per_concept.values()
        if (bucket["tp"] + bucket["fp"] + bucket["fn"]) > 0
    ]
    macro_precision = float(np.mean([value[0] for value in macro_values])) if macro_values else math.nan
    macro_recall = float(np.mean([value[1] for value in macro_values])) if macro_values else math.nan
    macro_f1 = float(np.mean([value[2] for value in macro_values])) if macro_values else math.nan

    return {
        "n_pairs": tp + fp + fn + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": micro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_concept": {concept_id: dict(bucket) for concept_id, bucket in sorted(per_concept.items())},
    }


def group_by(
    rows: Iterable[dict[str, Any]], keys: Sequence[str]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """Group rows by a tuple of column names, preserving sorted key order."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return dict(sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0])))


def summarise_groups(
    rows: Sequence[dict[str, Any]],
    human_by_sample: dict[str, float],
    keys: Sequence[str] = ("scorer", "norm_mode", "text_source"),
) -> list[dict[str, Any]]:
    """One metric row per group, including concept metrics for rubric scorers."""
    summary: list[dict[str, Any]] = []
    for group_key, group_rows in group_by(rows, keys).items():
        targets = [human_by_sample[row["sample_id"]] for row in group_rows]
        predictions = [float(row["pred_score_norm"]) for row in group_rows]
        metrics = score_metrics(predictions, targets)

        concept_payload: dict[str, Any] = {}
        has_concepts = any(row.get("pred_concepts") for row in group_rows)
        if has_concepts:
            concept_payload = concept_metrics(
                [row.get("pred_concepts", {}) for row in group_rows],
                [row.get("gold_concepts", {}) for row in group_rows],
            )

        record: dict[str, Any] = {key: value for key, value in zip(keys, group_key)}
        record.update(
            {
                "n": metrics["n"],
                "mae": fmt_metric(metrics["mae"]),
                "rmse": fmt_metric(metrics["rmse"]),
                "spearman_rho": fmt_metric(metrics["spearman_rho"]),
                "pearson_r": fmt_metric(metrics["pearson_r"]),
                "bias": fmt_metric(metrics["bias"]),
                "within_0_10": fmt_metric(metrics["within_0_10"]),
                "within_0_20": fmt_metric(metrics["within_0_20"]),
                "max_abs_error": fmt_metric(metrics["max_abs_error"]),
                "concept_precision": fmt_metric(concept_payload.get("precision")),
                "concept_recall": fmt_metric(concept_payload.get("recall")),
                "concept_f1": fmt_metric(concept_payload.get("f1")),
                "concept_macro_f1": fmt_metric(concept_payload.get("macro_f1")),
                "concept_pairs": concept_payload.get("n_pairs", ""),
            }
        )
        summary.append(record)
    return summary


def stratified_summary(
    rows: Sequence[dict[str, Any]],
    human_by_sample: dict[str, float],
    category_by_sample: dict[str, str],
    keys: Sequence[str] = ("scorer", "norm_mode", "text_source"),
) -> list[dict[str, Any]]:
    """MAE/RMSE/correlation per answer category (the taxonomy-sensitive view)."""
    output: list[dict[str, Any]] = []
    for group_key, group_rows in group_by(rows, keys).items():
        per_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in group_rows:
            per_category[category_by_sample[row["sample_id"]]].append(row)
        for category, cat_rows in sorted(per_category.items()):
            metrics = score_metrics(
                [float(row["pred_score_norm"]) for row in cat_rows],
                [human_by_sample[row["sample_id"]] for row in cat_rows],
            )
            record: dict[str, Any] = {key: value for key, value in zip(keys, group_key)}
            record.update(
                {
                    "answer_category": category,
                    "n": metrics["n"],
                    "mae": fmt_metric(metrics["mae"]),
                    "rmse": fmt_metric(metrics["rmse"]),
                    "bias": fmt_metric(metrics["bias"]),
                    "spearman_rho": fmt_metric(metrics["spearman_rho"]),
                }
            )
            output.append(record)
    return output


def concept_table(summary_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten concept metrics into a table (one row per group with concepts)."""
    rows: list[dict[str, Any]] = []
    for row in summary_rows:
        if row.get("concept_pairs", "") == "":
            continue
        rows.append(
            {
                "scorer": row["scorer"],
                "norm_mode": row["norm_mode"],
                "text_source": row["text_source"],
                "concept_pairs": row["concept_pairs"],
                "precision": row["concept_precision"],
                "recall": row["concept_recall"],
                "f1": row["concept_f1"],
                "macro_f1": row["concept_macro_f1"],
            }
        )
    return rows


def decile_reliability(
    predictions: Sequence[float], targets: Sequence[float], bins: int = 5
) -> list[dict[str, float]]:
    """Mean prediction vs mean human score per score bin (calibration diagnosis)."""
    if not predictions:
        return []
    order = np.argsort(np.asarray(predictions))
    chunks = np.array_split(order, bins)
    rows: list[dict[str, float]] = []
    for chunk in chunks:
        if chunk.size == 0:
            continue
        preds = np.asarray(predictions)[chunk]
        golds = np.asarray(targets)[chunk]
        rows.append(
            {
                "bin_n": float(chunk.size),
                "mean_prediction": float(preds.mean()),
                "mean_human": float(golds.mean()),
                "bias": float(preds.mean() - golds.mean()),
            }
        )
    return rows
