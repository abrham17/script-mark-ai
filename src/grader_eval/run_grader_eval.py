"""Track 4 CLI: evaluate AI grading against human marks and trace OCR damage.

Usage
-----
    python -m src.grader_eval.run_grader_eval --predictions results/ai_predictions.csv \
        --annotations data/annotations.csv --out-dir results/

    # Independent development before Track 3 exists:
    python -m src.grader_eval.run_grader_eval \
        --predictions tests/fixtures/mock_ai_predictions.csv \
        --annotations data/annotations.csv --out-dir results/fixture_grader_eval/

Artefacts
---------
``ai_eval_summary.csv``          MAE/RMSE/rho/bias/concept P-R-F1 per scorer x norm x source
``ai_eval_by_category.csv``      the same stratified by ``answer_category``
``ai_eval_concepts.csv``         concept detection table
``human_agreement.csv``          annotator-vs-annotator baseline
``human_concept_agreement.csv``  Cohen's kappa (or an explicit 'unavailable' status)
``normalization_ablation.csv``   meaning_preserving vs naive (H2)
``negation_impact.csv``          bias on negated answers only (H2 payoff)
``error_propagation.csv``        delta-MAE vs gt_text per engine/condition (H5)
``error_propagation_by_category.csv``
``significance_tests.csv``       paired Wilcoxon + Holm adjustment
``calibration_bins.csv``         prediction-vs-human reliability bins
``figures/*.png``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.config import (  # noqa: E402
    AI_PREDICTIONS_PATH,
    ANNOTATIONS_PATH,
    QUESTIONS_RUBRICS_PATH,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.common.io_schemas import (  # noqa: E402
    load_and_validate_ai_predictions,
    load_and_validate_annotations,
    load_and_validate_questions_rubrics,
    write_csv_contract,
)
from .agreement import concept_agreement, score_agreement  # noqa: E402
from .error_propagation import negation_impact, propagate, propagation_by_category  # noqa: E402
from .scoring_metrics import (  # noqa: E402
    concept_table,
    decile_reliability,
    fmt_metric,
    score_metrics,
    stratified_summary,
    summarise_groups,
)

SUMMARY_COLUMNS = (
    "scorer",
    "norm_mode",
    "text_source",
    "n",
    "mae",
    "rmse",
    "spearman_rho",
    "pearson_r",
    "bias",
    "within_0_10",
    "within_0_20",
    "max_abs_error",
    "concept_precision",
    "concept_recall",
    "concept_f1",
    "concept_macro_f1",
    "concept_pairs",
)

CATEGORY_COLUMNS = (
    "scorer",
    "norm_mode",
    "text_source",
    "answer_category",
    "n",
    "mae",
    "rmse",
    "bias",
    "spearman_rho",
)

CONCEPT_COLUMNS = (
    "scorer",
    "norm_mode",
    "text_source",
    "concept_pairs",
    "precision",
    "recall",
    "f1",
    "macro_f1",
)

AGREEMENT_COLUMNS = (
    "scope",
    "key",
    "n",
    "mae_norm",
    "mae_marks",
    "exact_agreement_rate",
    "within_0_10_rate",
    "max_disagreement_norm",
    "pearson_r",
    "spearman_rho",
)

CONCEPT_AGREEMENT_COLUMNS = ("concept_id", "n", "positive_rate", "cohens_kappa", "status")

ABLATION_COLUMNS = (
    "scorer",
    "text_source",
    "n",
    "mae_meaning_preserving",
    "mae_naive",
    "delta_mae_naive_minus_meaning",
    "bias_meaning_preserving",
    "bias_naive",
    "mae_meaning_negated",
    "mae_naive_negated",
    "bias_meaning_negated",
    "bias_naive_negated",
    "n_negated",
)

PROPAGATION_COLUMNS = (
    "scorer",
    "norm_mode",
    "condition",
    "engine",
    "n",
    "mae_gt_text",
    "mae_condition",
    "delta_mae",
    "relative_delta_pct",
    "concept_recall_gt",
    "concept_recall_condition",
    "concept_recall_delta",
)

PROPAGATION_CATEGORY_COLUMNS = (
    "scorer",
    "norm_mode",
    "condition",
    "engine",
    "answer_category",
    "n",
    "mae_gt_text",
    "mae_condition",
    "delta_mae",
)

SIGNIFICANCE_COLUMNS = (
    "scorer",
    "norm_mode",
    "family",
    "condition",
    "engine",
    "comparison",
    "n_pairs",
    "n_nonzero",
    "mean_error_gt",
    "mean_error_condition",
    "difference_mean",
    "cohens_d",
    "statistic",
    "p_value",
    "p_value_holm",
    "significant_0_05_holm",
    "method",
    "note",
)

NEGATION_COLUMNS = ("norm_mode", "scorer", "text_source", "n", "mae", "signed_bias", "mean_prediction", "mean_human")

CALIBRATION_COLUMNS = ("scorer", "text_source", "bin_n", "mean_prediction", "mean_human", "bias")


def _setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 120,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _mae_by_group(rows: Sequence[dict[str, Any]], human: dict[str, float]) -> dict[tuple[str, str], float]:
    groups: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        key = (str(row["scorer"]), str(row["text_source"]))
        error = abs(float(row["pred_score_norm"]) - human[str(row["sample_id"])])
        groups.setdefault(key, []).append(error)
    return {key: float(np.mean(values)) for key, values in groups.items()}


def _plot_mae(summary: Sequence[dict[str, Any]], figures_dir: Path) -> None:
    meaning = [row for row in summary if row["norm_mode"] == "meaning_preserving" and row["mae"] != ""]
    if not meaning:
        return
    scorers = sorted({str(row["scorer"]) for row in meaning})
    sources = sorted({str(row["text_source"]) for row in meaning})
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(2, len(sources))))

    figure, axis = plt.subplots(figsize=(max(6.5, 0.85 * len(scorers) + 1.5), 4.2))
    width = 0.8 / max(1, len(sources))
    for index, source in enumerate(sources):
        heights = []
        for scorer in scorers:
            match = next(
                (row for row in meaning if row["scorer"] == scorer and row["text_source"] == source),
                None,
            )
            heights.append(float(match["mae"]) if match and match["mae"] != "" else math.nan)
        positions = np.arange(len(scorers)) + (index - (len(sources) - 1) / 2) * width
        axis.bar(
            positions,
            heights,
            width,
            label=source,
            color=colors[index],
            edgecolor="black",
            linewidth=0.4,
        )
    axis.set_xticks(np.arange(len(scorers)))
    axis.set_xticklabels([scorer.replace("_", "\n", 1) for scorer in scorers], fontsize=7, rotation=25, ha="right")
    axis.set_ylabel("MAE (normalised marks)")
    axis.set_title("Track 4 — grading error by scorer and text source")
    axis.legend(frameon=False, fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(figures_dir / "mae_by_scorer_text_source.png")
    plt.close(figure)


def _plot_propagation(propagation: Sequence[dict[str, Any]], figures_dir: Path) -> None:
    rows = [row for row in propagation if row["norm_mode"] == "meaning_preserving"]
    if not rows:
        return
    labels = [
        f"{row['scorer'].replace('semantic_rubric_', 'rubric_').replace('semantic_', 'sem_')}\n{row['condition']} {row['engine']}"
        for row in rows
    ]
    values = [float(row["delta_mae"]) for row in rows]
    colors = ["#c0504d" if value > 0 else "#4f81bd" for value in values]

    figure, axis = plt.subplots(figsize=(max(6.5, 0.55 * len(rows)), 4.0))
    axis.bar(range(len(values)), values, color=colors, edgecolor="black", linewidth=0.4)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=55, ha="right", fontsize=6)
    axis.set_ylabel("ΔMAE vs verified text (negative = better)")
    axis.set_title("Track 4 — OCR error propagation into grading")
    figure.tight_layout()
    figure.savefig(figures_dir / "delta_mae_propagation.png")
    plt.close(figure)


def _plot_categories(
    category_rows: Sequence[dict[str, Any]], figures_dir: Path
) -> None:
    rows = [
        row
        for row in category_rows
        if row["norm_mode"] == "meaning_preserving" and row["mae"] != ""
    ]
    if not rows:
        return
    sources = sorted({str(row["text_source"]) for row in rows})
    categories = sorted({str(row["answer_category"]) for row in rows})
    # One panel per text source keeps the comparison honest and readable.
    figure, axes = plt.subplots(1, len(sources), figsize=(max(6.2, 4.2 * len(sources)), 4.2), squeeze=False)
    for axis, source in zip(axes[0], sources):
        subset = [row for row in rows if row["text_source"] == source]
        scorers = sorted({str(row["scorer"]) for row in subset})
        width = 0.8 / max(1, len(scorers))
        for index, scorer in enumerate(scorers):
            heights = []
            for category in categories:
                match = next(
                    (
                        row
                        for row in subset
                        if row["scorer"] == scorer and row["answer_category"] == category
                    ),
                    None,
                )
                heights.append(float(match["mae"]) if match and match["mae"] != "" else math.nan)
            axis.bar(np.arange(len(categories)) + (index - (len(scorers) - 1) / 2) * width, heights, width, label=scorer.replace("_", " "))
        axis.set_xticks(np.arange(len(categories)))
        axis.set_xticklabels(categories, rotation=30, ha="right", fontsize=7)
        axis.set_title(source, fontsize=8)
        axis.set_ylabel("MAE")
    axes[0][-1].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    figure.suptitle("Track 4 — MAE by answer category (meaning_preserving)", fontsize=10)
    figure.tight_layout()
    figure.savefig(figures_dir / "mae_by_category.png", bbox_inches="tight")
    plt.close(figure)


def _plot_calibration(bins: Sequence[dict[str, Any]], figures_dir: Path) -> None:
    if not bins:
        return
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in bins:
        grouped.setdefault(str(row.get("text_source", "gt_text")), []).append(row)

    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect calibration")
    palette = plt.cm.tab10(np.linspace(0, 0.9, max(2, len(grouped))))
    for idx, (source, subset) in enumerate(sorted(grouped.items())):
        ordered = sorted(subset, key=lambda item: float(item["mean_prediction"]))
        is_gt = source == "gt_text"
        axis.plot(
            [float(row["mean_prediction"]) for row in ordered],
            [float(row["mean_human"]) for row in ordered],
            marker="o" if is_gt else "s",
            linewidth=2.2 if is_gt else 1.4,
            markersize=5.5 if is_gt else 4.0,
            color="#1f4e79" if is_gt else palette[idx],
            alpha=1.0 if is_gt else 0.8,
            label=source,
        )
    scorer_name = str(bins[0].get("scorer", "primary scorer"))
    axis.set_xlabel("Mean predicted score")
    axis.set_ylabel("Mean human score")
    axis.set_title(f"Reliability bins ({scorer_name})")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.legend(frameon=False, fontsize=7, loc="upper left")
    figure.tight_layout()
    figure.savefig(figures_dir / "calibration_bins.png")
    plt.close(figure)


def evaluate_grader(
    predictions_path: Path = AI_PREDICTIONS_PATH,
    annotations_path: Path = ANNOTATIONS_PATH,
    rubrics_path: Path = QUESTIONS_RUBRICS_PATH,
    out_dir: Path = RESULTS_DIR,
    split: str | None = "test",
    make_figures: bool = True,
    primary_scorer: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run the whole Track 4 suite and write every artefact."""
    rubrics = load_and_validate_questions_rubrics(rubrics_path)
    annotations = load_and_validate_annotations(annotations_path, rubrics_by_id=rubrics)
    predictions = load_and_validate_ai_predictions(
        predictions_path,
        valid_sample_ids={row["sample_id"] for row in annotations},
        rubrics_by_id=rubrics,
    )

    annotation_by_id = {row["sample_id"]: row for row in annotations}
    human = {row["sample_id"]: float(row["human_score_norm"]) for row in annotations}
    category = {row["sample_id"]: str(row["answer_category"]) for row in annotations}

    enriched: list[dict[str, Any]] = []
    for row in predictions:
        annotation = annotation_by_id[row["sample_id"]]
        enriched.append(
            {
                **row,
                "answer_category": annotation["answer_category"],
                "split": annotation["split"],
                "gold_concepts": annotation["concept_labels"],
            }
        )

    if split is not None:
        enriched = [row for row in enriched if row["split"] == split]
    if not enriched:
        raise ValueError(
            f"no prediction rows left after filtering to split={split!r}; "
            "check --split or regenerate ai_predictions.csv"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # -- agreement ------------------------------------------------------
    agreement = score_agreement(annotations, rubrics)
    agreement_rows: list[dict[str, Any]] = [
        {
            "scope": "overall",
            "key": "all",
            **{column: fmt_metric(agreement["overall"][column]) if column in agreement["overall"] else "" for column in AGREEMENT_COLUMNS[2:]},
        }
    ]
    for row in agreement["per_question"]:
        agreement_rows.append(
            {
                "scope": "question",
                "key": row["question_id"],
                "n": row["n"],
                "mae_norm": fmt_metric(row["mae_norm"]),
                "mae_marks": "",
                "exact_agreement_rate": "",
                "within_0_10_rate": "",
                "max_disagreement_norm": "",
                "pearson_r": row["pearson_r"],
                "spearman_rho": row["spearman_rho"],
            }
        )
    write_csv_contract(out_dir / "human_agreement.csv", agreement_rows, AGREEMENT_COLUMNS)

    concept_agreement_payload = concept_agreement(annotations)
    write_csv_contract(
        out_dir / "human_concept_agreement.csv",
        concept_agreement_payload["concepts"],
        CONCEPT_AGREEMENT_COLUMNS,
    )

    # -- headline tables -------------------------------------------------
    summary = summarise_groups(enriched, human, keys=("scorer", "norm_mode", "text_source"))
    write_csv_contract(out_dir / "ai_eval_summary.csv", summary, SUMMARY_COLUMNS)

    category_rows = stratified_summary(
        enriched, human, category, keys=("scorer", "norm_mode", "text_source")
    )
    write_csv_contract(out_dir / "ai_eval_by_category.csv", category_rows, CATEGORY_COLUMNS)

    concept_rows = concept_table(summary)
    write_csv_contract(out_dir / "ai_eval_concepts.csv", concept_rows, CONCEPT_COLUMNS)

    # -- H2: normalisation ablation --------------------------------------
    ablation: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in enriched:
        grouped.setdefault((str(row["scorer"]), str(row["text_source"])), {})[
            str(row["norm_mode"])
        ] = row

    by_mode: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in enriched:
        by_mode.setdefault((str(row["scorer"]), str(row["text_source"]), str(row["norm_mode"])), []).append(row)

    pairs = sorted({(scorer, source) for scorer, source, _ in by_mode})
    for scorer, source in pairs:
        meaning_rows = by_mode.get((scorer, source, "meaning_preserving"), [])
        naive_rows = by_mode.get((scorer, source, "naive"), [])
        if not meaning_rows or not naive_rows:
            continue
        shared = sorted(
            {row["sample_id"] for row in meaning_rows} & {row["sample_id"] for row in naive_rows}
        )
        if not shared:
            continue
        meaning_map = {row["sample_id"]: row for row in meaning_rows}
        naive_map = {row["sample_id"]: row for row in naive_rows}

        def errors(rows_map: dict[str, dict[str, Any]], sample_ids: Sequence[str]) -> np.ndarray:
            return np.array(
                [float(rows_map[sid]["pred_score_norm"]) - human[sid] for sid in sample_ids]
            )

        meaning_errors = errors(meaning_map, shared)
        naive_errors = errors(naive_map, shared)
        negated_ids = [sid for sid in shared if category.get(sid) == "incorrect_negated"]
        meaning_negated = errors(meaning_map, negated_ids)
        naive_negated = errors(naive_map, negated_ids)

        ablation.append(
            {
                "scorer": scorer,
                "text_source": source,
                "n": len(shared),
                "mae_meaning_preserving": float(np.mean(np.abs(meaning_errors))),
                "mae_naive": float(np.mean(np.abs(naive_errors))),
                "delta_mae_naive_minus_meaning": float(
                    np.mean(np.abs(naive_errors)) - np.mean(np.abs(meaning_errors))
                ),
                "bias_meaning_preserving": float(np.mean(meaning_errors)),
                "bias_naive": float(np.mean(naive_errors)),
                "mae_meaning_negated": float(np.mean(np.abs(meaning_negated))) if negated_ids else math.nan,
                "mae_naive_negated": float(np.mean(np.abs(naive_negated))) if negated_ids else math.nan,
                "bias_meaning_negated": float(np.mean(meaning_negated)) if negated_ids else math.nan,
                "bias_naive_negated": float(np.mean(naive_negated)) if negated_ids else math.nan,
                "n_negated": len(negated_ids),
            }
        )
    write_csv_contract(out_dir / "normalization_ablation.csv", ablation, ABLATION_COLUMNS)

    negation_rows = negation_impact(enriched, human, category)
    write_csv_contract(out_dir / "negation_impact.csv", negation_rows, NEGATION_COLUMNS)

    # -- H5: propagation -------------------------------------------------
    propagation, tests = propagate(enriched, human, category)
    write_csv_contract(out_dir / "error_propagation.csv", propagation, PROPAGATION_COLUMNS)
    write_csv_contract(out_dir / "significance_tests.csv", tests, SIGNIFICANCE_COLUMNS)
    propagation_categories = propagation_by_category(enriched, human, category)
    write_csv_contract(
        out_dir / "error_propagation_by_category.csv",
        propagation_categories,
        PROPAGATION_CATEGORY_COLUMNS,
    )

    # -- reliability bins ------------------------------------------------
    chosen_scorer = primary_scorer or next(
        (str(row["scorer"]) for row in summary if str(row["scorer"]).startswith("semantic_rubric")),
        str(summary[0]["scorer"]),
    )
    calibration_rows: list[dict[str, Any]] = []
    for source in sorted({str(row["text_source"]) for row in summary}):
        subset = [
            row
            for row in enriched
            if row["scorer"] == chosen_scorer
            and row["norm_mode"] == "meaning_preserving"
            and row["text_source"] == source
        ]
        if not subset:
            continue
        bins = decile_reliability(
            [float(row["pred_score_norm"]) for row in subset],
            [human[str(row["sample_id"])] for row in subset],
            bins=min(5, max(2, len(subset))),
        )
        for bin_row in bins:
            calibration_rows.append({"scorer": chosen_scorer, "text_source": source, **bin_row})
    if calibration_rows:
        write_csv_contract(out_dir / "calibration_bins.csv", calibration_rows, CALIBRATION_COLUMNS)

    # -- figures ---------------------------------------------------------
    if make_figures:
        _setup_plot_style()
        try:
            _plot_mae(summary, figures_dir)
            _plot_propagation(propagation, figures_dir)
            _plot_categories(category_rows, figures_dir)
            _plot_calibration(calibration_rows, figures_dir)
        except Exception as exc:
            (figures_dir / "PLOT_ERROR.txt").write_text(str(exc), encoding="utf-8")

    metadata = {
        "track": "4-grader-eval",
        "predictions": str(predictions_path),
        "annotations": str(annotations_path),
        "split": split,
        "n_prediction_rows": len(enriched),
        "n_eval_samples": len({row["sample_id"] for row in enriched}),
        "scorers": sorted({str(row["scorer"]) for row in enriched}),
        "text_sources": sorted({str(row["text_source"]) for row in enriched}),
        "norm_modes": sorted({str(row["norm_mode"]) for row in enriched}),
        "human_agreement": agreement["overall"],
        "concept_agreement_status": concept_agreement_payload["status"],
        "primary_scorer_for_calibration": chosen_scorer,
        "seed": RANDOM_SEED,
        "notes": [
            "All tests are two-sided paired Wilcoxon signed-rank with Holm adjustment.",
            "Metrics on n<3 samples report empty correlations rather than a meaningless coefficient.",
        ],
    }
    (out_dir / "ai_eval_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "summary": summary,
        "by_category": category_rows,
        "concepts": concept_rows,
        "agreement": agreement_rows,
        "concept_agreement": concept_agreement_payload["concepts"],
        "ablation": ablation,
        "negation_impact": negation_rows,
        "propagation": propagation,
        "propagation_by_category": propagation_categories,
        "significance": tests,
        "calibration": calibration_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate AI exam grading and OCR error propagation.")
    parser.add_argument("--predictions", type=Path, default=AI_PREDICTIONS_PATH)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_PATH)
    parser.add_argument("--rubrics", type=Path, default=QUESTIONS_RUBRICS_PATH)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--split", default="test", help="'test', 'dev' or 'all'.")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--primary-scorer", default=None)
    args = parser.parse_args(argv)

    split = None if str(args.split).lower() == "all" else args.split
    tables = evaluate_grader(
        predictions_path=args.predictions,
        annotations_path=args.annotations,
        rubrics_path=args.rubrics,
        out_dir=args.out_dir,
        split=split,
        make_figures=not args.no_figures,
        primary_scorer=args.primary_scorer,
    )
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} rows")
    print(f"Artefacts written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
