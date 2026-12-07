"""Track 2 CLI: evaluate OCR outputs against verified transcripts.

Usage
-----
    python -m src.ocr_eval.run_ocr_eval --ocr results/ocr_outputs.csv \
        --annotations data/annotations.csv --out-dir results/

    # Independent development before Track 1 exists:
    python -m src.ocr_eval.run_ocr_eval --ocr tests/fixtures/mock_ocr_outputs.csv \
        --annotations data/annotations.csv --out-dir results/fixture_ocr_eval/

Deliverables (all deterministic, all CSV unless stated):

* ``ocr_eval_per_sample.csv``    - CER/WER/edit counts/defects per row.
* ``ocr_eval_summary.csv``      - mean/SD/median/IQR per engine x condition.
* ``ocr_eval_by_category.csv``  - CER/WER stratified by ``answer_category``.
* ``ocr_eval_significance.csv`` - paired Wilcoxon raw vs preprocessed per engine.
* ``ocr_error_taxonomy.csv``    - defect counts per engine x condition.
* ``figures/cer_by_engine_condition.png``, ``figures/cer_vs_wer.png``,
  ``figures/latency_by_engine.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.config import (  # noqa: E402
    ANNOTATIONS_PATH,
    OCR_OUTPUTS_PATH,
    RESULTS_DIR,
    RANDOM_SEED,
)
from src.common.io_schemas import (  # noqa: E402
    load_and_validate_annotations,
    load_and_validate_ocr_outputs,
    load_and_validate_questions_rubrics,
    write_csv_contract,
)

from .error_patterns import SUPPORTED_DEFECTS, DefectRecord, aggregate_defects, analyse_defects  # noqa: E402
from .metrics import (  # noqa: E402
    bootstrap_ci_mean,
    character_edit_stats,
    cohens_d_paired,
    descriptive,
    error_rate,
    holm_adjust,
    paired_wilcoxon,
    word_edit_stats,
)

PER_SAMPLE_COLUMNS = (
    "sample_id",
    "engine",
    "image_condition",
    "answer_category",
    "cer",
    "wer",
    "char_substitutions",
    "char_deletions",
    "char_insertions",
    "char_ref_length",
    "word_substitutions",
    "word_deletions",
    "word_insertions",
    "word_ref_length",
    "latency_ms",
    "recognized_chars",
) + SUPPORTED_DEFECTS

SUMMARY_COLUMNS = (
    "engine",
    "image_condition",
    "n",
    "cer_mean",
    "cer_sd",
    "cer_ci_low",
    "cer_ci_high",
    "cer_median",
    "cer_iqr",
    "wer_mean",
    "wer_sd",
    "wer_median",
    "wer_iqr",
    "latency_mean_ms",
    "latency_median_ms",
    "empty_outputs",
    "substitutions_total",
    "deletions_total",
    "insertions_total",
)

BY_CATEGORY_COLUMNS = (
    "engine",
    "image_condition",
    "answer_category",
    "n",
    "cer_mean",
    "cer_sd",
    "wer_mean",
    "wer_sd",
)

SIGNIFICANCE_COLUMNS = (
    "engine",
    "metric",
    "n_pairs",
    "n_nonzero",
    "raw_mean",
    "preprocessed_mean",
    "difference_mean",
    "cohens_d",
    "statistic",
    "p_value",
    "p_value_holm",
    "method",
    "note",
)

TAXONOMY_COLUMNS = (
    "engine",
    "image_condition",
    "samples",
    "defects_per_sample",
    "negation_drop_total",
    "negation_drop_per_sample",
    "negation_insert_total",
    "negation_insert_per_sample",
    "numeric_corruption_total",
    "numeric_corruption_per_sample",
    "token_split_total",
    "token_split_per_sample",
    "token_merge_total",
    "token_merge_per_sample",
    "content_omission_total",
    "content_omission_per_sample",
    "empty_output_total",
    "empty_output_per_sample",
)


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


def _plot_cer(summary_rows: list[dict[str, object]], figures_dir: Path) -> None:
    engines = sorted({str(row["engine"]) for row in summary_rows})
    preferred_order = ["raw", "prep_gray", "prep_binary", "preprocessed"]
    present = {str(row["image_condition"]) for row in summary_rows}
    conditions = [c for c in preferred_order if c in present] + sorted(present - set(preferred_order))
    colors = {
        "raw": "#c0504d",
        "prep_gray": "#e09f3e",
        "prep_binary": "#4f81bd",
        "preprocessed": "#4f81bd",
    }
    figure, axis = plt.subplots(figsize=(1.3 * max(4, len(engines)) + 2.4, 3.8))
    width = 0.78 / max(1, len(conditions))
    for offset, condition in enumerate(conditions):
        heights, errors = [], []
        for engine in engines:
            row = next(
                (
                    item
                    for item in summary_rows
                    if item["engine"] == engine and item["image_condition"] == condition
                ),
                None,
            )
            heights.append(float(row["cer_mean"]) if row else math.nan)
            errors.append(float(row["cer_sd"]) if row else math.nan)
        positions = np.arange(len(engines)) + (offset - (len(conditions) - 1) / 2.0) * width
        axis.bar(
            positions,
            heights,
            width,
            yerr=errors,
            capsize=3,
            label=condition,
            color=colors.get(condition, "#7f7f7f"),
            edgecolor="black",
            linewidth=0.5,
        )
    axis.set_xticks(np.arange(len(engines)))
    axis.set_xticklabels(engines)
    axis.set_ylabel("Character Error Rate (mean ± SD)")
    axis.set_title("Track 2 — CER by engine and image condition")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures_dir / "cer_by_engine_condition.png")
    plt.close(figure)


def _plot_cer_vs_wer(per_sample: list[dict[str, object]], figures_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    markers = {"raw": "o", "prep_gray": "s", "prep_binary": "^", "preprocessed": "^"}
    for condition, marker in markers.items():
        points = [row for row in per_sample if row["image_condition"] == condition]
        if not points:
            continue
        axis.scatter(
            [float(row["cer"]) for row in points],
            [float(row["wer"]) for row in points],
            s=28,
            marker=marker,
            alpha=0.75,
            label=condition,
            edgecolor="black",
            linewidth=0.4,
        )
    axis.set_xlabel("CER")
    axis.set_ylabel("WER")
    axis.set_title("Per-image OCR error (all engines)")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figures_dir / "cer_vs_wer.png")
    plt.close(figure)


def _plot_latency(summary_rows: list[dict[str, object]], figures_dir: Path) -> None:
    engines = sorted({str(row["engine"]) for row in summary_rows})
    figure, axis = plt.subplots(figsize=(1.4 * max(4, len(engines)) + 2.4, 3.6))
    labels, values = [], []
    colors = []
    palette = (
        ("raw", "#c0504d"),
        ("prep_gray", "#e09f3e"),
        ("prep_binary", "#4f81bd"),
        ("preprocessed", "#4f81bd"),
    )
    for engine in engines:
        for condition, colour in palette:
            row = next(
                (
                    item
                    for item in summary_rows
                    if item["engine"] == engine and item["image_condition"] == condition
                ),
                None,
            )
            if row is None:
                continue
            labels.append(f"{engine}\n{condition}")
            values.append(float(row["latency_mean_ms"]))
            colors.append(colour)
    axis.bar(range(len(values)), values, color=colors, edgecolor="black", linewidth=0.5)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("Mean latency per image (ms)")
    axis.set_title("Track 2 — OCR latency by engine and condition")
    figure.tight_layout()
    figure.savefig(figures_dir / "latency_by_engine.png")
    plt.close(figure)


def evaluate_ocr(
    ocr_path: Path = OCR_OUTPUTS_PATH,
    annotations_path: Path = ANNOTATIONS_PATH,
    out_dir: Path = RESULTS_DIR,
    make_figures: bool = True,
) -> dict[str, list[dict[str, object]]]:
    """Run every Track 2 analysis and write the artefacts. Returns the tables."""
    local_rubrics = annotations_path.parent / "questions_rubrics.json"
    rubrics = (
        load_and_validate_questions_rubrics(local_rubrics)
        if local_rubrics.is_file()
        else load_and_validate_questions_rubrics()
    )
    annotations = load_and_validate_annotations(annotations_path, rubrics_by_id=rubrics)
    annotation_by_id = {row["sample_id"]: row for row in annotations}
    ocr_rows = load_and_validate_ocr_outputs(ocr_path, valid_sample_ids=set(annotation_by_id))

    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    per_sample: list[dict[str, object]] = []
    defect_records: dict[tuple[str, str], list[DefectRecord]] = defaultdict(list)

    for row in ocr_rows:
        annotation = annotation_by_id[row["sample_id"]]
        reference = str(annotation["gt_text"])
        hypothesis = str(row["recognized_text"])

        char_stats = character_edit_stats(reference, hypothesis)
        word_stats = word_edit_stats(reference, hypothesis)
        defects = analyse_defects(reference, hypothesis)
        defect_records[(row["engine"], row["image_condition"])].append(defects)

        payload = {
            "sample_id": row["sample_id"],
            "engine": row["engine"],
            "image_condition": row["image_condition"],
            "answer_category": annotation["answer_category"],
            "cer": error_rate(char_stats),
            "wer": error_rate(word_stats),
            "char_substitutions": char_stats.substitutions,
            "char_deletions": char_stats.deletions,
            "char_insertions": char_stats.insertions,
            "char_ref_length": char_stats.ref_length,
            "word_substitutions": word_stats.substitutions,
            "word_deletions": word_stats.deletions,
            "word_insertions": word_stats.insertions,
            "word_ref_length": word_stats.ref_length,
            "latency_ms": row["latency_ms"],
            "recognized_chars": len(hypothesis),
        }
        payload.update({defect: getattr(defects, defect) for defect in SUPPORTED_DEFECTS})
        per_sample.append(payload)

    per_sample.sort(key=lambda item: (str(item["sample_id"]), str(item["engine"]), str(item["image_condition"])))

    # -- summary per engine x condition ---------------------------------
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in per_sample:
        groups[(str(row["engine"]), str(row["image_condition"]))].append(row)

    summary: list[dict[str, object]] = []
    for (engine, condition), rows in sorted(groups.items()):
        cer_stats = descriptive([float(row["cer"]) for row in rows])
        wer_stats = descriptive([float(row["wer"]) for row in rows])
        latency_stats = descriptive([float(row["latency_ms"]) for row in rows])
        ci_low, ci_high = bootstrap_ci_mean([float(row["cer"]) for row in rows], seed=RANDOM_SEED)
        summary.append(
            {
                "engine": engine,
                "image_condition": condition,
                "n": len(rows),
                "cer_mean": cer_stats["mean"],
                "cer_sd": cer_stats["sd"],
                "cer_ci_low": ci_low,
                "cer_ci_high": ci_high,
                "cer_median": cer_stats["median"],
                "cer_iqr": cer_stats["iqr"],
                "wer_mean": wer_stats["mean"],
                "wer_sd": wer_stats["sd"],
                "wer_median": wer_stats["median"],
                "wer_iqr": wer_stats["iqr"],
                "latency_mean_ms": latency_stats["mean"],
                "latency_median_ms": latency_stats["median"],
                "empty_outputs": sum(1 for row in rows if float(row["recognized_chars"]) == 0),
                "substitutions_total": sum(int(row["char_substitutions"]) for row in rows),
                "deletions_total": sum(int(row["char_deletions"]) for row in rows),
                "insertions_total": sum(int(row["char_insertions"]) for row in rows),
            }
        )

    # -- stratified by answer category ---------------------------------
    by_category: list[dict[str, object]] = []
    for (engine, condition), rows in sorted(groups.items()):
        categories: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            categories[str(row["answer_category"])].append(row)
        for category, cat_rows in sorted(categories.items()):
            cer_stats = descriptive([float(row["cer"]) for row in cat_rows])
            wer_stats = descriptive([float(row["wer"]) for row in cat_rows])
            by_category.append(
                {
                    "engine": engine,
                    "image_condition": condition,
                    "answer_category": category,
                    "n": len(cat_rows),
                    "cer_mean": cer_stats["mean"],
                    "cer_sd": cer_stats["sd"],
                    "wer_mean": wer_stats["mean"],
                    "wer_sd": wer_stats["sd"],
                }
            )

    # -- paired raw vs preprocessed conditions per engine ---------------
    significance: list[dict[str, object]] = []
    for engine in sorted({str(row["engine"]) for row in per_sample}):
        raw_rows = {
            row["sample_id"]: row
            for row in per_sample
            if row["engine"] == engine and row["image_condition"] == "raw"
        }
        for target_cond in ("preprocessed", "prep_gray", "prep_binary"):
            prep_rows = {
                row["sample_id"]: row
                for row in per_sample
                if row["engine"] == engine and row["image_condition"] == target_cond
            }
            shared = sorted(set(raw_rows) & set(prep_rows))
            if not shared:
                continue
            for metric in ("cer", "wer"):
                raw_values = [float(raw_rows[sid][metric]) for sid in shared]
                prep_values = [float(prep_rows[sid][metric]) for sid in shared]
                test = paired_wilcoxon(prep_values, raw_values)
                significance.append(
                    {
                        "engine": engine,
                        "metric": f"{metric} ({target_cond} vs raw)",
                        "n_pairs": test["n_pairs"],
                        "n_nonzero": test["n_nonzero"],
                        "raw_mean": float(np.mean(raw_values)),
                        "preprocessed_mean": float(np.mean(prep_values)),
                        "difference_mean": float(np.mean(prep_values) - np.mean(raw_values)),
                        "cohens_d": cohens_d_paired(prep_values, raw_values),
                        "statistic": test["statistic"],
                        "p_value": test["p_value"],
                        "method": test["method"],
                        "note": test["note"],
                    }
                )
    adjusted = holm_adjust([float(row["p_value"]) for row in significance])
    for row, adjusted_p in zip(significance, adjusted):
        row["p_value_holm"] = adjusted_p

    # -- defect taxonomy ------------------------------------------------
    taxonomy: list[dict[str, object]] = []
    for (engine, condition), records in sorted(defect_records.items()):
        aggregated = aggregate_defects(records)
        payload: dict[str, object] = {"engine": engine, "image_condition": condition}
        payload.update(aggregated)
        taxonomy.append(payload)

    # -- write ----------------------------------------------------------
    write_csv_contract(out_dir / "ocr_eval_per_sample.csv", per_sample, PER_SAMPLE_COLUMNS)
    write_csv_contract(out_dir / "ocr_eval_summary.csv", summary, SUMMARY_COLUMNS)
    write_csv_contract(out_dir / "ocr_eval_by_category.csv", by_category, BY_CATEGORY_COLUMNS)
    write_csv_contract(out_dir / "ocr_eval_significance.csv", significance, SIGNIFICANCE_COLUMNS)
    write_csv_contract(out_dir / "ocr_error_taxonomy.csv", taxonomy, TAXONOMY_COLUMNS)

    if make_figures:
        _setup_plot_style()
        try:
            _plot_cer(summary, figures_dir)
            _plot_cer_vs_wer(per_sample, figures_dir)
            _plot_latency(summary, figures_dir)
        except Exception as exc:  # plotting must never invalidate the tables
            (out_dir / "figures" / "PLOT_ERROR.txt").write_text(str(exc), encoding="utf-8")

    metadata = {
        "track": "2-ocr-eval",
        "ocr_input": str(ocr_path),
        "annotations": str(annotations_path),
        "n_ocr_rows": len(ocr_rows),
        "n_samples": len({row["sample_id"] for row in ocr_rows}),
        "engines": sorted({str(row["engine"]) for row in ocr_rows}),
        "conditions": sorted({str(row["image_condition"]) for row in ocr_rows}),
        "bootstrap_resamples": 2000,
        "seed": RANDOM_SEED,
    }
    (out_dir / "ocr_eval_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "per_sample": per_sample,
        "summary": summary,
        "by_category": by_category,
        "significance": significance,
        "taxonomy": taxonomy,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate OCR outputs (CER/WER/defects).")
    parser.add_argument("--ocr", type=Path, default=OCR_OUTPUTS_PATH)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    tables = evaluate_ocr(
        ocr_path=args.ocr,
        annotations_path=args.annotations,
        out_dir=args.out_dir,
        make_figures=not args.no_figures,
    )
    for name, rows in tables.items():
        print(f"{name}: {len(rows)} rows")
    print(f"Artefacts written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
