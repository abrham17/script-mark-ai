"""Track 4: inter-annotator human agreement baseline.

Before any model is judged, the benchmark itself must be judged.  Two human
scores that disagree by 40% of the mark range make every downstream MAE
difference meaningless, so this module quantifies:

* normalised score agreement (``MAE``, Pearson r, Spearman rho, exact rate)
* per-concept Cohen's kappa (binary rubric labels from both annotators)

All functions take the validated annotation dicts produced by
``src.common.io_schemas.load_and_validate_annotations`` and the rubric table
from ``load_and_validate_questions_rubrics``; nothing here imports Track 3.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

MIN_SAMPLES_FOR_CORRELATION = 3


def _fmt(value: float) -> float | str:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


def _correlations(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    """Pearson and Spearman correlations with small-n honesty."""
    from scipy import stats

    array_x = np.asarray(x, dtype=float)
    array_y = np.asarray(y, dtype=float)
    if array_x.size < MIN_SAMPLES_FOR_CORRELATION:
        return {"pearson_r": math.nan, "spearman_rho": math.nan}
    if np.allclose(array_x, array_x[0]) or np.allclose(array_y, array_y[0]):
        return {"pearson_r": math.nan, "spearman_rho": math.nan}
    pearson = stats.pearsonr(array_x, array_y)
    spearman = stats.spearmanr(array_x, array_y)
    return {"pearson_r": float(pearson.statistic), "spearman_rho": float(spearman.statistic)}


def score_agreement(
    annotations: Sequence[dict[str, Any]],
    rubrics_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Human-human agreement on normalised marks (overall and per question)."""
    normalised_1: list[float] = []
    normalised_2: list[float] = []
    raw_gaps: list[float] = []
    by_question: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for row in annotations:
        question = rubrics_by_id[row["question_id"]]
        max_marks = float(question["max_marks"])
        first = float(row["human_score_1"]) / max_marks
        second = float(row["human_score_2"]) / max_marks
        normalised_1.append(first)
        normalised_2.append(second)
        raw_gaps.append(abs(float(row["human_score_1"]) - float(row["human_score_2"])))
        by_question[str(row["question_id"])].append((first, second))

    differences = np.abs(np.asarray(normalised_1) - np.asarray(normalised_2))
    correlations = _correlations(normalised_1, normalised_2)

    per_question: list[dict[str, Any]] = []
    for question_id, pairs in sorted(by_question.items()):
        xs = [pair[0] for pair in pairs]
        ys = [pair[1] for pair in pairs]
        question_corr = _correlations(xs, ys)
        per_question.append(
            {
                "question_id": question_id,
                "n": len(pairs),
                "mae_norm": float(np.mean(np.abs(np.asarray(xs) - np.asarray(ys)))),
                "pearson_r": _fmt(question_corr["pearson_r"]),
                "spearman_rho": _fmt(question_corr["spearman_rho"]),
            }
        )

    return {
        "overall": {
            "n": len(normalised_1),
            "mae_norm": float(differences.mean()) if differences.size else math.nan,
            "mae_marks": float(np.mean(raw_gaps)) if raw_gaps else math.nan,
            "exact_agreement_rate": float(np.mean(differences <= 1e-9)) if differences.size else math.nan,
            "within_0_10_rate": float(np.mean(differences <= 0.10)) if differences.size else math.nan,
            "max_disagreement_norm": float(differences.max()) if differences.size else math.nan,
            "pearson_r": _fmt(correlations["pearson_r"]),
            "spearman_rho": _fmt(correlations["spearman_rho"]),
        },
        "per_question": per_question,
    }


def concept_agreement(annotations: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Cohen's kappa for each binary rubric concept across the annotators.

    The annotations contract carries a single consensus ``concept_labels`` map,
    not two independent maps.  Two honest options exist: (a) report kappa as
    unavailable, or (b) derive the second annotator's labels.  We do neither by
    invention: ``human_score_1``/``human_score_2`` are score-level labels only,
    so this function reports kappa for the *derived* per-concept labels from
    each annotator only when an explicit ``concept_labels_2`` column is present
    in the raw CSV, and otherwise returns ``status='unavailable'`` with the
    reason.  The report documents this dataset gap rather than faking agreement.
    """
    concept_ids: set[str] = set()
    for row in annotations:
        concept_ids.update(row["concept_labels"].keys())

    from sklearn.metrics import cohen_kappa_score

    rows: list[dict[str, Any]] = []
    for concept_id in sorted(concept_ids):
        labels = [int(row["concept_labels"].get(concept_id, 0)) for row in annotations]
        second = [row.get("concept_labels_2", {}).get(concept_id) if isinstance(row.get("concept_labels_2"), dict) else None for row in annotations]
        if all(value is None for value in second):
            rows.append(
                {
                    "concept_id": concept_id,
                    "n": len(labels),
                    "positive_rate": float(np.mean(labels)),
                    "cohens_kappa": "",
                    "status": "unavailable: single consensus label set in contract",
                }
            )
            continue
        paired = [(first, int(sec)) for first, sec in zip(labels, second) if sec is not None]
        if len(paired) < 2 or len({pair[0] for pair in paired} | {pair[1] for pair in paired}) < 2:
            kappa = math.nan
            status = "not estimable (single class or n<2)"
        else:
            kappa = float(cohen_kappa_score([p[0] for p in paired], [p[1] for p in paired]))
            status = "ok"
        rows.append(
            {
                "concept_id": concept_id,
                "n": len(paired),
                "positive_rate": float(np.mean([p[0] for p in paired])) if paired else math.nan,
                "cohens_kappa": _fmt(kappa),
                "status": status,
            }
        )

    return {"concepts": rows, "status": "available" if any(r["cohens_kappa"] != "" for r in rows) else "unavailable"}


def derive_label_from_score(
    score_norm: float, rubric_weights: Iterable[float], tolerance: float = 0.15
) -> dict[str, int]:
    """Not used for reporting — documents why score-derived concept labels are invalid.

    Kept as an explicit, tested no-op so nobody later "reconstructs" annotator 2's
    concept labels from their score: weighted coverage is many-to-one (a 0.8 can
    be concepts {1,1,0} or {1,0,1}), so the derivation is not identifiable.
    """
    return {}
