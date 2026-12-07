"""CSV and JSON schema validators for cross-track file contracts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .config import (
    AI_PREDICTIONS_COLUMNS,
    ANNOTATIONS_COLUMNS,
    ANNOTATIONS_PATH,
    OCR_OUTPUTS_COLUMNS,
    QUESTIONS_RUBRICS_PATH,
    RAW_IMAGES_DIR,
    VALID_ANSWER_CATEGORIES,
    VALID_IMAGE_CONDITIONS,
    VALID_NORM_MODES,
    VALID_SPLITS,
)


class SchemaValidationError(ValueError):
    """Raised when an input or contract file violates its required schema."""


def _require_non_empty_str(value: Any, field_name: str, context: str) -> str:
    """Validate that a value is a non-empty string after stripping whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(
            f"{context}: '{field_name}' must be a non-empty string."
        )
    return value.strip()


def _parse_bounded_float(
    raw_value: Any,
    field_name: str,
    context: str,
    min_val: float = 0.0,
    max_val: float | None = None,
) -> float:
    """Parse a finite float and check inclusive lower/upper bounds."""
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(
            f"{context}: '{field_name}' must be a float, got {raw_value!r}."
        ) from exc

    if not math.isfinite(parsed):
        raise SchemaValidationError(f"{context}: '{field_name}' must be finite.")
    if parsed < min_val:
        raise SchemaValidationError(
            f"{context}: '{field_name}'={parsed} is below minimum {min_val}."
        )
    if max_val is not None and parsed > max_val:
        raise SchemaValidationError(
            f"{context}: '{field_name}'={parsed} exceeds maximum {max_val}."
        )
    return parsed


def _parse_json_dict(raw_json: Any, field_name: str, context: str) -> dict[str, Any]:
    """Parse a JSON string (or accept an existing dict) and ensure it is a JSON object."""
    if isinstance(raw_json, dict):
        return raw_json
    if not isinstance(raw_json, str):
        raise SchemaValidationError(
            f"{context}: '{field_name}' must be a JSON object string."
        )
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(
            f"{context}: '{field_name}' contains invalid JSON ({exc})."
        ) from exc
    if not isinstance(parsed, dict):
        raise SchemaValidationError(
            f"{context}: '{field_name}' JSON must decode to an object."
        )
    return parsed


def _parse_binary_concept_map(
    raw_json: Any,
    field_name: str,
    context: str,
    expected_concepts: set[str] | None = None,
    allow_empty: bool = False,
) -> dict[str, int]:
    """Validate a JSON mapping of concept_id -> 0/1."""
    decoded = _parse_json_dict(raw_json, field_name, context)
    if not decoded:
        if allow_empty:
            return {}
        raise SchemaValidationError(f"{context}: '{field_name}' cannot be empty.")

    validated: dict[str, int] = {}
    for concept_id, label in decoded.items():
        if not isinstance(concept_id, str) or not concept_id.strip():
            raise SchemaValidationError(
                f"{context}: '{field_name}' has invalid concept key {concept_id!r}."
            )
        if isinstance(label, bool) or label not in (0, 1):
            raise SchemaValidationError(
                f"{context}: concept '{concept_id}' in '{field_name}' must be 0 or 1, got {label!r}."
            )
        validated[concept_id] = int(label)

    if expected_concepts is not None and set(validated.keys()) != expected_concepts:
        raise SchemaValidationError(
            f"{context}: '{field_name}' keys {sorted(validated.keys())} do not match "
            f"rubric concepts {sorted(expected_concepts)}."
        )
    return validated


def _read_csv_with_columns(
    path: Path,
    expected_columns: tuple[str, ...],
    label: str,
    optional_tail_columns: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file and verify its ordered column header."""
    if not path.exists():
        raise SchemaValidationError(f"{label} file not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SchemaValidationError(f"{label} CSV is empty: {path}")
        actual = tuple(reader.fieldnames)
        allowed = {expected_columns}
        for col in optional_tail_columns:
            allowed.add(expected_columns + (col,))
        if actual not in allowed:
            raise SchemaValidationError(
                f"{label} columns {actual} do not match expected contract {expected_columns}."
            )
        rows = list(reader)

    if not rows:
        raise SchemaValidationError(f"{label} CSV contains zero data rows: {path}")
    return rows


def write_csv_contract(
    path: Path, rows: Iterable[dict[str, Any]], columns: tuple[str, ...]
) -> None:
    """Write contract rows deterministically with the exact required column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def load_and_validate_questions_rubrics(
    path: Path = QUESTIONS_RUBRICS_PATH,
) -> dict[str, dict[str, Any]]:
    """Load and validate questions_rubrics.json, returning a dict keyed by question_id."""
    if not path.exists():
        raise SchemaValidationError(f"questions_rubrics file not found: {path}")

    try:
        raw_items = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(raw_items, list) or not raw_items:
        raise SchemaValidationError(
            f"{path}: questions_rubrics.json must be a non-empty JSON array."
        )

    questions_by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw_items):
        ctx = f"questions_rubrics[{idx}]"
        if not isinstance(item, dict):
            raise SchemaValidationError(f"{ctx} must be a JSON object.")

        qid = _require_non_empty_str(item.get("question_id"), "question_id", ctx)
        if qid in questions_by_id:
            raise SchemaValidationError(f"{ctx}: duplicate question_id '{qid}'.")

        subject = _require_non_empty_str(item.get("subject"), "subject", ctx)
        question_text = _require_non_empty_str(
            item.get("question_text"), "question_text", ctx
        )
        model_answer = _require_non_empty_str(
            item.get("model_answer"), "model_answer", ctx
        )
        max_marks = _parse_bounded_float(
            item.get("max_marks"), "max_marks", ctx, min_val=1e-6
        )

        concepts_raw = item.get("rubric_concepts")
        if not isinstance(concepts_raw, list) or not concepts_raw:
            raise SchemaValidationError(
                f"{ctx}: 'rubric_concepts' must be a non-empty list."
            )

        seen_cids: set[str] = set()
        validated_concepts: list[dict[str, Any]] = []
        weight_sum = 0.0
        for c_idx, concept in enumerate(concepts_raw):
            c_ctx = f"{ctx}.rubric_concepts[{c_idx}]"
            if not isinstance(concept, dict):
                raise SchemaValidationError(f"{c_ctx} must be an object.")
            cid = _require_non_empty_str(concept.get("concept_id"), "concept_id", c_ctx)
            if cid in seen_cids:
                raise SchemaValidationError(f"{c_ctx}: duplicate concept_id '{cid}'.")
            seen_cids.add(cid)
            desc = _require_non_empty_str(
                concept.get("description"), "description", c_ctx
            )
            weight = _parse_bounded_float(
                concept.get("weight"), "weight", c_ctx, min_val=1e-6, max_val=1.0
            )
            weight_sum += weight
            validated_concepts.append(
                {"concept_id": cid, "description": desc, "weight": weight}
            )

        if abs(weight_sum - 1.0) > 1e-3:
            raise SchemaValidationError(
                f"{ctx}: rubric concept weights must sum to 1.0, got {weight_sum:.4f}."
            )

        questions_by_id[qid] = {
            "question_id": qid,
            "subject": subject,
            "question_text": question_text,
            "max_marks": max_marks,
            "model_answer": model_answer,
            "rubric_concepts": validated_concepts,
        }

    return questions_by_id


def load_and_validate_annotations(
    path: Path = ANNOTATIONS_PATH,
    rubrics_by_id: dict[str, dict[str, Any]] | None = None,
    check_images: bool = False,
    raw_images_dir: Path = RAW_IMAGES_DIR,
) -> list[dict[str, Any]]:
    """Load and validate annotations.csv against the shared dataset contract."""
    rows = _read_csv_with_columns(
        path,
        ANNOTATIONS_COLUMNS,
        "annotations",
        optional_tail_columns=("concept_labels_2_json",),
    )
    seen_sample_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=2):
        ctx = f"annotations.csv line {idx}"
        sample_id = _require_non_empty_str(row["sample_id"], "sample_id", ctx)
        if sample_id in seen_sample_ids:
            raise SchemaValidationError(f"{ctx}: duplicate sample_id '{sample_id}'.")
        seen_sample_ids.add(sample_id)

        qid = _require_non_empty_str(row["question_id"], "question_id", ctx)
        expected_concepts: set[str] | None = None
        max_marks: float | None = None
        if rubrics_by_id is not None:
            if qid not in rubrics_by_id:
                raise SchemaValidationError(
                    f"{ctx}: unknown question_id '{qid}' not in questions_rubrics.json."
                )
            question = rubrics_by_id[qid]
            max_marks = question["max_marks"]
            expected_concepts = {c["concept_id"] for c in question["rubric_concepts"]}

        split = _require_non_empty_str(row["split"], "split", ctx)
        if split not in VALID_SPLITS:
            raise SchemaValidationError(
                f"{ctx}: 'split' must be one of {VALID_SPLITS}, got {split!r}."
            )

        image_path = _require_non_empty_str(row["image_path"], "image_path", ctx)
        if check_images and not (raw_images_dir / image_path).is_file():
            raise SchemaValidationError(
                f"{ctx}: referenced image file missing: {raw_images_dir / image_path}"
            )

        category = _require_non_empty_str(
            row["answer_category"], "answer_category", ctx
        )
        if category not in VALID_ANSWER_CATEGORIES:
            raise SchemaValidationError(
                f"{ctx}: 'answer_category' must be one of {VALID_ANSWER_CATEGORIES}, got {category!r}."
            )

        gt_text = _require_non_empty_str(row["gt_text"], "gt_text", ctx)
        s1 = _parse_bounded_float(
            row["human_score_1"], "human_score_1", ctx, min_val=0.0, max_val=max_marks
        )
        s2 = _parse_bounded_float(
            row["human_score_2"], "human_score_2", ctx, min_val=0.0, max_val=max_marks
        )
        score_norm = _parse_bounded_float(
            row["human_score_norm"], "human_score_norm", ctx, min_val=0.0, max_val=1.0
        )
        concept_labels = _parse_binary_concept_map(
            row["concept_labels_json"],
            "concept_labels_json",
            ctx,
            expected_concepts=expected_concepts,
            allow_empty=False,
        )
        concept_labels_2 = None
        if "concept_labels_2_json" in row and str(row["concept_labels_2_json"]).strip():
            concept_labels_2 = _parse_binary_concept_map(
                row["concept_labels_2_json"],
                "concept_labels_2_json",
                ctx,
                expected_concepts=expected_concepts,
                allow_empty=False,
            )

        record = {
            "sample_id": sample_id,
            "question_id": qid,
            "split": split,
            "image_path": image_path,
            "answer_category": category,
            "gt_text": gt_text,
            "human_score_1": s1,
            "human_score_2": s2,
            "human_score_norm": score_norm,
            "concept_labels": concept_labels,
        }
        if concept_labels_2 is not None:
            record["concept_labels_2"] = concept_labels_2
        validated.append(record)

    return validated


def load_and_validate_ocr_outputs(
    path: Path, valid_sample_ids: set[str] | None = None
) -> list[dict[str, Any]]:
    """Load and validate Track 1 output contract (results/ocr_outputs.csv)."""
    rows = _read_csv_with_columns(path, OCR_OUTPUTS_COLUMNS, "ocr_outputs")
    seen_keys: set[tuple[str, str, str]] = set()
    validated: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=2):
        ctx = f"{path.name} line {idx}"
        sample_id = _require_non_empty_str(row["sample_id"], "sample_id", ctx)
        if valid_sample_ids is not None and sample_id not in valid_sample_ids:
            raise SchemaValidationError(
                f"{ctx}: unknown sample_id '{sample_id}' not in annotations.csv."
            )

        engine = _require_non_empty_str(row["engine"], "engine", ctx)
        condition = _require_non_empty_str(
            row["image_condition"], "image_condition", ctx
        )
        if condition not in VALID_IMAGE_CONDITIONS:
            raise SchemaValidationError(
                f"{ctx}: 'image_condition' must be one of {VALID_IMAGE_CONDITIONS}, got {condition!r}."
            )

        key = (sample_id, engine, condition)
        if key in seen_keys:
            raise SchemaValidationError(f"{ctx}: duplicate key {key}.")
        seen_keys.add(key)

        recognized_text = row["recognized_text"]
        if not isinstance(recognized_text, str):
            raise SchemaValidationError(f"{ctx}: 'recognized_text' must be a string.")

        latency_ms = _parse_bounded_float(
            row["latency_ms"], "latency_ms", ctx, min_val=0.0
        )

        validated.append(
            {
                "sample_id": sample_id,
                "engine": engine,
                "image_condition": condition,
                "recognized_text": recognized_text,
                "latency_ms": latency_ms,
            }
        )

    return validated


def load_and_validate_ai_predictions(
    path: Path,
    valid_sample_ids: set[str] | None = None,
    rubrics_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Load and validate Track 3 output contract (results/ai_predictions.csv)."""
    rows = _read_csv_with_columns(path, AI_PREDICTIONS_COLUMNS, "ai_predictions")
    seen_keys: set[tuple[str, str, str, str]] = set()
    validated: list[dict[str, Any]] = []

    for idx, row in enumerate(rows, start=2):
        ctx = f"{path.name} line {idx}"
        sample_id = _require_non_empty_str(row["sample_id"], "sample_id", ctx)
        if valid_sample_ids is not None and sample_id not in valid_sample_ids:
            raise SchemaValidationError(
                f"{ctx}: unknown sample_id '{sample_id}' not in annotations.csv."
            )

        qid = _require_non_empty_str(row["question_id"], "question_id", ctx)
        expected_concepts: set[str] | None = None
        if rubrics_by_id is not None:
            if qid not in rubrics_by_id:
                raise SchemaValidationError(
                    f"{ctx}: unknown question_id '{qid}' not in questions_rubrics.json."
                )
            expected_concepts = {
                c["concept_id"] for c in rubrics_by_id[qid]["rubric_concepts"]
            }

        text_source = _require_non_empty_str(row["text_source"], "text_source", ctx)
        norm_mode = _require_non_empty_str(row["norm_mode"], "norm_mode", ctx)
        if norm_mode not in VALID_NORM_MODES:
            raise SchemaValidationError(
                f"{ctx}: 'norm_mode' must be one of {VALID_NORM_MODES}, got {norm_mode!r}."
            )

        scorer = _require_non_empty_str(row["scorer"], "scorer", ctx)
        key = (sample_id, text_source, norm_mode, scorer)
        if key in seen_keys:
            raise SchemaValidationError(f"{ctx}: duplicate prediction key {key}.")
        seen_keys.add(key)

        pred_score_norm = _parse_bounded_float(
            row["pred_score_norm"], "pred_score_norm", ctx, min_val=0.0, max_val=1.0
        )
        pred_concepts = _parse_binary_concept_map(
            row["pred_concepts_json"],
            "pred_concepts_json",
            ctx,
            expected_concepts=expected_concepts,
            allow_empty=True,
        )
        evidence = _parse_json_dict(row["evidence_json"], "evidence_json", ctx)

        validated.append(
            {
                "sample_id": sample_id,
                "question_id": qid,
                "text_source": text_source,
                "norm_mode": norm_mode,
                "scorer": scorer,
                "pred_score_norm": pred_score_norm,
                "pred_concepts": pred_concepts,
                "evidence": evidence,
            }
        )

    return validated


def main() -> None:
    """CLI entrypoint to validate shared dataset and optional contract CSV files."""
    parser = argparse.ArgumentParser(
        description="Validate scriptmark shared JSON/CSV contracts."
    )
    parser.add_argument(
        "--rubrics", type=Path, default=QUESTIONS_RUBRICS_PATH, help="Path to questions_rubrics.json"
    )
    parser.add_argument(
        "--annotations", type=Path, default=ANNOTATIONS_PATH, help="Path to annotations.csv"
    )
    parser.add_argument(
        "--ocr", type=Path, default=None, help="Optional ocr_outputs.csv to validate"
    )
    parser.add_argument(
        "--predictions", type=Path, default=None, help="Optional ai_predictions.csv to validate"
    )
    parser.add_argument(
        "--check-images",
        action="store_true",
        help="Verify that every image_path in annotations.csv exists on disk",
    )
    args = parser.parse_args()

    rubrics = load_and_validate_questions_rubrics(args.rubrics)
    annotations = load_and_validate_annotations(
        args.annotations, rubrics_by_id=rubrics, check_images=args.check_images
    )
    sample_ids = {row["sample_id"] for row in annotations}
    print(
        f"OK: {len(rubrics)} questions and {len(annotations)} annotations validated."
    )

    if args.ocr is not None:
        ocr_rows = load_and_validate_ocr_outputs(args.ocr, valid_sample_ids=sample_ids)
        print(f"OK: {len(ocr_rows)} OCR output rows validated.")

    if args.predictions is not None:
        pred_rows = load_and_validate_ai_predictions(
            args.predictions, valid_sample_ids=sample_ids, rubrics_by_id=rubrics
        )
        print(f"OK: {len(pred_rows)} AI prediction rows validated.")


if __name__ == "__main__":
    main()
