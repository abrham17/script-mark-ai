"""Fetch and convert real public benchmarks (Teklia/IAM-line & nkazi/MohlerASAG).

Provenance & Licensing
----------------------
1. ``Teklia/IAM-line`` (IAM Handwriting Database, Marti & Bunke 2002):
   Non-commercial research & educational use. Downloaded from Hugging Face
   ``data/validation.parquet`` (real English handwritten line scans + verified
   ground-truth text). We sample ``--iam-limit`` (default 120) diverse lines
   into ``data/real_ocr/raw_images/`` and ``data/real_ocr/annotations.csv``.
2. ``nkazi/MohlerASAG`` (Mohler, Bunescu & Mihalcea 2011, CC-BY-4.0):
   University of North Texas Data Structures open-ended short-answer exams
   with two independent human graders (``score_grader_1``, ``score_grader_2``).
   All 2,273 responses across 81 CS questions are converted into
   ``data/real_asag/questions_rubrics.json`` and ``data/real_asag/annotations.csv``
   using strict **question-grouped** dev/test splits (zero question or answer
   leakage across splits).

Usage
-----
    .venv/bin/python -m scripts.fetch_real_datasets --iam-limit 120
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from src.common.config import ANNOTATIONS_COLUMNS, REPO_ROOT

IAM_PARQUET_URL = "https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/validation.parquet"
MOHLER_PARQUET_URL = "https://huggingface.co/datasets/nkazi/MohlerASAG/resolve/main/data/raw-oe-00001.parquet"

REAL_OCR_DIR = REPO_ROOT / "data" / "real_ocr"
REAL_ASAG_DIR = REPO_ROOT / "data" / "real_asag"
CACHE_PARQUET_DIR = REPO_ROOT / "data" / ".downloads"


def _download_if_missing(url: str, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "scriptmark-dataset-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, target.open("wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
    h = hashlib.sha256()
    with target.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _extract_iam_subset(parquet_path: Path, limit: int = 120) -> dict[str, Any]:
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    # Filter clean, readable English lines (>= 12 chars) and take an evenly spaced
    # deterministic stride across the validation split for writer/content diversity.
    eligible = [
        (idx, row)
        for idx, row in enumerate(records)
        if isinstance(row.get("text"), str) and len(row["text"].strip()) >= 12
    ]
    if limit > 0 and len(eligible) > limit:
        step = len(eligible) / float(limit)
        selected = [eligible[int(i * step)] for i in range(limit)]
    else:
        selected = eligible

    raw_images_dir = REAL_OCR_DIR / "raw_images"
    raw_images_dir.mkdir(parents=True, exist_ok=True)

    # Create one dummy question rubric entry so Track 2's validator runs seamlessly.
    rubric_payload = [
        {
            "question_id": "IAM_LINE",
            "subject": "English Handwriting Benchmark (IAM)",
            "question_text": "Transcribe the handwritten English line.",
            "max_marks": 5.0,
            "model_answer": "Handwritten English line transcription benchmark.",
            "rubric_concepts": [
                {
                    "concept_id": "IAM_C1",
                    "description": "Legible English handwritten text line",
                    "weight": 1.0,
                }
            ],
        }
    ]
    (REAL_OCR_DIR / "questions_rubrics.json").write_text(
        json.dumps(rubric_payload, indent=2), encoding="utf-8"
    )

    ann_rows: list[dict[str, str]] = []
    for pos, (orig_idx, row) in enumerate(selected, start=1):
        sample_id = f"IAM_{pos:03d}"
        img_obj = row["image"]
        img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else bytes(img_obj)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        image_filename = f"{sample_id}.png"
        img.save(raw_images_dir / image_filename, format="PNG")

        text = " ".join(str(row["text"]).split())
        # Stratify by presence of negations / digits so defect taxonomy has natural categories.
        lowered = f" {text.lower()} "
        if any(tok in lowered for tok in (" not ", " never ", " no ", "n't ", " without ")):
            category = "incorrect_negated"
        elif any(ch.isdigit() for ch in text):
            category = "partial"
        else:
            category = "correct_literal"

        split = "dev" if pos % 5 == 0 else "test"
        ann_rows.append(
            {
                "sample_id": sample_id,
                "question_id": "IAM_LINE",
                "split": split,
                "image_path": image_filename,
                "answer_category": category,
                "gt_text": text,
                "human_score_1": "5.0",
                "human_score_2": "5.0",
                "human_score_norm": "1.0",
                "concept_labels_json": json.dumps({"IAM_C1": 1}),
            }
        )

    ann_path = REAL_OCR_DIR / "annotations.csv"
    with ann_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ANNOTATIONS_COLUMNS))
        writer.writeheader()
        writer.writerows(ann_rows)

    return {
        "source": "Teklia/IAM-line (validation.parquet)",
        "license": "IAM Handwriting Database (non-commercial research/educational)",
        "total_available_rows": len(records),
        "selected_rows": len(ann_rows),
        "dev_rows": sum(1 for r in ann_rows if r["split"] == "dev"),
        "test_rows": sum(1 for r in ann_rows if r["split"] == "test"),
        "annotations": str(ann_path),
    }


def _extract_mohler(parquet_path: Path) -> dict[str, Any]:
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    REAL_ASAG_DIR.mkdir(parents=True, exist_ok=True)

    # Group by question (derived from id prefix EXX.QXX, or exact question string).
    question_order: list[str] = []
    q_meta: dict[str, dict[str, Any]] = {}
    for row in records:
        raw_id = str(row["id"]).strip()
        q_prefix = ".".join(raw_id.split(".")[:2]) if "." in raw_id else raw_id
        if q_prefix not in q_meta:
            question_order.append(q_prefix)
            q_meta[q_prefix] = {
                "question_id": q_prefix,
                "subject": "Data Structures (UNT Mohler ASAG)",
                "question_text": " ".join(str(row["question"]).split()),
                "max_marks": 5.0,
                "model_answer": " ".join(str(row["instructor_answer"]).split()),
                "rubric_concepts": [
                    {
                        "concept_id": f"{q_prefix}_C1",
                        "description": " ".join(str(row["instructor_answer"]).split()),
                        "weight": 1.0,
                    }
                ],
            }

    # Strict question-grouped split: every 4th question (by order) is dev (~25%),
    # remaining ~75% of questions are held-out test (zero question or answer leakage).
    dev_qids = {qid for idx, qid in enumerate(question_order) if idx % 4 == 0}

    rubrics = [q_meta[qid] for qid in question_order]
    (REAL_ASAG_DIR / "questions_rubrics.json").write_text(
        json.dumps(rubrics, indent=2), encoding="utf-8"
    )

    ann_rows: list[dict[str, str]] = []
    for row in records:
        raw_id = str(row["id"]).strip()
        q_prefix = ".".join(raw_id.split(".")[:2]) if "." in raw_id else raw_id
        student_text = " ".join(str(row["student_answer"]).split())
        if not student_text:
            continue
        s1 = float(row["score_grader_1"])
        s2 = float(row["score_grader_2"])
        s_avg = float(row["score_avg"])
        # Mohler scores are already mapped onto [0, 5] in nkazi/MohlerASAG.
        s1_clamped = min(max(s1, 0.0), 5.0)
        s2_clamped = min(max(s2, 0.0), 5.0)
        norm = min(max(s_avg / 5.0, 0.0), 1.0)

        if norm >= 0.85:
            category = "correct_literal"
        elif norm >= 0.40:
            category = "partial"
        else:
            lowered = f" {student_text.lower()} "
            if any(tok in lowered for tok in (" not ", " no ", " never ", "n't ", " without ")):
                category = "incorrect_negated"
            else:
                category = "incorrect_offtopic"

        split = "dev" if q_prefix in dev_qids else "test"
        concept_val = 1 if norm >= 0.70 else 0
        ann_rows.append(
            {
                "sample_id": raw_id,
                "question_id": q_prefix,
                "split": split,
                "image_path": f"{raw_id}.png",
                "answer_category": category,
                "gt_text": student_text,
                "human_score_1": f"{s1_clamped:.3f}",
                "human_score_2": f"{s2_clamped:.3f}",
                "human_score_norm": f"{norm:.4f}",
                "concept_labels_json": json.dumps({f"{q_prefix}_C1": concept_val}),
            }
        )

    ann_path = REAL_ASAG_DIR / "annotations.csv"
    with ann_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ANNOTATIONS_COLUMNS))
        writer.writeheader()
        writer.writerows(ann_rows)

    return {
        "source": "nkazi/MohlerASAG (data/raw-oe-00001.parquet)",
        "license": "CC-BY-4.0",
        "questions": len(rubrics),
        "dev_questions": len(dev_qids),
        "test_questions": len(rubrics) - len(dev_qids),
        "total_rows": len(ann_rows),
        "dev_rows": sum(1 for r in ann_rows if r["split"] == "dev"),
        "test_rows": sum(1 for r in ann_rows if r["split"] == "test"),
        "annotations": str(ann_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and format real IAM + MohlerASAG corpora.")
    parser.add_argument("--iam-limit", type=int, default=120)
    args = parser.parse_args(argv)

    iam_pq = CACHE_PARQUET_DIR / "iam_validation.parquet"
    mohler_pq = CACHE_PARQUET_DIR / "mohler_raw_oe.parquet"

    print("Downloading Teklia/IAM-line validation parquet...")
    iam_sha = _download_if_missing(IAM_PARQUET_URL, iam_pq)
    print("Downloading nkazi/MohlerASAG raw-oe parquet...")
    mohler_sha = _download_if_missing(MOHLER_PARQUET_URL, mohler_pq)

    iam_info = _extract_iam_subset(iam_pq, limit=args.iam_limit)
    iam_info["parquet_sha256"] = iam_sha
    mohler_info = _extract_mohler(mohler_pq)
    mohler_info["parquet_sha256"] = mohler_sha

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iam": iam_info,
        "mohler": mohler_info,
    }
    manifest_path = REPO_ROOT / "data" / "real_datasets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
