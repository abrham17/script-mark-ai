"""End-to-end wrapper: Track 1 -> Track 2 -> Track 3 -> Track 4.

    python -m experiments.run_all
    python -m experiments.run_all --skip-ocr          # no OCR engines installed
    python -m experiments.run_all --engines tesseract --limit 6

Every stage is the real CLI implementation (called as a library), so running
this file and running the four commands by hand produce identical artefacts.
The only extra output is ``results/run_manifest.json``: the run-level provenance
record cited by the technical report (git commit, package versions, row counts,
per-stage status and timings).

A stage that fails does not silently pass: its status is recorded as
``failed`` with the exception text, and the process exits non-zero after
attempting the remaining independent stages.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.common.config import ANNOTATIONS_PATH, QUESTIONS_RUBRICS_PATH, RAW_IMAGES_DIR, RESULTS_DIR
from src.exam_grader.run_grader import run_grader
from src.grader_eval.run_grader_eval import evaluate_grader
from src.ocr.engines import available_engines, engine_report
from src.ocr.run_ocr import run_ocr
from src.ocr_eval.run_ocr_eval import evaluate_ocr


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for module_name in ("numpy", "scipy", "sklearn", "cv2", "matplotlib", "torch", "transformers", "easyocr"):
        try:
            module = __import__(module_name)
        except Exception:
            continue
        versions[module_name] = str(getattr(module, "__version__", "unknown"))
    return versions


def _stage(name: str, action: Callable[[], Any]) -> dict[str, Any]:
    started = time.perf_counter()
    record: dict[str, Any] = {"stage": name, "status": "ok"}
    try:
        result = action()
        if isinstance(result, dict):
            record["artefact_rows"] = {key: len(value) for key, value in result.items()}
        record["seconds"] = round(time.perf_counter() - started, 2)
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc(limit=6)
        record["seconds"] = round(time.perf_counter() - started, 2)
    print(f"[{record['status']:>6}] {name} ({record['seconds']}s)")
    if record["status"] == "failed":
        print(record["error"])
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run all four tracks end to end.")
    parser.add_argument("--skip-ocr", action="store_true", help="Skip Track 1/2 (no OCR available).")
    parser.add_argument("--engines", nargs="*", default=None)
    parser.add_argument("--conditions", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit samples for a smoke run.")
    parser.add_argument("--rubrics", type=Path, default=QUESTIONS_RUBRICS_PATH)
    parser.add_argument("--images-dir", type=Path, default=RAW_IMAGES_DIR)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--split", default="test")
    parser.add_argument("--semantic-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--semantic-models", nargs="*", default=None)
    parser.add_argument("--include-cross-encoder", action="store_true")
    parser.add_argument("--include-supervised", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr_out = out_dir / "ocr_outputs.csv"
    predictions_out = out_dir / "ai_predictions.csv"

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "engine_availability": engine_report(),
        "available_engines": available_engines(),
        "config": {
            "rubrics": str(args.rubrics),
            "annotations": str(args.annotations),
            "images_dir": str(args.images_dir),
            "out_dir": str(out_dir),
            "limit": args.limit,
            "skip_ocr": args.skip_ocr,
            "split": args.split,
            "conditions": args.conditions,
            "semantic_model": args.semantic_model,
            "semantic_models": args.semantic_models,
            "include_cross_encoder": args.include_cross_encoder,
            "include_supervised": args.include_supervised,
        },
        "stages": [],
    }

    ocr_produced = False
    if args.skip_ocr:
        manifest["stages"].append({"stage": "1-ocr", "status": "skipped", "reason": "--skip-ocr"})
        manifest["stages"].append({"stage": "2-ocr-eval", "status": "skipped", "reason": "--skip-ocr"})
    else:
        ocr_kwargs: dict[str, Any] = {
            "annotations_path": args.annotations,
            "images_dir": args.images_dir,
            "out_path": ocr_out,
            "engines": args.engines,
            "limit": args.limit,
        }
        if args.conditions is not None:
            ocr_kwargs["conditions"] = tuple(args.conditions)
        ocr_stage = _stage("1-ocr", lambda: run_ocr(**ocr_kwargs))
        manifest["stages"].append(ocr_stage)
        # Only evaluate and feed downstream the file Track 1 wrote in *this* run.
        if ocr_stage["status"] == "ok" and ocr_out.is_file():
            ocr_produced = True
            manifest["stages"].append(
                _stage(
                    "2-ocr-eval",
                    lambda: evaluate_ocr(
                        ocr_path=ocr_out,
                        annotations_path=args.annotations,
                        out_dir=out_dir,
                        make_figures=not args.no_figures,
                    ),
                )
            )
        else:
            manifest["stages"].append(
                {
                    "stage": "2-ocr-eval",
                    "status": "skipped",
                    "reason": "Track 1 did not produce ocr_outputs.csv in this run",
                }
            )

    grading_stage = _stage(
        "3-exam-grader",
        lambda: run_grader(
            rubrics_path=args.rubrics,
            annotations_path=args.annotations,
            ocr_path=ocr_out if ocr_produced else None,
            out_path=predictions_out,
            semantic_model=args.semantic_model,
            semantic_models=args.semantic_models,
            include_cross_encoder=args.include_cross_encoder,
            include_supervised=args.include_supervised,
        ),
    )
    manifest["stages"].append(grading_stage)
    # As above: only score predictions written by this run.
    if grading_stage["status"] == "ok" and predictions_out.is_file():
        manifest["stages"].append(
            _stage(
                "4-grader-eval",
                lambda: evaluate_grader(
                    predictions_path=predictions_out,
                    annotations_path=args.annotations,
                    rubrics_path=args.rubrics,
                    out_dir=out_dir,
                    split=None if str(args.split).lower() == "all" else args.split,
                    make_figures=not args.no_figures,
                ),
            )
        )
    else:
        manifest["stages"].append(
            {
                "stage": "4-grader-eval",
                "status": "skipped",
                "reason": "Track 3 did not produce ai_predictions.csv in this run",
            }
        )

    manifest["overall_status"] = (
        "ok" if all(stage["status"] in ("ok", "skipped") for stage in manifest["stages"]) else "degraded"
    )
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Overall: {manifest['overall_status']} — manifest at {out_dir / 'run_manifest.json'}")
    return 0 if manifest["overall_status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
