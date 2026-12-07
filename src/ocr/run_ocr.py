"""Track 1 CLI: run every local OCR engine on raw and preprocessed images.

Usage
-----
    python -m src.ocr.run_ocr --annotations data/annotations.csv \
        --out results/ocr_outputs.csv

    python -m src.ocr.run_ocr --list-engines

Output contract (frozen in ``src/common/config.py``):
``sample_id, engine, image_condition, recognized_text, latency_ms``.

The command is deterministic in row order (sample -> engine -> condition) and
writes a machine-readable manifest next to the CSV so the technical report can
cite exactly which engines, versions and preprocessing parameters produced the
numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.common.config import (
    ANNOTATIONS_PATH,
    OCR_OUTPUTS_COLUMNS,
    OCR_OUTPUTS_PATH,
    RANDOM_SEED,
    RAW_IMAGES_DIR,
    RESULTS_DIR,
    VALID_IMAGE_CONDITIONS,
)
from src.common.io_schemas import (
    SchemaValidationError,
    load_and_validate_annotations,
    load_and_validate_questions_rubrics,
    write_csv_contract,
)

from .engines import (
    EngineRunError,
    EngineUnavailableError,
    build_engine,
    engine_report,
    resolve_requested_engines,
)
from .preprocess import PreprocessResult, load_image, preprocess_image, summarise_pipeline


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _versions() -> dict[str, str]:
    """Best-effort version pinning for the run manifest."""
    versions = {"python": platform.python_version()}
    for module_name in ("numpy", "cv2", "pytesseract", "easyocr", "paddleocr", "transformers", "torch"):
        try:
            module = __import__(module_name)
        except Exception:
            continue
        versions[module_name] = str(getattr(module, "__version__", "unknown"))
    return versions


def run_ocr(
    annotations_path: Path = ANNOTATIONS_PATH,
    images_dir: Path = RAW_IMAGES_DIR,
    out_path: Path = OCR_OUTPUTS_PATH,
    engines: list[str] | None = None,
    conditions: tuple[str, ...] = ("raw", "preprocessed"),
    limit: int | None = None,
    manifest_path: Path | None = None,
    skip_missing_images: bool = False,
) -> list[dict[str, object]]:
    """Execute Track 1 and return the rows that were written to disk."""
    for condition in conditions:
        if condition not in VALID_IMAGE_CONDITIONS:
            raise ValueError(f"invalid image_condition {condition!r}")

    rubrics = load_and_validate_questions_rubrics(annotations_path.parent / "questions_rubrics.json") if (annotations_path.parent / "questions_rubrics.json").is_file() else load_and_validate_questions_rubrics()
    annotations = load_and_validate_annotations(annotations_path, rubrics_by_id=rubrics)
    annotations = sorted(annotations, key=lambda row: row["sample_id"])
    if limit is not None:
        annotations = annotations[: max(0, limit)]

    resolved_engines = resolve_requested_engines(engines)
    if not resolved_engines:
        raise EngineUnavailableError(
            "no OCR engine is available: install pytesseract + the tesseract binary, "
            "rapidocr-onnxruntime, easyocr, paddleocr, or transformers (TrOCR)."
        )

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    missing_images: list[str] = []
    needs_prep = any(c != "raw" for c in conditions)

    for sample in annotations:
        image_path = images_dir / str(sample["image_path"])
        if not image_path.is_file():
            if skip_missing_images:
                missing_images.append(str(image_path))
                continue
            raise SchemaValidationError(
                f"image for sample {sample['sample_id']} not found: {image_path}"
            )

        raw_image = load_image(image_path) if "raw" in conditions else None
        preprocessed = preprocess_image(image_path) if needs_prep else None

        for engine_name in resolved_engines:
            runner = build_engine(engine_name)
            for condition in conditions:
                started_sample = {
                    "sample_id": sample["sample_id"],
                    "engine": engine_name,
                    "image_condition": condition,
                    "recognized_text": "",
                    "latency_ms": 0.0,
                }
                try:
                    if condition == "raw":
                        assert raw_image is not None
                        raw_page = PreprocessResult(
                            image=raw_image,
                            binary=raw_image[:, :, 0],
                            deskew_angle=0.0,
                            crop_bbox=(0, 0, raw_image.shape[1], raw_image.shape[0]),
                            line_images=(),
                            gray_image=raw_image,
                            gray_line_images=(),
                        )
                        result = runner.recognize(raw_page, condition="raw")
                    else:
                        assert preprocessed is not None
                        result = runner.recognize(preprocessed, condition=condition)
                except EngineRunError as exc:
                    failures.append(
                        {
                            "sample_id": str(sample["sample_id"]),
                            "engine": engine_name,
                            "image_condition": condition,
                            "error": str(exc),
                        }
                    )
                    started_sample["recognized_text"] = ""
                    rows.append(started_sample)
                    continue

                started_sample["recognized_text"] = result.text
                started_sample["latency_ms"] = round(result.latency_ms, 3)
                rows.append(started_sample)

    rows.sort(key=lambda row: (row["sample_id"], row["engine"], row["image_condition"]))
    write_csv_contract(out_path, rows, OCR_OUTPUTS_COLUMNS)

    manifest = {
        "track": "1-ocr",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": RANDOM_SEED,
        "annotations": str(annotations_path),
        "images_dir": str(images_dir),
        "n_samples": len({row["sample_id"] for row in rows}),
        "engines": resolved_engines,
        "conditions": list(conditions),
        "engine_availability": engine_report(),
        "preprocessing": summarise_pipeline(),
        "versions": _versions(),
        "rows": len(rows),
        "empty_outputs": sum(1 for row in rows if not str(row["recognized_text"]).strip()),
        "failures": failures,
        "missing_images": missing_images,
        "output": str(out_path),
        "output_sha256": _sha256_file(out_path),
    }
    manifest_target = manifest_path or (out_path.parent / "ocr_run_manifest.json")
    manifest_target.parent.mkdir(parents=True, exist_ok=True)
    manifest_target.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local OCR engines on the benchmark images.")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_PATH)
    parser.add_argument("--images-dir", type=Path, default=RAW_IMAGES_DIR)
    parser.add_argument("--out", type=Path, default=OCR_OUTPUTS_PATH)
    parser.add_argument(
        "--engines",
        nargs="*",
        default=None,
        help="Engine subset, e.g. --engines tesseract trocr_handwritten (default: all available)",
    )
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=["raw", "preprocessed"],
        choices=list(VALID_IMAGE_CONDITIONS),
    )
    parser.add_argument("--limit", type=int, default=None, help="Only the first N samples (sorted).")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--skip-missing-images",
        action="store_true",
        help="Skip samples whose image file is absent instead of failing.",
    )
    parser.add_argument("--list-engines", action="store_true", help="Print engine availability and exit.")
    args = parser.parse_args(argv)

    if args.list_engines:
        for row in engine_report():
            state = "OK" if row["available"] else "MISSING"
            print(f"{row['engine']:<20} {state:<8} {row['reason']}")
        return 0

    rows = run_ocr(
        annotations_path=args.annotations,
        images_dir=args.images_dir,
        out_path=args.out,
        engines=args.engines,
        conditions=tuple(args.conditions),
        limit=args.limit,
        manifest_path=args.manifest,
        skip_missing_images=args.skip_missing_images,
    )
    print(f"Wrote {len(rows)} OCR rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
