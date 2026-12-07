"""Track 1 tests: preprocessing determinism, engine adapters, CLI contract."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src.common.io_schemas import load_and_validate_ocr_outputs
from src.ocr import engines as engines_module
from src.ocr.engines import (
    BaseOCRRunner,
    ENGINE_CLASSES,
    EngineUnavailableError,
    available_engines,
    build_engine,
    clear_engine_cache,
    engine_report,
    resolve_requested_engines,
)
from src.ocr.preprocess import (
    PreprocessResult,
    binarize,
    content_hash,
    estimate_skew_angle,
    preprocess_array,
    preprocess_image,
    segment_lines,
)


def make_page(lines: int = 3, width: int = 640, height: int = 320) -> np.ndarray:
    """White page with evenly spaced dark bars standing in for text lines."""
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    step = height // (lines + 1)
    for index in range(lines):
        y = step * (index + 1)
        cv2.rectangle(page, (40, y - 6), (width - 40, y + 6), (20, 20, 20), -1)
    return page


def save_png(directory: Path, name: str, image: np.ndarray) -> Path:
    path = directory / name
    cv2.imwrite(str(path), image)
    return path


class FakeRunner(BaseOCRRunner):
    """Deterministic stand-in so the CLI can be tested without any model."""

    name = "fake"
    line_level = False

    @classmethod
    def is_available(cls) -> bool:
        return True

    def _load(self) -> None:
        return None

    def _recognize_page(self, image_bgr: np.ndarray) -> str:
        return "fake recognised line"


class TestPreprocessing(unittest.TestCase):
    def test_output_contract_types_and_shapes(self) -> None:
        page = make_page()
        result = preprocess_array(page)
        self.assertIsInstance(result, PreprocessResult)
        self.assertEqual(result.image.ndim, 3)
        self.assertEqual(result.image.shape[2], 3)
        self.assertEqual(result.image.dtype, np.uint8)
        self.assertEqual(result.binary.ndim, 2)
        self.assertEqual(result.binary.dtype, np.uint8)
        # Output must be a white page with dark ink (engines expect this).
        self.assertGreater(float(np.mean(result.image >= 200)), 0.5)

    def test_crop_removes_border_margin(self) -> None:
        page = np.full((300, 500, 3), 255, dtype=np.uint8)
        cv2.rectangle(page, (120, 100), (380, 140), (10, 10, 10), -1)
        result = preprocess_array(page)
        x, y, w, h = result.crop_bbox
        self.assertLess(w, 500)
        self.assertLess(h, 300)
        self.assertGreaterEqual(w, 260)

    def test_deskew_recovers_known_rotation(self) -> None:
        page = make_page(lines=6)
        gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        ink = (gray < 128).astype(np.uint8) * 255
        matrix = cv2.getRotationMatrix2D((page.shape[1] / 2, page.shape[0] / 2), -6.0, 1.0)
        tilted = cv2.warpAffine(ink, matrix, (page.shape[1], page.shape[0]), borderValue=0)
        binary = 255 - tilted  # engines/deskew expect dark text on white
        angle = estimate_skew_angle(binary)
        self.assertAlmostEqual(angle, 6.0, delta=1.25)

    def test_deskew_noop_on_straight_page(self) -> None:
        page = make_page(lines=4)
        result = preprocess_array(page)
        self.assertLess(abs(result.deskew_angle), 1.0)

    def test_line_segmentation_counts_lines(self) -> None:
        page = make_page(lines=3)
        result = preprocess_array(page)
        self.assertEqual(len(result.line_images), 3)
        for line in result.line_images:
            self.assertEqual(line.ndim, 2)
            self.assertGreater(line.shape[0], 5)

    def test_binarize_handles_blank_page(self) -> None:
        blank = np.full((80, 120), 255, dtype=np.uint8)
        binary = binarize(blank)
        self.assertEqual(binary.shape, blank.shape)
        self.assertGreater(float(np.mean(binary)), 200.0)

    def test_content_hash_is_deterministic(self) -> None:
        image = make_page()
        self.assertEqual(content_hash(image), content_hash(image.copy()))
        self.assertNotEqual(content_hash(image), content_hash(make_page(lines=2)))

    def test_preprocess_image_reads_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = save_png(Path(tmp), "page.png", make_page())
            result = preprocess_image(path)
            self.assertEqual(result.binary.ndim, 2)
            with self.assertRaises(FileNotFoundError):
                preprocess_image(Path(tmp) / "missing.png")


class TestEngineRegistry(unittest.TestCase):
    def tearDown(self) -> None:
        clear_engine_cache()

    def test_registry_lists_five_engines_with_reasons(self) -> None:
        report = engine_report()
        self.assertEqual(
            {row["engine"] for row in report},
            {"tesseract", "rapidocr", "easyocr", "paddleocr", "trocr_handwritten"},
        )
        for row in report:
            self.assertIsInstance(row["available"], bool)
            self.assertTrue(row["reason"])
        self.assertEqual(
            available_engines(),
            [row["engine"] for row in report if row["available"]],
        )

    def test_unknown_engine_is_rejected(self) -> None:
        with self.assertRaises(EngineUnavailableError):
            build_engine("does_not_exist")
        with self.assertRaises(EngineUnavailableError):
            resolve_requested_engines(["does_not_exist"])

    def test_unavailable_engine_raises_instead_of_silently_skipping(self) -> None:
        class MissingRunner(BaseOCRRunner):
            name = "missing"
            line_level = False

            @classmethod
            def is_available(cls) -> bool:
                return False

            def _load(self) -> None:
                return None

            def _recognize_page(self, image_bgr: np.ndarray) -> str:
                return ""

        with mock.patch.dict(ENGINE_CLASSES, {"missing": MissingRunner}):
            with self.assertRaises(EngineUnavailableError) as context:
                resolve_requested_engines(["missing"])
            self.assertIn("missing", str(context.exception))


class TestRunOCRContract(unittest.TestCase):
    def tearDown(self) -> None:
        clear_engine_cache()

    def test_cli_writes_valid_contract_with_injected_engine(self) -> None:
        from src.ocr.run_ocr import run_ocr

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "images"
            images_dir.mkdir()
            # Sample ids from the shipped annotations that belong to Q01.
            for sample_id in ("Q01_S001", "Q01_S002"):
                save_png(images_dir, f"{sample_id}.png", make_page())

            out_path = tmp_path / "ocr_outputs.csv"
            # Inject the fake engine so the test never needs a model download.
            with mock.patch.dict(ENGINE_CLASSES, {"fake": FakeRunner}):
                rows = run_ocr(
                    images_dir=images_dir,
                    out_path=out_path,
                    engines=["fake"],
                    limit=2,
                )

            self.assertEqual(len(rows), 4)  # 2 samples x 2 conditions
            self.assertEqual({row["recognized_text"] for row in rows}, {"fake recognised line"})
            loaded = load_and_validate_ocr_outputs(
                out_path, valid_sample_ids={"Q01_S001", "Q01_S002"}
            )
            self.assertEqual(len(loaded), 4)
            self.assertEqual(
                {(row["sample_id"], row["image_condition"]) for row in loaded},
                {
                    ("Q01_S001", "raw"),
                    ("Q01_S001", "preprocessed"),
                    ("Q01_S002", "raw"),
                    ("Q01_S002", "preprocessed"),
                },
            )
            manifest = json.loads((tmp_path / "ocr_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["engines"], ["fake"])
            self.assertEqual(manifest["rows"], 4)
            self.assertIn("output_sha256", manifest)

    def test_prep_gray_and_binary_conditions_and_engines_registered(self) -> None:
        from src.ocr.engines import RapidOCRRunner, TrOCRRunner
        from src.ocr.preprocess import preprocess_image
        from src.ocr.run_ocr import run_ocr

        self.assertIn("rapidocr", ENGINE_CLASSES)
        self.assertEqual(TrOCRRunner.MODEL_ID, "microsoft/trocr-small-handwritten")
        self.assertTrue(callable(RapidOCRRunner.is_available))

        page = make_page()
        prep = preprocess_array(page)
        self.assertEqual(prep.gray_image.ndim, 3)
        self.assertEqual(prep.binary.ndim, 2)
        self.assertGreaterEqual(len(prep.gray_line_images), 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            images_dir = tmp_path / "images"
            images_dir.mkdir()
            for sample_id in ("Q01_S001", "Q01_S002"):
                save_png(images_dir, f"{sample_id}.png", make_page())
            out_path = tmp_path / "ocr_outputs.csv"
            with mock.patch.dict(ENGINE_CLASSES, {"fake": FakeRunner}):
                rows = run_ocr(
                    images_dir=images_dir,
                    out_path=out_path,
                    engines=["fake"],
                    conditions=("raw", "prep_gray", "prep_binary"),
                    limit=2,
                )
            self.assertEqual(len(rows), 6)
            self.assertEqual({row["image_condition"] for row in rows}, {"raw", "prep_gray", "prep_binary"})

    def test_missing_image_is_a_hard_error_by_default(self) -> None:
        from src.ocr.run_ocr import run_ocr
        from src.common.io_schemas import SchemaValidationError

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(ENGINE_CLASSES, {"fake": FakeRunner}):
                with self.assertRaises(SchemaValidationError):
                    run_ocr(
                        images_dir=Path(tmp),
                        out_path=Path(tmp) / "out.csv",
                        engines=["fake"],
                        limit=1,
                    )


if __name__ == "__main__":
    unittest.main()
