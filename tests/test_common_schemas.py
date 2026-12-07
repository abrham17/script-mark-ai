"""Unit tests for shared configuration and JSON/CSV contract validators."""

from pathlib import Path
import tempfile
import unittest

from src.common.config import (
    ANNOTATIONS_PATH,
    FIXTURES_DIR,
    OCR_OUTPUTS_COLUMNS,
    QUESTIONS_RUBRICS_PATH,
)
from src.common.io_schemas import (
    SchemaValidationError,
    load_and_validate_ai_predictions,
    load_and_validate_annotations,
    load_and_validate_ocr_outputs,
    load_and_validate_questions_rubrics,
    write_csv_contract,
)


class TestCommonSchemas(unittest.TestCase):
    """Validate starter data files, mock contract fixtures, and error checks."""

    def test_starter_data_and_mock_fixtures_validate(self) -> None:
        rubrics = load_and_validate_questions_rubrics(QUESTIONS_RUBRICS_PATH)
        self.assertEqual(set(rubrics.keys()), {"Q01", "Q02"})

        annotations = load_and_validate_annotations(
            ANNOTATIONS_PATH, rubrics_by_id=rubrics, check_images=False
        )
        self.assertEqual(len(annotations), 6)
        sample_ids = {row["sample_id"] for row in annotations}

        ocr_rows = load_and_validate_ocr_outputs(
            FIXTURES_DIR / "mock_ocr_outputs.csv", valid_sample_ids=sample_ids
        )
        self.assertEqual(len(ocr_rows), 10)

        pred_rows = load_and_validate_ai_predictions(
            FIXTURES_DIR / "mock_ai_predictions.csv",
            valid_sample_ids=sample_ids,
            rubrics_by_id=rubrics,
        )
        self.assertEqual(len(pred_rows), 9)

    def test_write_csv_contract_roundtrip(self) -> None:
        sample_rows = [
            {
                "sample_id": "Q01_S001",
                "engine": "tesseract",
                "image_condition": "raw",
                "recognized_text": "",
                "latency_ms": 12.3,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "ocr_outputs.csv"
            write_csv_contract(out_path, sample_rows, OCR_OUTPUTS_COLUMNS)
            loaded = load_and_validate_ocr_outputs(out_path, valid_sample_ids={"Q01_S001"})
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["recognized_text"], "")

    def test_rejects_bad_rubric_weight_sum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_rubrics = Path(tmp_dir) / "bad.json"
            bad_rubrics.write_text(
                '[{"question_id": "Q9", "subject": "CS", "question_text": "?", '
                '"max_marks": 5, "model_answer": "Ans", "rubric_concepts": ['
                '{"concept_id": "Q9_C1", "description": "C1", "weight": 0.5}]}]',
                encoding="utf-8",
            )
            with self.assertRaises(SchemaValidationError):
                load_and_validate_questions_rubrics(bad_rubrics)


if __name__ == "__main__":
    unittest.main()
