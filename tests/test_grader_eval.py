"""Track 4 tests: exact metrics, agreement, propagation, end-to-end run."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.common.config import ANNOTATIONS_PATH, FIXTURES_DIR
from src.grader_eval.agreement import concept_agreement, score_agreement
from src.grader_eval.error_propagation import negation_impact, propagate, propagation_by_category
from src.grader_eval.run_grader_eval import evaluate_grader
from src.grader_eval.scoring_metrics import concept_metrics, decile_reliability, score_metrics, summarise_groups

RUBRICS = {
    "Q01": {
        "question_id": "Q01",
        "subject": "OS",
        "question_text": "Explain paging.",
        "max_marks": 5.0,
        "model_answer": "Page tables map virtual addresses to physical frames.",
        "rubric_concepts": [
            {"concept_id": "Q01_C1", "description": "maps addresses", "weight": 0.5},
            {"concept_id": "Q01_C2", "description": "page fault loads page", "weight": 0.5},
        ],
    }
}

ANNOTATIONS = [
    {
        "sample_id": "S1",
        "question_id": "Q01",
        "split": "test",
        "image_path": "S1.png",
        "answer_category": "correct_literal",
        "gt_text": "Page tables map virtual addresses to physical frames.",
        "human_score_1": 5.0,
        "human_score_2": 5.0,
        "human_score_norm": 1.0,
        "concept_labels": {"Q01_C1": 1, "Q01_C2": 1},
    },
    {
        "sample_id": "S2",
        "question_id": "Q01",
        "split": "test",
        "image_path": "S2.png",
        "answer_category": "incorrect_negated",
        "gt_text": "Page tables do not map virtual addresses to physical frames.",
        "human_score_1": 0.0,
        "human_score_2": 0.5,
        "human_score_norm": 0.05,
        "concept_labels": {"Q01_C1": 0, "Q01_C2": 0},
    },
]


class TestScoringMetrics(unittest.TestCase):
    def test_mae_rmse_exact(self) -> None:
        metrics = score_metrics([0.0, 1.0, 0.5], [1.0, 1.0, 0.0])
        self.assertAlmostEqual(metrics["mae"], 0.5)
        self.assertAlmostEqual(metrics["rmse"], math.sqrt(1.25 / 3))
        self.assertAlmostEqual(metrics["bias"], 0.5 - 2 / 3)

    def test_perfect_prediction(self) -> None:
        metrics = score_metrics([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["within_0_10"], 1.0)
        self.assertAlmostEqual(metrics["spearman_rho"], 1.0)

    def test_small_n_correlations_are_empty(self) -> None:
        metrics = score_metrics([0.1, 0.9], [0.1, 0.9])
        self.assertNotEqual(metrics["spearman_rho"], metrics["spearman_rho"])  # NaN

    def test_concept_prf_exact(self) -> None:
        metrics = concept_metrics(
            [{"C1": 1, "C2": 0, "C3_ZERO": 0}],
            [{"C1": 1, "C2": 1, "C3_ZERO": 0}],
        )
        self.assertEqual((metrics["tp"], metrics["fn"], metrics["fp"]), (1, 1, 0))
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        # Zero-support concept C3_ZERO must not dilute macro_f1 (average of 1.0 and 0.0 = 0.5).
        self.assertAlmostEqual(metrics["macro_f1"], 0.5)

    def test_decile_reliability_bins(self) -> None:
        bins = decile_reliability([0.1, 0.2, 0.8, 0.9], [0.1, 0.3, 0.7, 0.9], bins=2)
        self.assertEqual(len(bins), 2)
        self.assertTrue(all("bias" in row for row in bins))

    def test_summarise_groups_uses_concepts_only_for_rubric_scorers(self) -> None:
        rows = [
            {"sample_id": "S1", "scorer": "semantic_rubric_x", "norm_mode": "meaning_preserving", "text_source": "gt_text", "pred_score_norm": 0.9, "pred_concepts": {"Q01_C1": 1}, "gold_concepts": {"Q01_C1": 1, "Q01_C2": 0}},
            {"sample_id": "S2", "scorer": "semantic_rubric_x", "norm_mode": "meaning_preserving", "text_source": "gt_text", "pred_score_norm": 0.1, "pred_concepts": {"Q01_C1": 0}, "gold_concepts": {"Q01_C1": 0, "Q01_C2": 0}},
            {"sample_id": "S1", "scorer": "lexical_tfidf_word", "norm_mode": "meaning_preserving", "text_source": "gt_text", "pred_score_norm": 0.5, "pred_concepts": {}, "gold_concepts": {"Q01_C1": 1, "Q01_C2": 0}},
        ]
        summary = summarise_groups(rows, {"S1": 1.0, "S2": 0.0})
        rubric = next(row for row in summary if row["scorer"] == "semantic_rubric_x")
        lexical = next(row for row in summary if row["scorer"] == "lexical_tfidf_word")
        self.assertAlmostEqual(float(rubric["concept_f1"]), 1.0)
        # Two gold concepts x two samples = four (sample, concept) pairs.
        self.assertEqual(rubric["concept_pairs"], 4)
        self.assertEqual(lexical["concept_f1"], "")


class TestAgreement(unittest.TestCase):
    def test_perfect_agreement(self) -> None:
        agreement = score_agreement(ANNOTATIONS[:1], RUBRICS)
        self.assertAlmostEqual(agreement["overall"]["mae_norm"], 0.0)
        self.assertAlmostEqual(agreement["overall"]["exact_agreement_rate"], 1.0)

    def test_disagreement_is_measured(self) -> None:
        agreement = score_agreement(ANNOTATIONS, RUBRICS)
        self.assertAlmostEqual(agreement["overall"]["mae_norm"], 0.05)
        self.assertEqual(len(agreement["per_question"]), 1)

    def test_concept_agreement_reports_unavailable_instead_of_inventing_kappa(self) -> None:
        payload = concept_agreement(ANNOTATIONS)
        self.assertEqual(payload["status"], "unavailable")
        for row in payload["concepts"]:
            self.assertEqual(row["cohens_kappa"], "")
            self.assertIn("unavailable", row["status"])


class TestErrorPropagation(unittest.TestCase):
    def _rows(self) -> list[dict]:
        return [
            {"sample_id": "S1", "scorer": "semantic_rubric_x", "norm_mode": "meaning_preserving", "text_source": "gt_text", "pred_score_norm": 0.9, "pred_concepts": {"Q01_C1": 1, "Q01_C2": 0}, "gold_concepts": {"Q01_C1": 1, "Q01_C2": 0}},
            {"sample_id": "S2", "scorer": "semantic_rubric_x", "norm_mode": "meaning_preserving", "text_source": "gt_text", "pred_score_norm": 0.0, "pred_concepts": {"Q01_C1": 0, "Q01_C2": 0}, "gold_concepts": {"Q01_C1": 0, "Q01_C2": 0}},
            {"sample_id": "S1", "scorer": "semantic_rubric_x", "norm_mode": "meaning_preserving", "text_source": "ocr_prep_tesseract", "pred_score_norm": 0.5, "pred_concepts": {"Q01_C1": 0, "Q01_C2": 0}, "gold_concepts": {"Q01_C1": 1, "Q01_C2": 0}},
            {"sample_id": "S2", "scorer": "semantic_rubric_x", "norm_mode": "meaning_preserving", "text_source": "ocr_prep_tesseract", "pred_score_norm": 0.5, "pred_concepts": {"Q01_C1": 1, "Q01_C2": 0}, "gold_concepts": {"Q01_C1": 0, "Q01_C2": 0}},
        ]

    def test_delta_mae_is_exact(self) -> None:
        table, tests = propagate(self._rows(), {"S1": 1.0, "S2": 0.0}, {"S1": "correct_literal", "S2": "incorrect_negated"})
        self.assertEqual(len(table), 1)
        row = table[0]
        self.assertAlmostEqual(row["mae_gt_text"], 0.05)
        self.assertAlmostEqual(row["mae_condition"], 0.5)
        self.assertAlmostEqual(float(row["delta_mae"]), 0.45)
        self.assertEqual(len(tests), 1)
        self.assertEqual(tests[0]["n_pairs"], 2)
        self.assertIn("p_value_holm", tests[0])

    def test_concept_recall_delta(self) -> None:
        table, _ = propagate(self._rows(), {"S1": 1.0, "S2": 0.0})
        row = table[0]
        self.assertAlmostEqual(row["concept_recall_gt"], 1.0)
        self.assertAlmostEqual(row["concept_recall_condition"], 0.0)
        self.assertAlmostEqual(row["concept_recall_delta"], -1.0)

    def test_category_stratification(self) -> None:
        rows = propagation_by_category(
            self._rows(), {"S1": 1.0, "S2": 0.0}, {"S1": "correct_literal", "S2": "incorrect_negated"}
        )
        self.assertEqual(len(rows), 2)
        negated = next(row for row in rows if row["answer_category"] == "incorrect_negated")
        self.assertAlmostEqual(negated["delta_mae"], 0.5)

    def test_negation_bias(self) -> None:
        rows = negation_impact(self._rows(), {"S1": 1.0, "S2": 0.0}, {"S1": "correct_literal", "S2": "incorrect_negated"})
        self.assertTrue(rows)
        ocr_row = next(row for row in rows if row["text_source"] == "ocr_prep_tesseract")
        # OCR-damaged text pushed the negated answer up by +0.50; verified text did not.
        self.assertAlmostEqual(ocr_row["signed_bias"], 0.50)


class TestEvaluateGraderEndToEnd(unittest.TestCase):
    def test_runs_on_mock_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tables = evaluate_grader(
                predictions_path=FIXTURES_DIR / "mock_ai_predictions.csv",
                annotations_path=ANNOTATIONS_PATH,
                out_dir=Path(tmp),
                split="test",
                make_figures=False,
            )
            self.assertTrue(tables["summary"])
            for name in (
                "ai_eval_summary.csv",
                "ai_eval_by_category.csv",
                "ai_eval_concepts.csv",
                "human_agreement.csv",
                "human_concept_agreement.csv",
                "normalization_ablation.csv",
                "negation_impact.csv",
                "error_propagation.csv",
                "significance_tests.csv",
                "ai_eval_metadata.json",
            ):
                self.assertTrue((Path(tmp) / name).is_file(), name)

            propagation = tables["propagation"]
            self.assertTrue(propagation)
            self.assertTrue(any(row["engine"] == "tesseract" for row in propagation))

    def test_error_propagation_splits_prep_gray_and_separates_holm_families(self) -> None:
        rows = [
            {"sample_id": "S1", "scorer": "s", "norm_mode": "meaning_preserving", "text_source": "gt_text", "pred_score_norm": 1.0, "pred_concepts": {}, "gold_concepts": {}},
            {"sample_id": "S1", "scorer": "s", "norm_mode": "meaning_preserving", "text_source": "ocr_prep_gray_rapidocr", "pred_score_norm": 0.8, "pred_concepts": {}, "gold_concepts": {}},
            {"sample_id": "S1", "scorer": "s", "norm_mode": "naive", "text_source": "gt_text", "pred_score_norm": 1.0, "pred_concepts": {}, "gold_concepts": {}},
            {"sample_id": "S1", "scorer": "s", "norm_mode": "naive", "text_source": "ocr_prep_binary_rapidocr", "pred_score_norm": 0.5, "pred_concepts": {}, "gold_concepts": {}},
        ]
        table, tests = propagate(rows, {"S1": 1.0})
        self.assertEqual({(r["condition"], r["engine"]) for r in table}, {("prep_gray", "rapidocr"), ("prep_binary", "rapidocr")})
        families = {r["family"]: r for r in tests}
        self.assertIn("primary", families)
        self.assertIn("exploratory", families)
        # Independently adjusted within each family (1 test each -> p_holm == p_value).
        self.assertAlmostEqual(families["primary"]["p_value_holm"], families["primary"]["p_value"])

    def test_zero_track_cross_imports_and_no_synthetic_leakage(self) -> None:
        import ast
        import csv

        tracks = ("ocr", "ocr_eval", "exam_grader", "grader_eval")
        src_root = Path(__file__).resolve().parents[1] / "src"
        for track in tracks:
            others = set(tracks) - {track}
            for py_file in (src_root / track).glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    mod = ""
                    if isinstance(node, ast.ImportFrom) and node.module:
                        mod = node.module
                    elif isinstance(node, ast.Import):
                        mod = node.names[0].name
                    for other in others:
                        self.assertFalse(
                            mod.startswith(f"src.{other}"),
                            f"Cross-track import {mod!r} forbidden in {py_file}",
                        )

        synth_csv = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "annotations.csv"
        if synth_csv.is_file():
            with synth_csv.open(encoding="utf-8", newline="") as handle:
                synth_rows = list(csv.DictReader(handle))
            dev_t = {r["gt_text"] for r in synth_rows if r["split"] == "dev"}
            test_t = {r["gt_text"] for r in synth_rows if r["split"] == "test"}
            self.assertEqual(dev_t & test_t, set())

    def test_skip_ocr_ignores_preexisting_ocr_file(self) -> None:
        from unittest import mock
        from experiments import run_all

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Pre-populate a stale ocr_outputs.csv in out_dir.
            (tmp_path / "ocr_outputs.csv").write_text(
                "sample_id,engine,image_condition,recognized_text,latency_ms\nQ01_S001,tesseract,raw,stale,1.0\n",
                encoding="utf-8",
            )
            with mock.patch("experiments.run_all.run_grader", return_value=[]) as mock_grader:
                run_all.main(["--skip-ocr", "--out-dir", str(tmp_path), "--no-figures"])
                self.assertIsNone(mock_grader.call_args.kwargs["ocr_path"])

    def test_rejects_empty_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                evaluate_grader(
                    predictions_path=FIXTURES_DIR / "mock_ai_predictions.csv",
                    annotations_path=ANNOTATIONS_PATH,
                    out_dir=Path(tmp),
                    split="does-not-exist",
                    make_figures=False,
                )


if __name__ == "__main__":
    unittest.main()
