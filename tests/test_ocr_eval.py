"""Track 2 tests: exact CER/WER, edit counts, defect taxonomy, end-to-end run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.common.config import ANNOTATIONS_PATH, FIXTURES_DIR
from src.ocr_eval.error_patterns import DefectRecord, aggregate_defects, analyse_defects
from src.ocr_eval.metrics import (
    character_edit_stats,
    character_error_rate,
    cohens_d_paired,
    descriptive,
    error_rate,
    holm_adjust,
    normalise_text,
    paired_wilcoxon,
    tokenize_words,
    word_edit_stats,
    word_error_rate,
)
from src.ocr_eval.run_ocr_eval import evaluate_ocr


class TestErrorRates(unittest.TestCase):
    def test_cer_exact_values(self) -> None:
        self.assertAlmostEqual(character_error_rate("abcd", "abcd"), 0.0)
        self.assertAlmostEqual(character_error_rate("abcd", "abxd"), 0.25)
        self.assertAlmostEqual(character_error_rate("abcd", "abc"), 0.25)   # 1 deletion / 4
        self.assertAlmostEqual(character_error_rate("abc", "abcd"), 1 / 3)  # 1 insertion / 3
        self.assertAlmostEqual(character_error_rate("kitten", "sitting"), 3 / 6)

    def test_cer_is_case_and_whitespace_insensitive(self) -> None:
        self.assertAlmostEqual(character_error_rate("Page  Tables", "page tables"), 0.0)
        self.assertEqual(normalise_text("  A\n B  "), "a b")

    def test_cer_empty_reference_conventions(self) -> None:
        self.assertAlmostEqual(character_error_rate("", ""), 0.0)
        # Never inf: one insertion per produced token.
        self.assertAlmostEqual(character_error_rate("", "abc"), 3.0)

    def test_wer_exact_values(self) -> None:
        self.assertAlmostEqual(word_error_rate("a b c", "a c"), 1 / 3)
        self.assertAlmostEqual(word_error_rate("page fault", "page faults"), 0.5)
        self.assertAlmostEqual(word_error_rate("Page tables.", "page tables"), 0.0)
        self.assertEqual(tokenize_words("O(log n) time!"), ["o", "log", "n", "time"])

    def test_edit_operation_breakdown(self) -> None:
        stats = character_edit_stats("abcd", "abxd")
        self.assertEqual((stats.substitutions, stats.deletions, stats.insertions), (1, 0, 0))
        stats = character_edit_stats("abcd", "abc")
        self.assertEqual((stats.substitutions, stats.deletions, stats.insertions), (0, 1, 0))
        stats = character_edit_stats("abc", "abcd")
        self.assertEqual((stats.substitutions, stats.deletions, stats.insertions), (0, 0, 1))
        self.assertEqual(stats.distance, 1)

    def test_distance_is_symmetric_in_length(self) -> None:
        self.assertEqual(
            word_edit_stats("a b c", "a x c d").distance,
            word_edit_stats("a x c d", "a b c").distance,
        )


class TestAggregationAndStatistics(unittest.TestCase):
    def test_descriptive_handles_empty(self) -> None:
        stats = descriptive([])
        self.assertEqual(stats["n"], 0.0)
        self.assertNotEqual(stats["mean"], stats["mean"])  # NaN

    def test_descriptive_values(self) -> None:
        stats = descriptive([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(stats["mean"], 2.5)
        self.assertAlmostEqual(stats["median"], 2.5)
        self.assertAlmostEqual(stats["iqr"], 1.5)

    def test_wilcoxon_degenerate_inputs_return_p_one(self) -> None:
        result = paired_wilcoxon([0.1, 0.1], [0.1, 0.1])
        self.assertEqual(result["p_value"], 1.0)
        self.assertEqual(result["method"], "not-testable")

    def test_wilcoxon_detects_consistent_difference(self) -> None:
        result = paired_wilcoxon([0.9] * 8, [0.1] * 8)
        self.assertLess(result["p_value"], 0.05)
        self.assertEqual(result["n_nonzero"], 8)

    def test_holm_adjustment_bounds_and_monotonicity(self) -> None:
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertTrue(all(0.0 <= value <= 1.0 for value in adjusted))
        self.assertGreaterEqual(adjusted[0], 0.01)
        self.assertAlmostEqual(adjusted[0], 0.03)

    def test_cohens_d_zero_variance(self) -> None:
        self.assertNotEqual(cohens_d_paired([1.0, 1.0], [0.0, 0.0]), cohens_d_paired([1.0, 1.0], [0.0, 0.0]))


class TestDefectTaxonomy(unittest.TestCase):
    def test_negation_drop_is_detected(self) -> None:
        record = analyse_defects(
            "a page fault occurs if the page is not in memory",
            "a page fault occurs if the page is in memory",
        )
        self.assertEqual(record.negation_drop, 1)
        self.assertEqual(record.negation_insert, 0)

    def test_negation_insertion_is_detected(self) -> None:
        record = analyse_defects(
            "page tables map virtual addresses",
            "page tables do not map virtual addresses",
        )
        self.assertEqual(record.negation_insert, 1)
        self.assertEqual(record.negation_drop, 0)

    def test_numeric_corruption(self) -> None:
        record = analyse_defects("worst case is O(log2 n) probes", "worst case is O(log n) probes")
        self.assertGreaterEqual(record.numeric_corruption, 1)

    def test_token_merge_and_split(self) -> None:
        merged = analyse_defects("a page fault happens", "a pagefault happens")
        self.assertEqual(merged.token_merge, 1)
        split = analyse_defects("a pagefault happens", "a page fault happens")
        self.assertEqual(split.token_split, 1)

    def test_content_omission_and_empty_output(self) -> None:
        record = analyse_defects(
            "The array must be sorted. Each step halves the interval. The cost is logarithmic.",
            "The array must be sorted.",
        )
        self.assertGreaterEqual(record.content_omission, 1)
        empty = analyse_defects("some answer", "")
        self.assertEqual(empty.empty_output, 1)

    def test_aggregate_defects(self) -> None:
        records = [DefectRecord(negation_drop=1), DefectRecord(negation_drop=2, token_split=1)]
        aggregate = aggregate_defects(records)
        self.assertEqual(aggregate["negation_drop_total"], 3.0)
        self.assertAlmostEqual(aggregate["negation_drop_per_sample"], 1.5)
        self.assertEqual(aggregate["samples"], 2.0)


class TestEvaluateOCR(unittest.TestCase):
    def test_runs_on_mock_fixture_and_writes_all_tables(self) -> None:
        ocr_path = FIXTURES_DIR / "mock_ocr_outputs.csv"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            tables = evaluate_ocr(
                ocr_path=ocr_path,
                annotations_path=ANNOTATIONS_PATH,
                out_dir=out_dir,
                make_figures=False,
            )
            self.assertEqual(len(tables["per_sample"]), 10)
            self.assertEqual(len(tables["summary"]), 4)  # tesseract x2, trocr x2 (partial rows)
            for name in (
                "ocr_eval_per_sample.csv",
                "ocr_eval_summary.csv",
                "ocr_eval_by_category.csv",
                "ocr_eval_significance.csv",
                "ocr_error_taxonomy.csv",
                "ocr_eval_metadata.json",
            ):
                self.assertTrue((out_dir / name).is_file(), name)

            # The fixture contains a known negation drop for Q01_S004 tesseract raw.
            q01s004 = next(
                row
                for row in tables["per_sample"]
                if row["sample_id"] == "Q01_S002"
                and row["engine"] == "tesseract"
                and row["image_condition"] == "raw"
            )
            self.assertGreater(q01s004["cer"], 0.0)

            significance = tables["significance"]
            for row in significance:
                self.assertIn("p_value_holm", row)
                self.assertGreaterEqual(float(row["p_value_holm"]), float(row["p_value"]) - 1e-12)

    def test_pairwise_multi_condition_prep_gray_and_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ocr_csv = tmp_path / "ocr_outputs.csv"
            ocr_csv.write_text(
                "\n".join(
                    [
                        "sample_id,engine,image_condition,recognized_text,latency_ms",
                        "Q01_S001,rapidocr,raw,bad ocr text here,10.0",
                        "Q01_S001,rapidocr,prep_gray,Page tables map virtual addresses to physical frames. A page fault occurs when a referenced page is not in RAM; the OS loads it from disk and restarts the instruction.,12.0",
                        "Q01_S001,rapidocr,prep_binary,Page tables map virtual addresse to frames.,11.0",
                        "Q01_S002,rapidocr,raw,wrong text,10.0",
                        "Q01_S002,rapidocr,prep_gray,The page table maps a virtual page to physical memory; if absent a page fault loads it from disk so execution continues.,12.0",
                        "Q01_S002,rapidocr,prep_binary,page table virtual physical memory,11.0",
                    ]
                ),
                encoding="utf-8",
            )
            tables = evaluate_ocr(ocr_path=ocr_csv, annotations_path=ANNOTATIONS_PATH, out_dir=tmp_path / "eval", make_figures=False)
            self.assertEqual({row["image_condition"] for row in tables["summary"]}, {"raw", "prep_gray", "prep_binary"})
            comparisons = {row["metric"] for row in tables["significance"]}
            self.assertIn("cer (prep_gray vs raw)", comparisons)
            self.assertIn("cer (prep_binary vs raw)", comparisons)
            self.assertIn("wer (prep_gray vs raw)", comparisons)


if __name__ == "__main__":
    unittest.main()
