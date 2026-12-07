"""Track 3 tests: normalisation guarantees, bounded scoring, rubric determinism."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.common.config import ANNOTATIONS_PATH, DEFAULT_CONCEPT_THRESHOLD, QUESTIONS_RUBRICS_PATH
from src.common.io_schemas import load_and_validate_ai_predictions, load_and_validate_questions_rubrics
from src.exam_grader.lexical_scorer import LexicalScorer
from src.exam_grader.rubric_matcher import (
    ConceptObservation,
    RubricMatcher,
    calibrate_alpha,
    calibrate_threshold,
)
from src.exam_grader.run_grader import build_text_sources, run_grader
from src.exam_grader.semantic_scorer import CrossEncoderScorer, LsaBackend, SemanticScorer, short_model_id
from src.exam_grader.supervised_scorer import SupervisedRegressorScorer, build_feature_vector
from src.exam_grader.text_norm import (
    build_domain_vocabulary,
    implicit_inversion_cues,
    negations_in,
    repair_ocr_artifacts,
    split_clauses,
    standardize,
)

RUBRICS = load_and_validate_questions_rubrics(QUESTIONS_RUBRICS_PATH)
Q01 = RUBRICS["Q01"]


class TestNormalization(unittest.TestCase):
    def test_meaning_preserving_keeps_negation(self) -> None:
        text = "Page tables do not map virtual addresses to physical memory."
        output, report = standardize(text, mode="meaning_preserving")
        self.assertIn("not", output)
        self.assertEqual(report.negations_input, report.negations_output)
        self.assertTrue(report.negations_preserved)

    def test_naive_mode_drops_negation(self) -> None:
        text = "Page tables do not map virtual addresses to physical memory."
        output, report = standardize(text, mode="naive")
        self.assertNotIn("not", output.split())
        self.assertFalse(report.negations_preserved)

    def test_hyphenated_line_wrap_is_repaired(self) -> None:
        output, _ = standardize("A page-\nfault occurs", mode="meaning_preserving")
        self.assertIn("pagefault", output)

    def test_unicode_and_spacing_are_canonicalised(self) -> None:
        output, _ = standardize("\u201cO(log\u00a0n)\u201d  ,  ok", mode="meaning_preserving")
        # Case is preserved on purpose (the scorers lowercase); spacing is not.
        self.assertIn('"O(log n)"', output)
        self.assertNotIn("  ", output)

    def test_guarded_ocr_repair(self) -> None:
        vocabulary = build_domain_vocabulary(
            [Q01["model_answer"], *(c["description"] for c in Q01["rubric_concepts"])]
        )
        repaired, repairs = repair_ocr_artifacts("virtua1 fau1t in physica1 memory", vocabulary)
        self.assertIn("virtual", repaired)
        self.assertIn("fault", repaired)
        self.assertGreaterEqual(len(repairs), 2)
        # Without a vocabulary nothing is rewritten (no guessing).
        untouched, none_repaired = repair_ocr_artifacts("virtua1 fau1t", None)
        self.assertEqual(untouched, "virtua1 fau1t")
        self.assertEqual(none_repaired, ())

    def test_numbers_and_units_survive(self) -> None:
        output, _ = standardize("at most log2(n) probes, O(log n) time", mode="meaning_preserving")
        self.assertIn("log2(n)", output)

    def test_negations_in_detects_n_t(self) -> None:
        self.assertIn("n't", negations_in("binary search doesn't need sorting"))

    def test_split_clauses(self) -> None:
        clauses = split_clauses("Page tables map addresses. A page fault occurs, and the OS loads the page.")
        self.assertGreaterEqual(len(clauses), 2)
        self.assertEqual(split_clauses(""), [])

    def test_unknown_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            standardize("text", mode="whitespace")

    def test_html_br_strips_cleanly_and_implicit_inversions_detected(self) -> None:
        output, _ = standardize("line one<br>page-<br/>fault<br />end", mode="meaning_preserving")
        self.assertEqual(output, "line one pagefault end")
        self.assertIn("already in ram", implicit_inversion_cues("The page is already in RAM."))
        self.assertIn("fails to", implicit_inversion_cues("The algorithm fails to sort."))

    def test_jaccard_and_short_ids_and_supervised_scorer(self) -> None:
        jaccard = LexicalScorer(mode="jaccard").fit(["a b c", "b c d"])
        self.assertEqual(jaccard.scorer_id, "lexical_jaccard")
        self.assertAlmostEqual(jaccard.similarity("a b c", "b c d").similarity, 0.5)
        self.assertEqual(short_model_id("sentence-transformers/all-MiniLM-L12-v2"), "minilm_l12")
        self.assertEqual(short_model_id("cross-encoder/stsb-TinyBERT-L-4"), "stsb_tinybert")
        self.assertTrue(callable(CrossEncoderScorer.is_available))

        vec_hi = build_feature_vector(
            lexical_word=0.9, lexical_char=0.9, lexical_jaccard=0.8,
            semantic_primary=0.9, rubric_coverage=1.0, negation_conflict=0.0,
            student_text="a b c d", reference_text="a b c d",
        )
        vec_lo = build_feature_vector(
            lexical_word=0.1, lexical_char=0.1, lexical_jaccard=0.0,
            semantic_primary=0.1, rubric_coverage=0.0, negation_conflict=1.0,
            student_text="x", reference_text="a b c d",
        )
        ridge = SupervisedRegressorScorer(kind="ridge").fit([vec_hi] * 4 + [vec_lo] * 4, [1.0] * 4 + [0.0] * 4)
        self.assertGreater(ridge.predict_one(vec_hi).score, ridge.predict_one(vec_lo).score)
        self.assertGreaterEqual(ridge.predict_one(vec_lo).score, 0.0)
        self.assertLessEqual(ridge.predict_one(vec_hi).score, 1.0)


class TestLexicalScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = [
            Q01["model_answer"],
            "Page tables translate virtual addresses into physical frames and a page fault loads the page.",
            "Binary search requires a sorted array and halves the interval each step.",
            "I like turtles.",
        ]

    def test_scores_bounded_and_paraphrase_beats_offtopic(self) -> None:
        scorer = LexicalScorer(mode="word").fit(self.corpus)
        paraphrase = scorer.similarity(
            "Page tables translate virtual addresses into physical frames and a page fault loads the page.",
            Q01["model_answer"],
        ).similarity
        offtopic = scorer.similarity("I like turtles.", Q01["model_answer"]).similarity
        self.assertGreaterEqual(paraphrase, 0.0)
        self.assertLessEqual(paraphrase, 1.0)
        self.assertGreater(paraphrase, offtopic)

    def test_char_mode_is_robust_to_ocr_damage(self) -> None:
        scorer = LexicalScorer(mode="char").fit(self.corpus)
        intact = scorer.similarity(Q01["model_answer"], Q01["model_answer"]).similarity
        damaged = scorer.similarity("Page tab1es map virtua1 addresses to physica1 frames.", Q01["model_answer"]).similarity
        self.assertAlmostEqual(intact, 1.0, places=5)
        self.assertGreater(damaged, 0.4)

    def test_empty_text_scores_zero(self) -> None:
        scorer = LexicalScorer(mode="word").fit(self.corpus)
        self.assertAlmostEqual(scorer.similarity("", Q01["model_answer"]).similarity, 0.0, places=6)

    def test_pairwise_diagonal_matches_similarity(self) -> None:
        scorer = LexicalScorer(mode="word").fit(self.corpus)
        diagonal = scorer.pairwise_diagonal(["I like turtles."], [Q01["model_answer"]])[0]
        self.assertAlmostEqual(
            float(diagonal), scorer.similarity("I like turtles.", Q01["model_answer"]).similarity, places=6
        )


class TestSemanticScorer(unittest.TestCase):
    def test_lsa_backend_bounded_and_ordered(self) -> None:
        corpus = [
            Q01["model_answer"],
            *[concept["description"] for concept in Q01["rubric_concepts"]],
            "Page tables translate virtual addresses to physical frames; a page fault loads the missing page.",
            "Binary search needs a sorted array.",
            "The weather is nice today.",
        ]
        scorer = SemanticScorer(backend=LsaBackend()).fit(corpus)
        paraphrase = scorer.score(
            "Page tables translate virtual addresses to physical frames; a page fault loads the missing page.",
            Q01["model_answer"],
        ).similarity
        offtopic = scorer.score("The weather is nice today.", Q01["model_answer"]).similarity
        self.assertGreaterEqual(paraphrase, 0.0)
        self.assertLessEqual(paraphrase, 1.0)
        self.assertGreater(paraphrase, offtopic)
        self.assertTrue(scorer.scorer_id.startswith("semantic_"))

    def test_empty_inputs_are_safe(self) -> None:
        scorer = SemanticScorer(backend=LsaBackend()).fit([Q01["model_answer"], "a b", "c d", "e f"])
        self.assertTrue(0.0 <= scorer.score("", "").similarity <= 1.0)


class TestRubricMatcher(unittest.TestCase):
    def _build(self) -> SemanticScorer:
        corpus = [Q01["model_answer"], *[c["description"] for c in Q01["rubric_concepts"]]]
        corpus += [
            "Page tables convert virtual addresses into physical frames",
            "a page fault happens when the page is missing from RAM",
            "the operating system loads the page from disk and resumes",
            "Page tables do not map virtual addresses to physical memory",
            "the OS never loads anything and the instruction stops",
        ]
        return SemanticScorer(backend=LsaBackend()).fit(corpus)

    def test_correct_answer_matches_all_concepts(self) -> None:
        # LSA on a ~10-document corpus produces compressed similarities, so the
        # unit test uses the LSA-scale threshold; production thresholds are
        # calibrated on dev data by run_grader.
        matcher = RubricMatcher(self._build(), tau=0.25, alpha=0.5)
        result = matcher.score(Q01["model_answer"], Q01["rubric_concepts"], semantic_similarity=0.9)
        self.assertEqual(sum(result.concept_map.values()), 3)
        self.assertAlmostEqual(result.rubric_score, 1.0, places=6)
        self.assertAlmostEqual(result.combined_score, 0.95, places=6)

    def test_negated_answer_is_penalised(self) -> None:
        matcher = RubricMatcher(self._build(), tau=0.35, alpha=0.5)
        result = matcher.score(
            "Page tables do not map virtual addresses to physical memory frames. "
            "A page fault means the requested page is already stored in RAM. "
            "The operating system never loads the page from secondary storage.",
            Q01["rubric_concepts"],
            semantic_similarity=0.8,
        )
        self.assertFalse(result.concept_map["Q01_C1"])
        conflicts = [decision for decision in result.decisions if decision.negation_conflict]
        self.assertGreaterEqual(len(conflicts), 1)

    def test_determinism(self) -> None:
        matcher = RubricMatcher(self._build(), tau=0.4, alpha=0.4)
        first = matcher.score(Q01["model_answer"], Q01["rubric_concepts"], 0.7).concept_map
        second = matcher.score(Q01["model_answer"], Q01["rubric_concepts"], 0.7).concept_map
        self.assertEqual(first, second)

    def test_empty_answer_scores_zero_and_keeps_concept_keys(self) -> None:
        matcher = RubricMatcher(self._build(), tau=0.4, alpha=0.4)
        result = matcher.score("", Q01["rubric_concepts"], semantic_similarity=0.0)
        self.assertEqual(result.rubric_score, 0.0)
        self.assertEqual(set(result.concept_map), {c["concept_id"] for c in Q01["rubric_concepts"]})

    def test_symmetric_negation_blocks_inverted_negative_concept(self) -> None:
        matcher = RubricMatcher(self._build(), tau=0.05, alpha=0.4)
        # Q01_C2 requires "not currently in RAM"; affirmative statement contradicts it.
        inverted = "A page fault triggers when the referenced page is already in physical RAM."
        decisions = {d.concept_id: d for d in matcher.match_concepts(inverted, Q01["rubric_concepts"])}
        self.assertTrue(decisions["Q01_C2"].negation_conflict)
        self.assertFalse(decisions["Q01_C2"].matched)


class TestCalibration(unittest.TestCase):
    def test_threshold_separates_labels(self) -> None:
        observations = [
            ConceptObservation(0.9, False, 1),
            ConceptObservation(0.8, False, 1),
            ConceptObservation(0.2, False, 0),
            ConceptObservation(0.25, False, 0),
        ]
        calibration = calibrate_threshold(observations)
        # Ties in F1 prefer the higher (more conservative) threshold, so 0.80 is valid.
        self.assertTrue(0.25 < calibration.tau <= 0.80)
        self.assertAlmostEqual(calibration.f1, 1.0)
        self.assertTrue(calibration.curve)

    def test_threshold_never_predicts_conflicts(self) -> None:
        observations = [ConceptObservation(0.95, True, 0)]
        self.assertAlmostEqual(calibrate_threshold(observations).precision, 0.0)

    def test_alpha_minimises_mae(self) -> None:
        # semantic is wrong (0.9 vs human 0.0) and rubric is right (0.0)
        rows = [(0.9, 0.0, 0.0), (0.8, 0.0, 0.0)]
        calibration = calibrate_alpha(rows)
        self.assertLessEqual(calibration.alpha, 0.15)
        self.assertLess(calibration.mae, 0.15)


class TestRunGrader(unittest.TestCase):
    def test_text_source_builder(self) -> None:
        annotations = [
            {"sample_id": "S1", "gt_text": "gt one"},
            {"sample_id": "S2", "gt_text": "gt two"},
        ]
        ocr_rows = [
            {"sample_id": "S1", "engine": "tesseract", "image_condition": "raw", "recognized_text": "ocr one"},
            {"sample_id": "S1", "engine": "tesseract", "image_condition": "preprocessed", "recognized_text": "prep one"},
            {"sample_id": "S1", "engine": "rapidocr", "image_condition": "prep_gray", "recognized_text": "gray one"},
            {"sample_id": "S1", "engine": "rapidocr", "image_condition": "prep_binary", "recognized_text": "bin one"},
        ]
        sources = build_text_sources(annotations, ocr_rows)
        self.assertEqual(
            set(sources),
            {
                "gt_text",
                "ocr_raw_tesseract",
                "ocr_prep_tesseract",
                "ocr_prep_gray_rapidocr",
                "ocr_prep_binary_rapidocr",
            },
        )
        self.assertEqual(sources["ocr_prep_tesseract"]["S1"], "prep one")
        self.assertEqual(sources["ocr_prep_gray_rapidocr"]["S1"], "gray one")
        self.assertNotIn("S2", sources["ocr_raw_tesseract"])

    def test_end_to_end_writes_valid_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "ai_predictions.csv"
            rows = run_grader(
                annotations_path=ANNOTATIONS_PATH,
                out_path=out_path,
                allow_fallback=True,
            )
            # 6 samples x 1 text source x 2 norm modes x 6 scorers
            self.assertEqual(len(rows), 6 * 1 * 2 * 6)
            loaded = load_and_validate_ai_predictions(
                out_path,
                valid_sample_ids={row["sample_id"] for row in rows},
                rubrics_by_id=RUBRICS,
            )
            self.assertEqual(len(loaded), len(rows))
            for row in loaded:
                self.assertGreaterEqual(row["pred_score_norm"], 0.0)
                self.assertLessEqual(row["pred_score_norm"], 1.0)
            calibration = json.loads((Path(tmp) / "grader_calibration.json").read_text(encoding="utf-8"))
            self.assertIn("tau", calibration)
            self.assertIn("alpha", calibration)
            self.assertEqual(calibration["text_sources"], ["gt_text"])
            self.assertEqual(len(calibration["scorer_ids"]), 6)

    def test_scorers_are_bounded_and_ordered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rows = run_grader(annotations_path=ANNOTATIONS_PATH, out_path=Path(tmp) / "p.csv")
        by_key = {
            (row["sample_id"], row["scorer"], row["norm_mode"]): float(row["pred_score_norm"])
            for row in rows
        }
        correct = next(key for key in by_key if key[0] == "Q01_S001" and "semantic" in key[1] and key[2] == "meaning_preserving")
        negated = next(key for key in by_key if key[0] == "Q01_S004" and key[1] == correct[1] and key[2] == "meaning_preserving")
        self.assertGreater(by_key[correct], by_key[negated])


if __name__ == "__main__":
    unittest.main()
