"""Shared seeds, paths, and data-contract constants for scriptmark."""

from pathlib import Path

RANDOM_SEED: int = 42

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = REPO_ROOT / "data"
RAW_IMAGES_DIR: Path = DATA_DIR / "raw_images"
QUESTIONS_RUBRICS_PATH: Path = DATA_DIR / "questions_rubrics.json"
ANNOTATIONS_PATH: Path = DATA_DIR / "annotations.csv"

RESULTS_DIR: Path = REPO_ROOT / "results"
OCR_OUTPUTS_PATH: Path = RESULTS_DIR / "ocr_outputs.csv"
AI_PREDICTIONS_PATH: Path = RESULTS_DIR / "ai_predictions.csv"

TESTS_DIR: Path = REPO_ROOT / "tests"
FIXTURES_DIR: Path = TESTS_DIR / "fixtures"

VALID_SPLITS: tuple[str, ...] = ("dev", "test")
VALID_ANSWER_CATEGORIES: tuple[str, ...] = (
    "correct_literal",
    "correct_paraphrase",
    "partial",
    "incorrect_negated",
    "incorrect_offtopic",
)
VALID_IMAGE_CONDITIONS: tuple[str, ...] = (
    "raw",
    "preprocessed",
    "prep_gray",
    "prep_binary",
)
VALID_NORM_MODES: tuple[str, ...] = ("meaning_preserving", "naive")

ANNOTATIONS_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "question_id",
    "split",
    "image_path",
    "answer_category",
    "gt_text",
    "human_score_1",
    "human_score_2",
    "human_score_norm",
    "concept_labels_json",
)

OCR_OUTPUTS_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "engine",
    "image_condition",
    "recognized_text",
    "latency_ms",
)

AI_PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "question_id",
    "text_source",
    "norm_mode",
    "scorer",
    "pred_score_norm",
    "pred_concepts_json",
    "evidence_json",
)

DEFAULT_CONCEPT_THRESHOLD: float = 0.55
DEFAULT_HYBRID_ALPHA: float = 0.40

NEGATION_TOKENS: tuple[str, ...] = (
    "no",
    "not",
    "never",
    "none",
    "neither",
    "nor",
    "without",
    "cannot",
    "can't",
    "n't",
)
