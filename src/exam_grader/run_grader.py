"""Track 3 CLI: score exam answers with every normalisation x scorer x text source.

Usage
-----
    # Clean-text grading only (works with zero OCR dependencies):
    python -m src.exam_grader.run_grader --rubrics data/questions_rubrics.json \
        --annotations data/annotations.csv --out results/ai_predictions.csv

    # Full condition sweep, adding OCR text sources:
    python -m src.exam_grader.run_grader --ocr results/ocr_outputs.csv \
        --out results/ai_predictions.csv

Pipeline
--------
1. Build text sources: ``gt_text`` always, plus ``ocr_raw_<engine>`` and
   ``ocr_prep_<engine>`` for every engine/condition present in the OCR contract.
2. Fit TF-IDF / LSA vocabulary on **reference texts + dev-split answers only**
   (test answers are transformed, never fitted) to keep the split clean.
3. Calibrate ``tau`` (concept threshold, maximising dev concept F1) and
   ``alpha`` (hybrid weight, minimising dev MAE) on ``split == 'dev'``.
4. Emit one row per ``(sample, text_source, norm_mode, scorer)``.

Row order is deterministic: sample -> text_source -> norm_mode -> scorer.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.common.config import (
    AI_PREDICTIONS_COLUMNS,
    AI_PREDICTIONS_PATH,
    ANNOTATIONS_PATH,
    DEFAULT_CONCEPT_THRESHOLD,
    DEFAULT_HYBRID_ALPHA,
    QUESTIONS_RUBRICS_PATH,
    RANDOM_SEED,
    RESULTS_DIR,
    VALID_NORM_MODES,
)
from src.common.io_schemas import (
    load_and_validate_ai_predictions,
    load_and_validate_annotations,
    load_and_validate_ocr_outputs,
    load_and_validate_questions_rubrics,
    write_csv_contract,
)

from .lexical_scorer import LexicalScorer
from .rubric_matcher import (
    MIN_ALPHA_SAMPLES,
    MIN_TAU_OBSERVATIONS,
    ConceptObservation,
    RubricMatcher,
    calibrate_alpha,
    calibrate_threshold,
)
from .semantic_scorer import (
    CrossEncoderScorer,
    EmbeddingBackend,
    LsaBackend,
    SemanticScorer,
    SentenceTransformerBackend,
    build_embedding_backend,
)
from .supervised_scorer import (
    MIN_SUPERVISED_SAMPLES,
    SupervisedRegressorScorer,
    build_feature_vector,
)
from .text_norm import build_domain_vocabulary, standardize


def _text_source_label(engine: str, condition: str) -> str:
    if condition == "preprocessed":
        return f"ocr_prep_{engine}"
    return f"ocr_{condition}_{engine}"


def build_text_sources(
    annotations: Sequence[dict[str, Any]],
    ocr_rows: Sequence[dict[str, Any]] | None,
) -> dict[str, dict[str, str]]:
    """Map every text source name to ``{sample_id: text}``.

    ``gt_text`` is always present.  OCR sources are keyed per engine x condition
    and only include samples the engine actually produced a row for.
    """
    sources: dict[str, dict[str, str]] = {
        "gt_text": {row["sample_id"]: str(row["gt_text"]) for row in annotations}
    }
    for row in ocr_rows or []:
        label = _text_source_label(str(row["engine"]), str(row["image_condition"]))
        sources.setdefault(label, {})[row["sample_id"]] = str(row["recognized_text"])
    return sources


class GradingResources:
    """Lazily built (per norm_mode) scorers and embedding backends."""

    def __init__(
        self,
        rubrics_by_id: dict[str, dict[str, Any]],
        vocabulary: frozenset[str],
        dev_texts: Sequence[str],
        semantic_model: str = "all-MiniLM-L6-v2",
        semantic_models: Sequence[str] | None = None,
        allow_fallback: bool = True,
        include_cross_encoder: bool = False,
    ) -> None:
        self.rubrics_by_id = rubrics_by_id
        self.vocabulary = vocabulary
        requested = list(semantic_models) if semantic_models else [semantic_model]
        self.semantic_model = requested[0]
        self.allow_fallback = allow_fallback

        self.reference_texts: list[str] = []
        self.concept_texts: list[str] = []
        for question in rubrics_by_id.values():
            self.reference_texts.append(str(question["model_answer"]))
            self.concept_texts.extend(str(concept["description"]) for concept in question["rubric_concepts"])

        self.dev_texts = list(dev_texts)
        self._corpus_cache: dict[str, list[str]] = {}
        self._lexical: dict[str, dict[str, LexicalScorer]] = {}
        self._semantic: dict[tuple[str, str], SemanticScorer] = {}

        # Build deduplicated list of embedding backends while preserving order.
        self.embedding_backends: list[EmbeddingBackend] = []
        seen_names: set[str] = set()
        for model_name in requested:
            backend = build_embedding_backend(preferred_model=model_name, allow_fallback=allow_fallback)
            if backend.name not in seen_names:
                seen_names.add(backend.name)
                self.embedding_backends.append(backend)
        self._backends_by_name: dict[str, EmbeddingBackend] = {
            backend.name: backend for backend in self.embedding_backends
        }

        self.cross_encoder: CrossEncoderScorer | None = None
        if include_cross_encoder and CrossEncoderScorer.is_available():
            self.cross_encoder = CrossEncoderScorer()

    @property
    def embedding_backend(self) -> EmbeddingBackend:
        """Primary embedding backend (first requested model)."""
        return self.embedding_backends[0]

    # -- corpus -----------------------------------------------------------
    def _corpus_for(self, mode: str) -> list[str]:
        if mode not in self._corpus_cache:
            references = [standardize(text, mode=mode, vocabulary=self.vocabulary)[0] for text in self.reference_texts]
            concepts = [standardize(text, mode=mode, vocabulary=self.vocabulary)[0] for text in self.concept_texts]
            dev = [standardize(text, mode=mode, vocabulary=self.vocabulary)[0] for text in self.dev_texts]
            corpus = [text for text in references + concepts + dev if text.strip()]
            if len(corpus) < 3:
                # A degenerate corpus would break the LSA rank bound; seed with the
                # references only (always present) and let the validator catch the
                # real problem upstream.
                corpus = references or ["answer"]
            self._corpus_cache[mode] = corpus
        return self._corpus_cache[mode]

    def lexical(self, mode: str) -> dict[str, LexicalScorer]:
        if mode not in self._lexical:
            corpus = self._corpus_for(mode)
            scorers = {
                "word": LexicalScorer(mode="word"),
                "char": LexicalScorer(mode="char"),
                "jaccard": LexicalScorer(mode="jaccard"),
            }
            for scorer in scorers.values():
                scorer.fit(corpus)
            self._lexical[mode] = scorers
        return self._lexical[mode]

    def semantic(self, mode: str, backend_name: str | None = None) -> SemanticScorer:
        name = backend_name or self.embedding_backend.name
        key = (name, mode)
        if key not in self._semantic:
            template = self._backends_by_name[name]
            # LsaBackend stores mode-specific SVD state, so isolate instances per norm_mode.
            backend: EmbeddingBackend = LsaBackend() if isinstance(template, LsaBackend) else template
            scorer = SemanticScorer(backend=backend)
            scorer.fit(self._corpus_for(mode))
            self._semantic[key] = scorer
        return self._semantic[key]

    def matcher(self, mode: str, tau: float, alpha: float) -> RubricMatcher:
        return RubricMatcher(self.semantic(mode), tau=tau, alpha=alpha)

    @property
    def semantic_scorer_id(self) -> str:
        return f"semantic_{self.embedding_backend.name}"

    @property
    def rubric_only_scorer_id(self) -> str:
        return f"rubric_only_{self.embedding_backend.name}"

    @property
    def rubric_scorer_id(self) -> str:
        return f"semantic_rubric_{self.embedding_backend.name}"


def _dev_calibration(
    resources: GradingResources,
    annotations: Sequence[dict[str, Any]],
    mode: str = "meaning_preserving",
) -> dict[str, Any]:
    """Fit ``tau`` on dev concept labels and ``alpha`` on dev scores."""
    dev_rows = [row for row in annotations if row["split"] == "dev"]
    if not dev_rows:
        return {
            "tau": None,
            "alpha": None,
            "tau_source": "default (no dev split)",
            "alpha_source": "default (no dev split)",
            "n_dev": 0,
            "note": "no dev split available; module defaults used",
        }

    observations: list[ConceptObservation] = []
    preliminary = RubricMatcher(resources.semantic(mode), tau=0.0, alpha=0.5, negation_penalty=0.0)

    for row in dev_rows:
        question = resources.rubrics_by_id[row["question_id"]]
        text = standardize(str(row["gt_text"]), mode=mode, vocabulary=resources.vocabulary)[0]
        decisions = preliminary.match_concepts(text, question["rubric_concepts"])
        for decision in decisions:
            observations.append(
                ConceptObservation(
                    similarity=decision.similarity,
                    negation_conflict=decision.negation_conflict,
                    label=int(row["concept_labels"].get(decision.concept_id, 0)),
                )
            )

    threshold = calibrate_threshold(observations)
    tau, tau_source = threshold.tau, "calibrated on dev"
    if len(observations) < MIN_TAU_OBSERVATIONS:
        # Too few concept observations: the F1-optimal tau is an artefact of
        # ties. Fall back to the documented default instead of pretending.
        tau, tau_source = DEFAULT_CONCEPT_THRESHOLD, (
            f"default (only {len(observations)} dev concept observations, "
            f"minimum {MIN_TAU_OBSERVATIONS})"
        )
    matcher = RubricMatcher(resources.semantic(mode), tau=tau, alpha=0.5)

    alpha_rows: list[tuple[float, float, float]] = []
    for row in dev_rows:
        question = resources.rubrics_by_id[row["question_id"]]
        text = standardize(str(row["gt_text"]), mode=mode, vocabulary=resources.vocabulary)[0]
        semantic_score = resources.semantic(mode).score(text, str(question["model_answer"])).similarity
        decisions = matcher.match_concepts(text, question["rubric_concepts"])
        weights = {str(c["concept_id"]): float(c["weight"]) for c in question["rubric_concepts"]}
        rubric_score = sum(weights[d.concept_id] * float(d.matched) for d in decisions)
        alpha_rows.append((semantic_score, rubric_score, float(row["human_score_norm"])))

    alpha_fit = calibrate_alpha(alpha_rows)
    alpha, alpha_source = alpha_fit.alpha, "calibrated on dev"
    if len(alpha_rows) < MIN_ALPHA_SAMPLES:
        alpha, alpha_source = DEFAULT_HYBRID_ALPHA, (
            f"default (only {len(alpha_rows)} dev answers, minimum {MIN_ALPHA_SAMPLES})"
        )
    return {
        "tau": tau,
        "tau_source": tau_source,
        "tau_calibrated_value": threshold.tau,
        "tau_dev_f1": threshold.f1,
        "tau_dev_precision": threshold.precision,
        "tau_dev_recall": threshold.recall,
        "alpha": alpha,
        "alpha_source": alpha_source,
        "alpha_calibrated_value": alpha_fit.alpha,
        "alpha_dev_mae": alpha_fit.mae,
        "n_dev": len(dev_rows),
        "n_dev_concept_observations": len(observations),
        "min_tau_observations": MIN_TAU_OBSERVATIONS,
        "min_alpha_samples": MIN_ALPHA_SAMPLES,
        "tau_curve": threshold.curve,
        "alpha_curve": alpha_fit.curve,
        "norm_mode": mode,
        "semantic_backend": resources.embedding_backend.describe(),
    }


def _warmup_resources(
    resources: GradingResources,
    annotations: Sequence[dict[str, Any]],
    text_sources: dict[str, dict[str, str]],
    norm_modes: Sequence[str],
    std_model_answers: dict[tuple[str, str], str],
    std_texts: dict[tuple[str, str, str], tuple[str, Any]],
) -> None:
    """Batch-encode unique texts & cross-encoder pairs up front for fast CPU grading."""
    primary_backend = resources.embedding_backends[0]
    st_backends = [b for b in resources.embedding_backends if isinstance(b, SentenceTransformerBackend)]

    unique_full: list[str] = []
    seen_full: set[str] = set()
    for val in std_model_answers.values():
        if val not in seen_full:
            seen_full.add(val)
            unique_full.append(val)
    for text, _ in std_texts.values():
        if text not in seen_full:
            seen_full.add(text)
            unique_full.append(text)

    if st_backends:
        from .text_norm import split_clauses

        unique_with_clauses = list(unique_full)
        seen_c = set(seen_full)
        for question in resources.rubrics_by_id.values():
            for concept in question["rubric_concepts"]:
                desc = str(concept["description"])
                if desc not in seen_c:
                    seen_c.add(desc)
                    unique_with_clauses.append(desc)
        for text, _ in std_texts.values():
            for clause in split_clauses(text):
                if clause not in seen_c:
                    seen_c.add(clause)
                    unique_with_clauses.append(clause)
        for backend in st_backends:
            # Clauses are only needed by RubricMatcher on the primary backend.
            texts_for_backend = unique_with_clauses if backend is primary_backend else unique_full
            backend.warmup_texts(texts_for_backend)

    # Also batch-warm TF-IDF and LsaBackend per norm_mode so the scoring loop does O(nnz) dot products.
    for mode in norm_modes:
        mode_texts = [std_model_answers[(qid, mode)] for qid in resources.rubrics_by_id]
        mode_texts.extend(
            text for (_, _, m), (text, _) in std_texts.items() if m == mode
        )
        for lex in resources.lexical(mode).values():
            lex.warmup_texts(mode_texts)
        for backend in resources.embedding_backends:
            if isinstance(backend, LsaBackend):
                sem = resources.semantic(mode, backend_name=backend.name)
                if isinstance(sem.backend, LsaBackend):
                    sem.backend.warmup_texts(mode_texts)

    if resources.cross_encoder is not None:
        pairs: list[tuple[str, str]] = []
        for sample in annotations:
            sid = str(sample["sample_id"])
            qid = str(sample["question_id"])
            for source_name, mapping in text_sources.items():
                if sid not in mapping:
                    continue
                for mode in norm_modes:
                    text = std_texts[(sid, source_name, mode)][0]
                    ref = std_model_answers[(qid, mode)]
                    pairs.append((text, ref))
        resources.cross_encoder.warmup_pairs(pairs)


def run_grader(
    rubrics_path: Path = QUESTIONS_RUBRICS_PATH,
    annotations_path: Path = ANNOTATIONS_PATH,
    ocr_path: Path | None = None,
    out_path: Path = AI_PREDICTIONS_PATH,
    semantic_model: str = "all-MiniLM-L6-v2",
    semantic_models: Sequence[str] | None = None,
    allow_fallback: bool = True,
    norm_modes: Sequence[str] = VALID_NORM_MODES,
    calibration_out: Path | None = None,
    text_source_filter: Sequence[str] | None = None,
    tau_override: float | None = None,
    alpha_override: float | None = None,
    include_cross_encoder: bool = False,
    include_supervised: bool = False,
) -> list[dict[str, object]]:
    """Run Track 3 end to end and write the prediction contract."""
    for mode in norm_modes:
        if mode not in VALID_NORM_MODES:
            raise ValueError(f"unknown norm_mode {mode!r}")

    rubrics_by_id = load_and_validate_questions_rubrics(rubrics_path)
    annotations = load_and_validate_annotations(annotations_path, rubrics_by_id=rubrics_by_id)
    annotations = sorted(annotations, key=lambda row: row["sample_id"])

    ocr_rows = None
    if ocr_path is not None and Path(ocr_path).is_file():
        ocr_rows = load_and_validate_ocr_outputs(
            Path(ocr_path), valid_sample_ids={row["sample_id"] for row in annotations}
        )

    # Domain vocabulary: every token in a model answer, rubric concept or question.
    reference_texts: list[str] = []
    for question in rubrics_by_id.values():
        reference_texts.append(str(question["question_text"]))
        reference_texts.append(str(question["model_answer"]))
        reference_texts.extend(str(concept["description"]) for concept in question["rubric_concepts"])
    vocabulary = build_domain_vocabulary(reference_texts)

    text_sources = build_text_sources(annotations, ocr_rows)
    if text_source_filter is not None:
        keep = set(text_source_filter) | {"gt_text"}
        text_sources = {name: mapping for name, mapping in text_sources.items() if name in keep}

    dev_texts: list[str] = []
    for row in annotations:
        if row["split"] != "dev":
            continue
        for mapping in text_sources.values():
            if row["sample_id"] in mapping:
                dev_texts.append(mapping[row["sample_id"]])

    resources = GradingResources(
        rubrics_by_id=rubrics_by_id,
        vocabulary=vocabulary,
        dev_texts=dev_texts,
        semantic_model=semantic_model,
        semantic_models=semantic_models,
        allow_fallback=allow_fallback,
        include_cross_encoder=include_cross_encoder,
    )

    std_model_answers: dict[tuple[str, str], str] = {}
    for qid, question in rubrics_by_id.items():
        for mode in norm_modes:
            std_model_answers[(qid, mode)] = standardize(
                str(question["model_answer"]), mode=mode, vocabulary=vocabulary
            )[0]

    std_texts: dict[tuple[str, str, str], tuple[str, Any]] = {}
    for sample in annotations:
        sid = str(sample["sample_id"])
        for source_name, mapping in text_sources.items():
            if sid not in mapping:
                continue
            raw_text = mapping[sid]
            for mode in norm_modes:
                std_texts[(sid, source_name, mode)] = standardize(raw_text, mode=mode, vocabulary=vocabulary)

    _warmup_resources(resources, annotations, text_sources, norm_modes, std_model_answers, std_texts)

    calibration = _dev_calibration(resources, annotations, mode="meaning_preserving")
    tau = float(calibration["tau"]) if calibration["tau"] is not None else DEFAULT_CONCEPT_THRESHOLD
    alpha = float(calibration["alpha"]) if calibration["alpha"] is not None else DEFAULT_HYBRID_ALPHA
    if tau_override is not None:
        tau = float(tau_override)
        calibration["tau_source"] = "explicit override"
    if alpha_override is not None:
        alpha = float(alpha_override)
        calibration["alpha_source"] = "explicit override"

    # Optionally fit dev-only supervised regressors per normalization mode.
    supervised_models: dict[str, list[SupervisedRegressorScorer]] = {}
    dev_rows = [row for row in annotations if row["split"] == "dev"]
    if include_supervised and len(dev_rows) >= MIN_SUPERVISED_SAMPLES:
        for mode in norm_modes:
            lexical_m = resources.lexical(mode)
            semantic_m = resources.semantic(mode)
            matcher_m = resources.matcher(mode, tau=tau, alpha=alpha)
            dev_features: list[list[float]] = []
            dev_targets: list[float] = []
            for dev_row in dev_rows:
                dsid = str(dev_row["sample_id"])
                dqid = str(dev_row["question_id"])
                dtext = std_texts[(dsid, "gt_text", mode)][0]
                dref = std_model_answers[(dqid, mode)]
                lex_w = lexical_m["word"].similarity(dtext, dref).similarity
                lex_c = lexical_m["char"].similarity(dtext, dref).similarity
                lex_j = lexical_m["jaccard"].similarity(dtext, dref).similarity
                sem_p = semantic_m.score(dtext, dref).similarity
                rub_r = matcher_m.score(dtext, rubrics_by_id[dqid]["rubric_concepts"], sem_p)
                neg_c = float(any(d.negation_conflict for d in rub_r.decisions))
                dev_features.append(
                    build_feature_vector(
                        lexical_word=lex_w,
                        lexical_char=lex_c,
                        lexical_jaccard=lex_j,
                        semantic_primary=sem_p,
                        rubric_coverage=rub_r.rubric_score,
                        negation_conflict=neg_c,
                        student_text=dtext,
                        reference_text=dref,
                    )
                )
                dev_targets.append(float(dev_row["human_score_norm"]))
            models = [SupervisedRegressorScorer(kind="ridge"), SupervisedRegressorScorer(kind="gbr")]
            for model in models:
                model.fit(dev_features, dev_targets)
            supervised_models[mode] = models

    rows: list[dict[str, object]] = []
    emitted_scorers: set[str] = set()
    primary_backend_name = resources.embedding_backend.name

    for sample in annotations:
        sample_id = str(sample["sample_id"])
        qid = str(sample["question_id"])
        concepts = rubrics_by_id[qid]["rubric_concepts"]

        for source_name, mapping in text_sources.items():
            if sample_id not in mapping:
                continue
            for mode in norm_modes:
                text, report = std_texts[(sample_id, source_name, mode)]
                std_ref = std_model_answers[(qid, mode)]
                base_evidence = {
                    "text_source": source_name,
                    "normalization": {
                        "mode": mode,
                        "negations_input": list(report.negations_input),
                        "negations_preserved": report.negations_preserved,
                        "repairs": [f"{before}->{after}" for before, after in report.repairs][:8],
                        "input_chars": report.input_length,
                        "output_chars": report.output_length,
                    },
                }

                # -- lexical baselines --------------------------------
                lexical = resources.lexical(mode)
                lex_scores: dict[str, float] = {}
                for key, scorer in lexical.items():
                    score = scorer.similarity(text, std_ref)
                    lex_scores[key] = score.similarity
                    emitted_scorers.add(scorer.scorer_id)
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "question_id": qid,
                            "text_source": source_name,
                            "norm_mode": mode,
                            "scorer": scorer.scorer_id,
                            "pred_score_norm": round(score.similarity, 6),
                            "pred_concepts_json": "{}",
                            "evidence_json": json.dumps({**base_evidence, **score.as_evidence()}, sort_keys=True),
                        }
                    )

                # -- semantic similarity (all configured backends) ----
                primary_sem_val = 0.0
                for backend in resources.embedding_backends:
                    semantic = resources.semantic(mode, backend_name=backend.name)
                    semantic_score = semantic.score(text, std_ref)
                    if backend.name == primary_backend_name:
                        primary_sem_val = semantic_score.similarity
                    emitted_scorers.add(semantic.scorer_id)
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "question_id": qid,
                            "text_source": source_name,
                            "norm_mode": mode,
                            "scorer": semantic.scorer_id,
                            "pred_score_norm": round(semantic_score.similarity, 6),
                            "pred_concepts_json": "{}",
                            "evidence_json": json.dumps(
                                {**base_evidence, **semantic_score.as_evidence()}, sort_keys=True
                            ),
                        }
                    )

                # -- rubric-only & semantic+rubric hybrid (primary) ---
                matcher = resources.matcher(mode, tau=tau, alpha=alpha)
                rubric_result = matcher.score(text, concepts, primary_sem_val)
                concept_json = json.dumps(rubric_result.concept_map, sort_keys=True)
                rubric_ev = json.dumps({**base_evidence, **rubric_result.as_evidence()}, sort_keys=True)

                emitted_scorers.add(resources.rubric_only_scorer_id)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "question_id": qid,
                        "text_source": source_name,
                        "norm_mode": mode,
                        "scorer": resources.rubric_only_scorer_id,
                        "pred_score_norm": round(rubric_result.rubric_score, 6),
                        "pred_concepts_json": concept_json,
                        "evidence_json": rubric_ev,
                    }
                )

                emitted_scorers.add(resources.rubric_scorer_id)
                rows.append(
                    {
                        "sample_id": sample_id,
                        "question_id": qid,
                        "text_source": source_name,
                        "norm_mode": mode,
                        "scorer": resources.rubric_scorer_id,
                        "pred_score_norm": round(rubric_result.combined_score, 6),
                        "pred_concepts_json": concept_json,
                        "evidence_json": rubric_ev,
                    }
                )

                # -- optional cross-encoder ---------------------------
                if resources.cross_encoder is not None:
                    ce_score = resources.cross_encoder.score(text, std_ref)
                    emitted_scorers.add(resources.cross_encoder.scorer_id)
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "question_id": qid,
                            "text_source": source_name,
                            "norm_mode": mode,
                            "scorer": resources.cross_encoder.scorer_id,
                            "pred_score_norm": round(ce_score.similarity, 6),
                            "pred_concepts_json": "{}",
                            "evidence_json": json.dumps({**base_evidence, **ce_score.as_evidence()}, sort_keys=True),
                        }
                    )

                # -- optional dev-fitted supervised regressors --------
                if mode in supervised_models:
                    neg_conflict = float(any(d.negation_conflict for d in rubric_result.decisions))
                    feat = build_feature_vector(
                        lexical_word=lex_scores["word"],
                        lexical_char=lex_scores["char"],
                        lexical_jaccard=lex_scores["jaccard"],
                        semantic_primary=primary_sem_val,
                        rubric_coverage=rubric_result.rubric_score,
                        negation_conflict=neg_conflict,
                        student_text=text,
                        reference_text=std_ref,
                    )
                    for sup_model in supervised_models[mode]:
                        sup_score = sup_model.predict_one(feat)
                        emitted_scorers.add(sup_model.scorer_id)
                        rows.append(
                            {
                                "sample_id": sample_id,
                                "question_id": qid,
                                "text_source": source_name,
                                "norm_mode": mode,
                                "scorer": sup_model.scorer_id,
                                "pred_score_norm": round(sup_score.score, 6),
                                "pred_concepts_json": "{}",
                                "evidence_json": json.dumps(
                                    {**base_evidence, **sup_score.as_evidence()}, sort_keys=True
                                ),
                            }
                        )

    rows.sort(key=lambda row: (row["sample_id"], row["text_source"], row["norm_mode"], row["scorer"]))
    write_csv_contract(out_path, rows, AI_PREDICTIONS_COLUMNS)
    # Immediate contract round-trip: a malformed row must fail here, not in Track 4.
    load_and_validate_ai_predictions(
        out_path,
        valid_sample_ids={row["sample_id"] for row in annotations},
        rubrics_by_id=rubrics_by_id,
    )

    calibration_payload = {
        "track": "3-exam-grader",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": RANDOM_SEED,
        "tau": tau,
        "alpha": alpha,
        "semantic_backend": resources.embedding_backend.describe(),
        "semantic_backends": [backend.describe() for backend in resources.embedding_backends],
        "cross_encoder": resources.cross_encoder.describe() if resources.cross_encoder is not None else None,
        "supervised_enabled": bool(supervised_models),
        "scorer_ids": sorted(emitted_scorers),
        "text_sources": sorted(text_sources),
        "norm_modes": list(norm_modes),
        "vocabulary_size": len(vocabulary),
        "calibration": calibration,
        "output": str(out_path),
        "rows": len(rows),
        "split_hygiene": "TF-IDF/LSA/supervised models fitted on references + dev answers only; test answers transformed only.",
    }
    target = calibration_out or (Path(out_path).parent / "grader_calibration.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(calibration_payload, indent=2, sort_keys=True), encoding="utf-8")

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score exam answers (TF-IDF / embeddings / rubric).")
    parser.add_argument("--rubrics", type=Path, default=QUESTIONS_RUBRICS_PATH)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_PATH)
    parser.add_argument("--ocr", type=Path, default=None, help="Optional ocr_outputs.csv to add OCR text sources.")
    parser.add_argument("--out", type=Path, default=AI_PREDICTIONS_PATH)
    parser.add_argument("--calibration-out", type=Path, default=None)
    parser.add_argument("--semantic-model", default="all-MiniLM-L6-v2")
    parser.add_argument(
        "--semantic-models",
        nargs="*",
        default=None,
        help="Optional list of embedding models to compare; defaults to [--semantic-model].",
    )
    parser.add_argument(
        "--include-cross-encoder",
        action="store_true",
        help="Include cached local STS-B cross-encoder scorer if available.",
    )
    parser.add_argument(
        "--include-supervised",
        action="store_true",
        help="Include dev-fitted Ridge and GBR regressors when n_dev >= 8.",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of falling back to the LSA embedding backend.",
    )
    parser.add_argument(
        "--norm-modes",
        nargs="*",
        default=list(VALID_NORM_MODES),
        choices=list(VALID_NORM_MODES),
    )
    parser.add_argument(
        "--text-sources",
        nargs="*",
        default=None,
        help="Restrict OCR text sources, e.g. --text-sources gt_text ocr_prep_tesseract",
    )
    parser.add_argument("--tau", type=float, default=None, help="Override the concept threshold (sensitivity analysis).")
    parser.add_argument("--alpha", type=float, default=None, help="Override the hybrid weight (sensitivity analysis).")
    args = parser.parse_args(argv)

    rows = run_grader(
        rubrics_path=args.rubrics,
        annotations_path=args.annotations,
        ocr_path=args.ocr,
        out_path=args.out,
        semantic_model=args.semantic_model,
        semantic_models=args.semantic_models,
        allow_fallback=not args.no_fallback,
        norm_modes=tuple(args.norm_modes),
        calibration_out=args.calibration_out,
        text_source_filter=args.text_sources,
        tau_override=args.tau,
        alpha_override=args.alpha,
        include_cross_encoder=args.include_cross_encoder,
        include_supervised=args.include_supervised,
    )
    print(f"Wrote {len(rows)} prediction rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
