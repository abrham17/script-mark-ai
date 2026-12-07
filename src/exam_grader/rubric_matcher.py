"""Track 3 rubric concept matching and bounded hybrid scoring (SO5 / H4).

Design
------
1. Split the answer into clause-sized units (:func:`text_norm.split_clauses`) so
   a negation is scoped to the claim it belongs to.
2. Score every clause against every rubric concept description with the shared
   semantic backend, and keep the best-matching clause per concept.
3. Reject a concept whose best clause has the **opposite negation polarity** to
   an affirmative concept description.  This is the mechanism that stops
   "page tables do not map virtual addresses" from earning the mapping concept
   it lexically resembles.
4. Weighted coverage: ``S_rubric = sum(w_c * matched_c)`` with weights summing
   to 1.0 (guaranteed by the schema validator).
5. Hybrid score: ``S_comb = clip(alpha*S_sem + (1-alpha)*S_rubric, 0, 1)``.

``tau`` (concept threshold) and ``alpha`` (hybrid weight) are calibrated on
``split == 'dev'`` only, and the chosen values plus the dev objective curve are
written to ``results/grader_calibration.json`` so the report can cite them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from src.common.config import DEFAULT_CONCEPT_THRESHOLD, DEFAULT_HYBRID_ALPHA

from .text_norm import implicit_inversion_cues, negations_in, split_clauses

# 0.05..0.95. The floor matters: a compressed embedding space (LSA on a small
# corpus) produces concept/clause similarities in the 0.15-0.45 band, and a
# 0.20 floor silently truncates calibration.
TAU_GRID: tuple[float, ...] = tuple(round(0.05 + 0.01 * step, 2) for step in range(91))  # 0.05..0.95

# Calibration needs evidence. With only a handful of dev answers the F1-optimal
# threshold is selected by ties and idiosyncrasies rather than signal, so the
# caller must fall back to the documented defaults below these minima.
MIN_TAU_OBSERVATIONS: int = 10
MIN_ALPHA_SAMPLES: int = 5
ALPHA_GRID: tuple[float, ...] = tuple(round(0.05 * step, 2) for step in range(21))       # 0.00..1.00
NEGATION_PENALTY: float = 0.50


@dataclass(frozen=True)
class ConceptDecision:
    """Per-concept detection outcome with the evidence a human can audit."""

    concept_id: str
    similarity: float
    matched: bool
    negation_conflict: bool
    best_clause: str

    def as_evidence(self) -> dict[str, object]:
        return {
            "similarity": round(self.similarity, 6),
            "matched": int(self.matched),
            "negation_conflict": int(self.negation_conflict),
            "clause": self.best_clause[:120],
        }


@dataclass
class RubricResult:
    """Rubric coverage, semantic score and combined score for one answer."""

    decisions: list[ConceptDecision]
    rubric_score: float
    semantic_score: float
    combined_score: float
    alpha: float
    tau: float
    n_clauses: int

    @property
    def concept_map(self) -> dict[str, int]:
        return {decision.concept_id: int(decision.matched) for decision in self.decisions}

    def as_evidence(self) -> dict[str, object]:
        return {
            "semantic": round(self.semantic_score, 6),
            "rubric": round(self.rubric_score, 6),
            "combined": round(self.combined_score, 6),
            "alpha": self.alpha,
            "tau": self.tau,
            "n_clauses": self.n_clauses,
            "concepts": {decision.concept_id: decision.as_evidence() for decision in self.decisions},
        }


class RubricMatcher:
    """Concept detection and weighted rubric coverage for a single question."""

    def __init__(
        self,
        semantic_scorer,
        tau: float = DEFAULT_CONCEPT_THRESHOLD,
        alpha: float = DEFAULT_HYBRID_ALPHA,
        negation_penalty: float = NEGATION_PENALTY,
    ) -> None:
        self.semantic_scorer = semantic_scorer
        self.tau = float(tau)
        self.alpha = float(alpha)
        self.negation_penalty = float(negation_penalty)

    # -- concept detection ------------------------------------------------
    def match_concepts(
        self, student_text: str, concepts: Sequence[dict[str, object]]
    ) -> list[ConceptDecision]:
        clauses = split_clauses(student_text)
        if not clauses:
            return [
                ConceptDecision(
                    concept_id=str(concept["concept_id"]),
                    similarity=0.0,
                    matched=False,
                    negation_conflict=False,
                    best_clause="",
                )
                for concept in concepts
            ]

        descriptions = [str(concept["description"]) for concept in concepts]
        matrix = self.semantic_scorer.similarity_matrix(clauses, descriptions)  # (clauses, concepts)

        decisions: list[ConceptDecision] = []
        for index, concept in enumerate(concepts):
            similarities = matrix[:, index]
            best_index = int(np.argmax(similarities))
            best_clause = clauses[best_index]
            similarity = float(similarities[best_index])

            description_negated = bool(negations_in(descriptions[index]))
            clause_negated = bool(negations_in(best_clause))
            desc_implicit = set(implicit_inversion_cues(descriptions[index]))
            clause_implicit = set(implicit_inversion_cues(best_clause))
            # Enforce symmetric polarity consistency: a negated rubric concept
            # matched by an affirmative clause (or vice versa) conflicts, as does
            # an affirmative concept matched by an implicit inversion cue.
            explicit_conflict = description_negated != clause_negated
            implicit_conflict = (not description_negated) and bool(clause_implicit - desc_implicit)
            conflict = explicit_conflict or implicit_conflict

            effective = similarity * (1.0 - self.negation_penalty) if conflict else similarity
            matched = (not conflict) and (effective >= self.tau)
            decisions.append(
                ConceptDecision(
                    concept_id=str(concept["concept_id"]),
                    similarity=round(effective, 6),
                    matched=matched,
                    negation_conflict=conflict,
                    best_clause=best_clause,
                )
            )
        return decisions

    # -- scoring ----------------------------------------------------------
    def score(
        self,
        student_text: str,
        concepts: Sequence[dict[str, object]],
        semantic_similarity: float,
    ) -> RubricResult:
        decisions = self.match_concepts(student_text, concepts)
        weights = {str(concept["concept_id"]): float(concept["weight"]) for concept in concepts}
        rubric_score = sum(weights[decision.concept_id] * float(decision.matched) for decision in decisions)
        rubric_score = float(np.clip(rubric_score, 0.0, 1.0))
        combined = float(
            np.clip(
                self.alpha * float(semantic_similarity) + (1.0 - self.alpha) * rubric_score,
                0.0,
                1.0,
            )
        )
        return RubricResult(
            decisions=decisions,
            rubric_score=rubric_score,
            semantic_score=float(np.clip(semantic_similarity, 0.0, 1.0)),
            combined_score=combined,
            alpha=self.alpha,
            tau=self.tau,
            n_clauses=len(split_clauses(student_text)),
        )


# ---------------------------------------------------------------------------
# Dev-split calibration
# ---------------------------------------------------------------------------


@dataclass
class ConceptObservation:
    """One (similarity, conflict, gold label) triple collected on dev data."""

    similarity: float
    negation_conflict: bool
    label: int


@dataclass
class ThresholdCalibration:
    tau: float
    f1: float
    precision: float
    recall: float
    curve: list[dict[str, float]] = field(default_factory=list)


def _concept_prf(
    observations: Iterable[ConceptObservation], tau: float
) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for observation in observations:
        predicted = int((not observation.negation_conflict) and observation.similarity >= tau)
        if predicted and observation.label:
            tp += 1
        elif predicted and not observation.label:
            fp += 1
        elif not predicted and observation.label:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def calibrate_threshold(observations: Sequence[ConceptObservation]) -> ThresholdCalibration:
    """Pick ``tau`` maximising micro concept F1 on dev; ties prefer a higher tau."""
    observations = list(observations)
    if not observations:
        return ThresholdCalibration(DEFAULT_CONCEPT_THRESHOLD, 0.0, 0.0, 0.0, [])

    best = ThresholdCalibration(DEFAULT_CONCEPT_THRESHOLD, -1.0, 0.0, 0.0, [])
    for tau in TAU_GRID:
        precision, recall, f1 = _concept_prf(observations, tau)
        best.curve.append({"tau": tau, "precision": precision, "recall": recall, "f1": f1})
        if f1 > best.f1 + 1e-12 or (abs(f1 - best.f1) <= 1e-12 and tau > best.tau):
            best = ThresholdCalibration(tau, f1, precision, recall, best.curve)
    return best


@dataclass
class AlphaCalibration:
    alpha: float
    mae: float
    curve: list[dict[str, float]] = field(default_factory=list)


def calibrate_alpha(
    semantic_rubric_human: Sequence[tuple[float, float, float]],
) -> AlphaCalibration:
    """Pick the hybrid weight ``alpha`` minimising dev MAE.

    ``semantic_rubric_human`` holds ``(S_sem, S_rubric, human_norm)`` per dev
    sample.  Ties prefer the smaller alpha (more weight on the auditable rubric
    coverage, which is the safer of the two signals for a grading system).
    """
    rows = list(semantic_rubric_human)
    if not rows:
        return AlphaCalibration(DEFAULT_HYBRID_ALPHA, math.nan, [])

    best = AlphaCalibration(DEFAULT_HYBRID_ALPHA, math.inf, [])
    for alpha in ALPHA_GRID:
        errors = [
            abs(float(np.clip(alpha * semantic + (1 - alpha) * rubric, 0.0, 1.0)) - human)
            for semantic, rubric, human in rows
        ]
        mae = float(np.mean(errors))
        best.curve.append({"alpha": alpha, "mae": mae})
        if mae < best.mae - 1e-12:
            best = AlphaCalibration(alpha, mae, best.curve)
    return best
