"""Dev-fitted supervised regression scorers over multi-view features.

Fits interpretable linear (``supervised_ridge``) and boosted-tree
(``supervised_gbr``) regressors exclusively on ``split == 'dev'`` rows using
their ``human_score_norm`` targets.  Held-out ``test`` samples are only ever
scored once, preventing target leakage while letting Track 4 compare zero-shot
similarity against calibrated supervised ASAG grading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from src.common.config import RANDOM_SEED

MIN_SUPERVISED_SAMPLES: int = 8

FEATURE_NAMES: tuple[str, ...] = (
    "lexical_word",
    "lexical_char",
    "lexical_jaccard",
    "semantic_primary",
    "rubric_coverage",
    "negation_conflict",
    "length_ratio",
)


@dataclass(frozen=True)
class SupervisedScore:
    """Bounded prediction and feature attribution summary."""

    score: float
    kind: str
    feature_vector: dict[str, float]

    def as_evidence(self) -> dict[str, object]:
        return {
            "supervised_kind": self.kind,
            "features": {k: round(float(v), 4) for k, v in self.feature_vector.items()},
        }


def build_feature_vector(
    *,
    lexical_word: float,
    lexical_char: float,
    lexical_jaccard: float,
    semantic_primary: float,
    rubric_coverage: float,
    negation_conflict: float,
    student_text: str,
    reference_text: str,
) -> list[float]:
    """Assemble the deterministic 7-feature vector for one student/model pair."""
    student_words = len((student_text or "").split())
    ref_words = max(1, len((reference_text or "").split()))
    length_ratio = float(min(2.0, student_words / ref_words))
    return [
        float(lexical_word),
        float(lexical_char),
        float(lexical_jaccard),
        float(semantic_primary),
        float(rubric_coverage),
        float(negation_conflict),
        length_ratio,
    ]


class SupervisedRegressorScorer:
    """Wrapper for ``Ridge`` or ``GradientBoostingRegressor`` bounded to ``[0, 1]``."""

    def __init__(
        self,
        kind: Literal["ridge", "gbr"] = "ridge",
        seed: int = RANDOM_SEED,
    ) -> None:
        if kind not in ("ridge", "gbr"):
            raise ValueError(f"unknown supervised kind {kind!r}")
        self.kind = kind
        self.seed = seed
        self._estimator = None

    @property
    def scorer_id(self) -> str:
        return f"supervised_{self.kind}"

    def fit(self, features: Sequence[Sequence[float]], targets: Sequence[float]) -> "SupervisedRegressorScorer":
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < MIN_SUPERVISED_SAMPLES:
            raise ValueError(
                f"SupervisedRegressorScorer requires >= {MIN_SUPERVISED_SAMPLES} dev samples, got {len(X)}"
            )
        if self.kind == "ridge":
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=self.seed))
        else:
            estimator = GradientBoostingRegressor(
                n_estimators=60,
                max_depth=2,
                learning_rate=0.05,
                random_state=self.seed,
            )
        estimator.fit(X, y)
        self._estimator = estimator
        return self

    def predict_one(self, vector: Sequence[float]) -> SupervisedScore:
        if self._estimator is None:
            raise RuntimeError("SupervisedRegressorScorer must be fitted before scoring")
        arr = np.asarray([vector], dtype=np.float64)
        raw = float(self._estimator.predict(arr)[0])
        bounded = float(np.clip(raw, 0.0, 1.0))
        mapping = {name: float(val) for name, val in zip(FEATURE_NAMES, vector)}
        return SupervisedScore(score=bounded, kind=self.kind, feature_vector=mapping)
