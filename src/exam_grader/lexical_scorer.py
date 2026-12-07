"""Track 3 lexical baseline: TF-IDF cosine similarity (word and char).

The baseline exists to be beaten, and to be a *hard* baseline: literal lexical
overlap is exactly what a short-answer grader must go beyond for paraphrases and
for negated answers (a negated answer shares almost all content words with the
model answer).

Fit/predict hygiene
-------------------
``fit`` is called on reference texts **plus dev-split student texts only**.  The
held-out test texts are only ever transformed, never used to build the IDF, so
the reported test metrics are not inflated by test-set vocabulary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

LexicalMode = Literal["word", "char", "jaccard"]
_WORD_TOKEN_RE = re.compile(r"(?u)\b\w+\b")


@dataclass(frozen=True)
class LexicalScore:
    """A single lexical comparison plus the evidence needed to audit it."""

    similarity: float
    mode: str

    def as_evidence(self) -> dict[str, object]:
        return {"cosine": round(self.similarity, 6), "tfidf_mode": self.mode}


class LexicalScorer:
    """Lexical baseline scorers bounded to ``[0, 1]``.

    ``mode='word'``    TF-IDF 1-2 word n-grams + cosine (paraphrase-hostile).
    ``mode='char'``    TF-IDF ``char_wb`` 3-5-grams + cosine (OCR-tolerant).
    ``mode='jaccard'`` Unweighted token-set Jaccard overlap (non-IDF baseline).
    """

    def __init__(self, mode: LexicalMode = "word", sublinear_tf: bool = True) -> None:
        if mode not in ("word", "char", "jaccard"):
            raise ValueError(f"unknown lexical mode {mode!r}")
        self.mode = mode
        self.sublinear_tf = sublinear_tf
        self._vectorizer = None
        self._fitted = False
        self._row_cache: dict[str, Any] = {}

    # -- naming -----------------------------------------------------------
    @property
    def scorer_id(self) -> str:
        if self.mode == "jaccard":
            return "lexical_jaccard"
        return f"lexical_tfidf_{self.mode}"

    # -- lifecycle --------------------------------------------------------
    def fit(self, corpus: Sequence[str]) -> "LexicalScorer":
        """Fit the vectorizer on the union of reference and dev texts."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        documents = [text for text in corpus if isinstance(text, str)]
        if not documents:
            raise ValueError("LexicalScorer.fit received an empty corpus")

        if self.mode == "jaccard":
            self._vectorizer = None
            self._fitted = True
            return self

        if self.mode == "word":
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=self.sublinear_tf,
                token_pattern=r"(?u)\b\w+\b",
                min_df=1,
            )
        else:
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=self.sublinear_tf,
                min_df=1,
            )
        self._vectorizer.fit(documents)
        self._row_cache.clear()
        self._fitted = True
        return self

    def _ensure_fitted(self) -> None:
        if not self._fitted or (self.mode != "jaccard" and self._vectorizer is None):
            raise RuntimeError("LexicalScorer must be fitted before scoring")

    def warmup_texts(self, texts: Sequence[str]) -> None:
        """Batch-vectorize unique strings once so repeated scoring uses O(nnz) dot products."""
        self._ensure_fitted()
        if self.mode == "jaccard":
            return
        missing: list[str] = []
        seen: set[str] = set()
        for raw in texts:
            text = raw or ""
            if text not in self._row_cache and text not in seen:
                seen.add(text)
                missing.append(text)
        if not missing:
            return
        matrix = self._vectorizer.transform(missing)
        for idx, text in enumerate(missing):
            self._row_cache[text] = matrix[idx]

    def _ensure_fitted(self) -> None:
        if not self._fitted or (self.mode != "jaccard" and self._vectorizer is None):
            raise RuntimeError("LexicalScorer must be fitted before scoring")

    @staticmethod
    def _token_set(text: str) -> set[str]:
        return set(_WORD_TOKEN_RE.findall((text or "").lower()))

    @classmethod
    def _jaccard_pair(cls, left: str, right: str) -> float:
        a = cls._token_set(left)
        b = cls._token_set(right)
        union = a | b
        return float(len(a & b) / len(union)) if union else 0.0

    # -- scoring ----------------------------------------------------------
    def similarity(self, student_text: str, reference_text: str) -> LexicalScore:
        """Cosine (or Jaccard) similarity between one student answer and its model answer."""
        self._ensure_fitted()
        if self.mode == "jaccard":
            value = self._jaccard_pair(student_text, reference_text)
            return LexicalScore(similarity=float(np.clip(value, 0.0, 1.0)), mode=self.mode)
        left = student_text or ""
        right = reference_text or ""
        if left not in self._row_cache or right not in self._row_cache:
            self.warmup_texts([left, right])
        # TfidfVectorizer outputs L2-normalized rows when norm='l2' (default).
        value = float(self._row_cache[left].multiply(self._row_cache[right]).sum())
        return LexicalScore(similarity=float(np.clip(value, 0.0, 1.0)), mode=self.mode)

    def similarity_matrix(self, left: Sequence[str], right: Sequence[str]) -> np.ndarray:
        """Pairwise similarity matrix between two aligned text lists."""
        self._ensure_fitted()
        if self.mode == "jaccard":
            left_sets = [self._token_set(text) for text in left]
            right_sets = [self._token_set(text) for text in right]
            out = np.zeros((len(left_sets), len(right_sets)), dtype=np.float32)
            for i, a in enumerate(left_sets):
                for j, b in enumerate(right_sets):
                    union = a | b
                    out[i, j] = float(len(a & b) / len(union)) if union else 0.0
            return np.clip(out, 0.0, 1.0)
        from sklearn.metrics.pairwise import cosine_similarity

        left_matrix = self._vectorizer.transform([text or "" for text in left])
        right_matrix = self._vectorizer.transform([text or "" for text in right])
        return np.clip(cosine_similarity(left_matrix, right_matrix), 0.0, 1.0)

    def pairwise_diagonal(self, students: Sequence[str], references: Sequence[str]) -> np.ndarray:
        """Aligned similarities for ``students[i]`` vs ``references[i]``."""
        if len(students) != len(references):
            raise ValueError("pairwise_diagonal requires aligned sequences")
        self._ensure_fitted()
        if self.mode == "jaccard":
            values = [self._jaccard_pair(s, r) for s, r in zip(students, references)]
            return np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        from sklearn.metrics.pairwise import cosine_similarity

        left = self._vectorizer.transform([text or "" for text in students])
        right = self._vectorizer.transform([text or "" for text in references])
        diagonal = np.asarray(left.multiply(right).sum(axis=1)).ravel()
        left_norms = np.sqrt(np.asarray(left.multiply(left).sum(axis=1)).ravel())
        right_norms = np.sqrt(np.asarray(right.multiply(right).sum(axis=1)).ravel())
        denominator = np.where((left_norms * right_norms) == 0.0, 1.0, left_norms * right_norms)
        cosine = diagonal / denominator
        # Guard for the all-zero row case (empty text).
        return np.clip(np.nan_to_num(cosine, nan=0.0), 0.0, 1.0)


def build_lexical_scorers(corpus: Sequence[str]) -> dict[str, LexicalScorer]:
    """Fit all lexical baselines (TF-IDF word, TF-IDF char, and token Jaccard)."""
    scorers = {
        "lexical_tfidf_word": LexicalScorer(mode="word"),
        "lexical_tfidf_char": LexicalScorer(mode="char"),
        "lexical_jaccard": LexicalScorer(mode="jaccard"),
    }
    for scorer in scorers.values():
        scorer.fit(corpus)
    return scorers
