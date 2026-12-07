"""Track 3 semantic similarity with a pluggable local embedding backend.

Two backends implement the same ``EmbeddingBackend`` contract:

``SentenceTransformerBackend``
    The plan's primary choice: ``all-MiniLM-L6-v2`` (or ``BAAI/bge-base-en-v1.5``)
    encoded locally with ``normalize_embeddings=True``.  No text leaves the
    machine.

``LsaBackend``
    Deterministic offline fallback used when torch / sentence-transformers are
    not installed (or the weights cannot be downloaded).  It builds a
    word 1-2gram + char 3-5gram TF-IDF space, projects it to 128 latent
    dimensions with TruncatedSVD (LSA) and L2-normalises the result.  This is a
    genuine distributional semantic space, not a stub: it captures synonymy that
    raw TF-IDF cosine misses, but it is weaker than MiniLM, and the technical
    report labels every number produced with it accordingly.

The scorer id written into ``ai_predictions.csv`` always names the backend that
actually ran (``semantic_minilm`` vs ``semantic_lsa_svd``), so a consumer can
never mistake a fallback for the transformer.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

DEFAULT_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/stsb-TinyBERT-L-4"
LSA_DIMENSIONS = 128
LSA_SEED = 42


def short_model_id(model_name: str) -> str:
    """Compact, contract-safe slug for a Hugging Face model id or LSA backend."""
    mapping = {
        "all-minilm-l6-v2": "minilm",
        "sentence-transformers/all-minilm-l6-v2": "minilm",
        "all-minilm-l12-v2": "minilm_l12",
        "sentence-transformers/all-minilm-l12-v2": "minilm_l12",
        "all-mpnet-base-v2": "mpnet",
        "sentence-transformers/all-mpnet-base-v2": "mpnet",
        "baai/bge-base-en-v1.5": "bge_base",
        "baai/bge-small-en-v1.5": "bge_small",
        "cross-encoder/stsb-tinybert-l-4": "stsb_tinybert",
        "lsa": "lsa_svd",
        "lsa_svd": "lsa_svd",
        "semantic_lsa_svd": "lsa_svd",
    }
    lowered = model_name.lower()
    if lowered in mapping:
        return mapping[lowered]
    slug = "".join(char if char.isalnum() else "_" for char in lowered).strip("_")
    return slug[:32] or hashlib.sha1(model_name.encode()).hexdigest()[:8]


def _has_cached_hf_model(model_name: str) -> bool:
    """True if local HF weights already exist in cache (prevents slow network hangs)."""
    local_path = model_name
    try:
        from pathlib import Path

        if Path(local_path).exists():
            return True
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=model_name, filename="config.json")
        if cached is not None:
            return True
        # Sentence-transformers often resolve unqualified names under sentence-transformers/
        if "/" not in model_name:
            cached_st = try_to_load_from_cache(
                repo_id=f"sentence-transformers/{model_name}", filename="config.json"
            )
            return cached_st is not None
    except Exception:
        return False
    return False


class EmbeddingBackend(ABC):
    """Minimal contract required by the semantic and rubric scorers."""

    name: str = "base"
    kind: str = "abstract"

    @abstractmethod
    def fit(self, corpus: Sequence[str]) -> "EmbeddingBackend":
        """Prepare the vector space (no-op for pretrained transformers)."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(n, d)`` float32 matrix of L2-normalised vectors."""

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """True when this backend can be constructed here."""

    def describe(self) -> dict[str, object]:
        return {"backend": self.name, "kind": self.kind}


class SentenceTransformerBackend(EmbeddingBackend):
    """Local sentence-transformers encoder (MiniLM / BGE)."""

    kind = "sentence_transformer"

    def __init__(
        self,
        model_name: str = DEFAULT_TRANSFORMER_MODEL,
        device: str = "cpu",
        local_files_only: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.name = short_model_id(model_name)
        self.local_files_only = local_files_only
        self._model = None
        self._cache: dict[str, np.ndarray] = {}

    @classmethod
    def is_available(cls) -> bool:
        try:
            import sentence_transformers  # noqa: F401
            import torch  # noqa: F401
        except Exception:
            return False
        return True

    def fit(self, corpus: Sequence[str]) -> "SentenceTransformerBackend":
        return self

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, object] = {"device": self.device}
        if self.local_files_only is not None:
            kwargs["local_files_only"] = self.local_files_only
        elif _has_cached_hf_model(self.model_name):
            kwargs["local_files_only"] = True
        self._model = SentenceTransformer(self.model_name, **kwargs)

    def warmup_texts(self, texts: Sequence[str]) -> None:
        """Batch-encode unique texts once into the in-memory vector cache."""
        missing: list[str] = []
        seen: set[str] = set()
        for raw in texts:
            text = raw or ""
            if text not in self._cache and text not in seen:
                seen.add(text)
                missing.append(text)
        if not missing:
            return
        self._ensure_model()
        assert self._model is not None
        vectors = self._model.encode(
            missing,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        for text, vec in zip(missing, arr):
            self._cache[text] = vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        normalized = [text or "" for text in texts]
        self.warmup_texts(normalized)
        return np.vstack([self._cache[text] for text in normalized]).astype(np.float32, copy=False)

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "kind": self.kind,
            "model_id": self.model_name,
            "device": self.device,
        }


class LsaBackend(EmbeddingBackend):
    """Deterministic LSA (TF-IDF -> TruncatedSVD -> L2) offline fallback."""

    kind = "lsa_svd"
    name = "lsa_svd"

    def __init__(self, n_components: int = LSA_DIMENSIONS, seed: int = LSA_SEED) -> None:
        self.n_components = n_components
        self.seed = seed
        self._pipeline = None
        self._cache: dict[str, np.ndarray] = {}

    @classmethod
    def is_available(cls) -> bool:
        return True

    def fit(self, corpus: Sequence[str]) -> "LsaBackend":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion, make_pipeline
        from sklearn.preprocessing import Normalizer

        documents = [text if isinstance(text, str) else "" for text in corpus]
        if len(documents) < 3:
            raise ValueError("LsaBackend needs at least 3 documents to fit")

        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b",
                        min_df=1,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
            ]
        )
        # The SVD rank is bounded by the corpus size and the feature count, so
        # small dev corpora degrade gracefully to a lower-dimensional space.
        features.fit(documents)
        n_features = int(features.transform(documents).shape[1])
        max_rank = max(1, min(self.n_components, len(documents) - 1, n_features - 1))

        self._pipeline = make_pipeline(
            features,
            TruncatedSVD(n_components=max_rank, random_state=self.seed),
            Normalizer(copy=False),
        )
        self._pipeline.fit(documents)
        self._cache.clear()
        return self

    def warmup_texts(self, texts: Sequence[str]) -> None:
        if self._pipeline is None:
            raise RuntimeError("LsaBackend must be fitted before encoding")
        missing: list[str] = []
        seen: set[str] = set()
        for raw in texts:
            text = raw if isinstance(raw, str) else ""
            if text not in self._cache and text not in seen:
                seen.add(text)
                missing.append(text)
        if not missing:
            return
        vectors = self._pipeline.transform(missing)
        arr = np.asarray(vectors, dtype=np.float32)
        for text, vec in zip(missing, arr):
            self._cache[text] = vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        normalized = [text if isinstance(text, str) else "" for text in texts]
        self.warmup_texts(normalized)
        return np.vstack([self._cache[text] for text in normalized]).astype(np.float32, copy=False)

    def describe(self) -> dict[str, object]:
        return {"backend": self.name, "kind": self.kind, "dimensions": self.n_components}


def build_embedding_backend(
    preferred_model: str = DEFAULT_TRANSFORMER_MODEL,
    allow_fallback: bool = True,
) -> EmbeddingBackend:
    """Construct the best available backend, falling back to LSA when allowed."""
    if preferred_model.lower() in ("lsa", "lsa_svd", "semantic_lsa_svd"):
        return LsaBackend()
    if SentenceTransformerBackend.is_available():
        backend = SentenceTransformerBackend(preferred_model)
        try:
            # Touch the model so a missing weight download fails here, not halfway
            # through a 10k-row prediction pass.
            backend.encode(["warmup"])
            return backend
        except Exception:
            if not allow_fallback:
                raise
    if not allow_fallback:
        raise RuntimeError("no embedding backend available and fallback is disabled")
    return LsaBackend()


@dataclass(frozen=True)
class SemanticScore:
    """Cosine similarity against a reference text plus backend provenance."""

    similarity: float
    backend: str

    def as_evidence(self) -> dict[str, object]:
        return {"cosine": round(self.similarity, 6), "backend": self.backend}


class SemanticScorer:
    """Cosine similarity between student answers and model answers."""

    def __init__(self, backend: EmbeddingBackend | None = None) -> None:
        self.backend = backend or build_embedding_backend()
        self._fitted = False

    @property
    def scorer_id(self) -> str:
        return f"semantic_{self.backend.name}"

    def fit(self, corpus: Sequence[str]) -> "SemanticScorer":
        self.backend.fit(corpus)
        self._fitted = True
        return self

    def _ensure_fitted(self) -> None:
        if not self._fitted:
            # Transformer backends need no corpus, but calling fit keeps the
            # lifecycle uniform and the LSA fallback correct.
            self.fit([])

    def score(self, student_text: str, reference_text: str) -> SemanticScore:
        self._ensure_fitted()
        vectors = self.backend.encode([student_text or "", reference_text or ""])
        value = float(np.dot(vectors[0], vectors[1]))
        return SemanticScore(similarity=float(np.clip(value, 0.0, 1.0)), backend=self.backend.name)

    def similarity_matrix(self, left: Sequence[str], right: Sequence[str]) -> np.ndarray:
        """Cosine matrix ``(len(left), len(right))`` in ``[0, 1]``."""
        if not left or not right:
            return np.zeros((len(left), len(right)), dtype=np.float32)
        self._ensure_fitted()
        left_vectors = self.backend.encode(left)
        right_vectors = self.backend.encode(right)
        matrix = left_vectors @ right_vectors.T
        return np.clip(np.nan_to_num(matrix, nan=0.0), 0.0, 1.0)

    def similarity_to_many(self, student_text: str, references: Sequence[str]) -> np.ndarray:
        """Similarity of one answer against several references (rubric concepts)."""
        if not references:
            return np.zeros(0, dtype=np.float32)
        return self.similarity_matrix([student_text], references)[0]

    def describe(self) -> dict[str, object]:
        payload = {"scorer": self.scorer_id}
        payload.update(self.backend.describe())
        return payload


class CrossEncoderScorer:
    """Local pairwise cross-encoder semantic textual similarity scorer ([0, 1])."""

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        device: str = "cpu",
        local_files_only: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        self.name = short_model_id(model_name)
        self._model = None
        self._pair_cache: dict[tuple[str, str], float] = {}

    @property
    def scorer_id(self) -> str:
        return f"cross_encoder_{self.name}"

    @classmethod
    def is_available(cls, model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> bool:
        try:
            import sentence_transformers  # noqa: F401
            import torch  # noqa: F401
        except Exception:
            return False
        return _has_cached_hf_model(model_name)

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder

        kwargs: dict[str, object] = {"device": self.device}
        if self.local_files_only is not None:
            kwargs["local_files_only"] = self.local_files_only
        elif _has_cached_hf_model(self.model_name):
            kwargs["local_files_only"] = True
        self._model = CrossEncoder(self.model_name, **kwargs)

    def warmup_pairs(self, pairs: Sequence[tuple[str, str]]) -> None:
        missing: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for left, right in pairs:
            key = (left or "", right or "")
            if key not in self._pair_cache and key not in seen:
                seen.add(key)
                missing.append(key)
        if not missing:
            return
        self._ensure_model()
        assert self._model is not None
        scores = self._model.predict(missing, batch_size=64, show_progress_bar=False)
        for pair, value in zip(missing, np.asarray(scores, dtype=np.float32).ravel()):
            self._pair_cache[pair] = float(np.clip(value, 0.0, 1.0))

    def score(self, student_text: str, reference_text: str) -> SemanticScore:
        key = (student_text or "", reference_text or "")
        self.warmup_pairs([key])
        return SemanticScore(similarity=self._pair_cache[key], backend=self.name)

    def describe(self) -> dict[str, object]:
        return {
            "scorer": self.scorer_id,
            "kind": "cross_encoder",
            "model_id": self.model_name,
            "device": self.device,
        }


def available_backends() -> dict[str, bool]:
    """Backend availability table for the CLI and the report."""
    return {
        "sentence_transformer": SentenceTransformerBackend.is_available(),
        "cross_encoder": CrossEncoderScorer.is_available(),
        "lsa_svd": LsaBackend.is_available(),
    }
