"""Track 2 metrics: exact CER/WER with edit-operation breakdown.

Implemented from scratch (rather than delegating to ``jiwer``) so that the
substitution / deletion / insertion counts reported in the technical report are
auditable and so that Track 2 has no hard dependency beyond numpy/scipy.

Normalisation policy (documented because CER/WER are meaningless without it):

* Character level: text is lowercased, Unicode NFC-normalised, and all
  whitespace is collapsed to single spaces.  Punctuation is *kept* (dropping it
  would hide the most common handwriting OCR defect).
* Word level: text is lowercased, punctuation stripped, and split on
  whitespace.  This matches the standard ``jiwer.wer`` convention.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

import numpy as np

# Deterministic bootstrap settings shared with Track 4.
BOOTSTRAP_RESAMPLES: int = 2000
BOOTSTRAP_SEED: int = 42


@dataclass(frozen=True)
class EditStats:
    """Edit distance plus an explicit operation breakdown."""

    distance: int
    substitutions: int
    deletions: int
    insertions: int
    ref_length: int
    hyp_length: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def normalise_text(text: str) -> str:
    """Case/Unicode/whitespace normalisation used before character alignment."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFC", str(text)).lower()
    return " ".join(value.replace("\r", " ").replace("\n", " ").split())


def tokenize_words(text: str) -> list[str]:
    """Lowercase, strip punctuation, and split on whitespace (WER convention)."""
    normalised = normalise_text(text)
    cleaned: list[str] = []
    buffer: list[str] = []
    for char in normalised:
        if char.isalnum() or char in {"'", "-"}:
            buffer.append(char)
        elif buffer:
            cleaned.append("".join(buffer))
            buffer = []
    if buffer:
        cleaned.append("".join(buffer))
    return cleaned


def edit_stats(reference: Sequence[str], hypothesis: Sequence[str]) -> EditStats:
    """Compute Levenshtein distance with an aligned operation breakdown.

    Tie-breaking is fixed (substitution > deletion > insertion) so repeated runs
    on the same strings always produce identical counts.
    """
    ref_len, hyp_len = len(reference), len(hypothesis)
    # cost[i][j] = edit distance between reference[:i] and hypothesis[:j]
    cost = [[0] * (hyp_len + 1) for _ in range(ref_len + 1)]
    for i in range(ref_len + 1):
        cost[i][0] = i
    for j in range(hyp_len + 1):
        cost[0][j] = j

    for i in range(1, ref_len + 1):
        ref_token = reference[i - 1]
        row, previous_row = cost[i], cost[i - 1]
        for j in range(1, hyp_len + 1):
            if ref_token == hypothesis[j - 1]:
                row[j] = previous_row[j - 1]
                continue
            row[j] = 1 + min(previous_row[j - 1], previous_row[j], row[j - 1])

    substitutions = deletions = insertions = 0
    i, j = ref_len, hyp_len
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            i, j = i - 1, j - 1
            continue
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1:
            substitutions += 1
            i, j = i - 1, j - 1
            continue
        if i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            deletions += 1
            i -= 1
            continue
        if j > 0 and cost[i][j] == cost[i][j - 1] + 1:
            insertions += 1
            j -= 1
            continue
        # Defensive: unreachable for a well-formed DP table.
        break

    return EditStats(
        distance=cost[ref_len][hyp_len],
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        ref_length=ref_len,
        hyp_length=hyp_len,
    )


def character_edit_stats(reference_text: str, hypothesis_text: str) -> EditStats:
    """Character-level edit statistics on normalised text."""
    return edit_stats(list(normalise_text(reference_text)), list(normalise_text(hypothesis_text)))


def word_edit_stats(reference_text: str, hypothesis_text: str) -> EditStats:
    """Word-level edit statistics on the standard WER tokenisation."""
    return edit_stats(tokenize_words(reference_text), tokenize_words(hypothesis_text))


def error_rate(stats: EditStats) -> float:
    """Rate with the standard convention for an empty reference.

    * empty reference + empty hypothesis -> ``0.0``
    * empty reference + non-empty hypothesis -> one full insertion per token
      (i.e. ``hyp_length``), never ``inf``, so that averages stay finite.
    """
    if stats.ref_length == 0:
        return 0.0 if stats.hyp_length == 0 else float(stats.hyp_length)
    return stats.distance / float(stats.ref_length)


def character_error_rate(reference_text: str, hypothesis_text: str) -> float:
    return error_rate(character_edit_stats(reference_text, hypothesis_text))


def word_error_rate(reference_text: str, hypothesis_text: str) -> float:
    return error_rate(word_edit_stats(reference_text, hypothesis_text))


from src.common.stats import (  # noqa: F401
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    bootstrap_ci_mean,
    cohens_d_paired,
    descriptive,
    holm_adjust,
    paired_wilcoxon,
)

# ---------------------------------------------------------------------------
# Aggregation helpers (re-exported from src.common.stats for backward compat)
# ---------------------------------------------------------------------------
