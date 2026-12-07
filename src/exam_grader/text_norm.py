"""Meaning-preserving text standardization for exam answers (SO2 / H2).

Two modes exist, on purpose:

``meaning_preserving``
    Repairs OCR/handwriting artefacts that carry **no meaning** (hyphenated line
    wraps, curly quotes, spaced punctuation, guarded digit/letter confusions such
    as ``virtua1`` -> ``virtual``) while guaranteeing that negations, numbers,
    units and technical terms survive verbatim.  The negation guarantee is
    enforced programmatically: if a repair would remove a negation token the
    repair is rejected.

``naive``
    The ablation arm from the plan: lowercase, strip punctuation and blindly
    remove stopwords.  ``sklearn``'s English stopword list contains *not, no,
    never, none, neither, nor, without, cannot*, so this mode deletes exactly
    the tokens that decide whether an answer is correct or inverted.  That is
    what makes H2 testable rather than rhetorical.

Neither mode uses labels, scores or the rubric weights, so no supervision leaks
into the text pipeline.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

from src.common.config import NEGATION_TOKENS

# Characters that OCR-friendly normalisation should canonicalise.
_TRANSLATION_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2009": " ",
        "\u200b": "",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u00d7": "x",
    }
)

_HTML_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HYPHEN_WRAP = re.compile(r"(\w)-\s*\n\s*(\w)")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?%)\]])")
_SPACE_AFTER_OPEN = re.compile(r"([(\[])\s+")
_REPEATED_PUNCT = re.compile(r"([,.;:!?])\1{2,}")
_WHITESPACE = re.compile(r"\s+")
_PUNCTUATION = re.compile(r"[^\w\s]")
# A token may start with a letter and contain digits ("virtua1", "log2") so that
# OCR digit/letter confusions inside words are visible to the repair step.
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9']*|\d+(?:\.\d+)?")

# Digit -> letter confusions that handwriting OCR actually produces.  Ordered so
# that the most likely repair is attempted first.
_DIGIT_LETTER_CANDIDATES: dict[str, tuple[str, ...]] = {
    "0": ("o",),
    "1": ("l", "i"),
    "2": ("z",),
    "5": ("s",),
    "6": ("b", "g"),
    "8": ("b",),
    "9": ("g",),
}

# Tokens that must never be rewritten, even if a repair candidate exists.
_PROTECTED_NUMERIC_PATTERN = re.compile(r"\d+(?:\.\d+)?")
_UNIT_TOKENS = {"log2", "o(n)", "o(log", "log", "log10", "n", "ms", "kb", "mb"}
_IMPLICIT_INVERSION_CUES: tuple[str, ...] = (
    "fails to",
    "failed to",
    "unable to",
    "impossible to",
    "already present",
    "already stored",
    "already loaded",
    "already in ram",
    "already in memory",
)


@dataclass(frozen=True)
class NormalizationReport:
    """Auditable summary of what a normalisation pass did to one text."""

    mode: str
    input_length: int
    output_length: int
    negations_input: tuple[str, ...]
    negations_output: tuple[str, ...]
    repairs: tuple[tuple[str, str], ...]

    @property
    def negations_preserved(self) -> bool:
        return set(self.negations_input).issubset(set(self.negations_output))


def negations_in(text: str) -> tuple[str, ...]:
    """Return the negation tokens present in ``text`` (deterministic order)."""
    lowered = (text or "").lower().replace("\u2019", "'")
    found: list[str] = []
    for token in NEGATION_TOKENS:
        if token == "n't":
            if "n't" in lowered:
                found.append(token)
            continue
        if re.search(rf"\b{re.escape(token)}\b", lowered):
            found.append(token)
    return tuple(found)


def implicit_inversion_cues(text: str) -> tuple[str, ...]:
    """Return multi-word phrases that invert polarity without explicit negation tokens."""
    lowered = _WHITESPACE.sub(" ", _HTML_BR.sub(" ", (text or "").lower().replace("\u2019", "'")))
    return tuple(cue for cue in _IMPLICIT_INVERSION_CUES if re.search(rf"\b{re.escape(cue)}\b", lowered))


def build_domain_vocabulary(
    reference_texts: Iterable[str],
    extra_terms: Sequence[str] = (),
) -> frozenset[str]:
    """Build the guarded vocabulary used to license OCR digit/letter repairs.

    Only tokens that actually occur in the model answers, rubric descriptions or
    question texts are eligible, which keeps the repair conservative: a token is
    "corrected" only if the corrected form is a known domain word.
    """
    vocabulary: set[str] = set()
    for text in reference_texts:
        for token in _TOKEN.findall((text or "").lower()):
            vocabulary.add(token)
    for term in extra_terms:
        for token in _TOKEN.findall((term or "").lower()):
            vocabulary.add(token)
    return frozenset(vocabulary)


def _repair_token(token: str, vocabulary: frozenset[str]) -> tuple[str, bool]:
    """Attempt a single guarded digit->letter repair. Returns (token, changed)."""
    lowered = token.lower()
    if lowered in vocabulary or not any(char.isdigit() for char in lowered):
        return token, False
    if _PROTECTED_NUMERIC_PATTERN.fullmatch(lowered) or lowered in _UNIT_TOKENS:
        return token, False

    for position, char in enumerate(lowered):
        candidates = _DIGIT_LETTER_CANDIDATES.get(char)
        if not candidates:
            continue
        for letter in candidates:
            candidate = lowered[:position] + letter + lowered[position + 1 :]
            if candidate in vocabulary:
                return candidate, True
    return token, False


def repair_ocr_artifacts(
    text: str, vocabulary: frozenset[str] | None
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Rewrite digit/letter OCR confusions that map onto known domain words."""
    if not vocabulary:
        return text, ()

    repairs: list[tuple[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        repaired, changed = _repair_token(original, vocabulary)
        if changed:
            repairs.append((original, repaired))
            return repaired
        return original

    return _TOKEN.sub(replace, text), tuple(repairs)


def _basic_clean(text: str) -> str:
    """Unicode/quote/hyphen/whitespace canonicalisation shared by both modes."""
    value = unicodedata.normalize("NFKC", text or "")
    value = value.translate(_TRANSLATION_TABLE)
    value = _HTML_BR.sub("\n", value)
    value = _HYPHEN_WRAP.sub(r"\1\2", value)      # "page-\nfault" -> "pagefault"
    value = value.replace("\r", "\n").replace("\n", " ")
    value = _SPACE_BEFORE_PUNCT.sub(r"\1", value)
    value = _SPACE_AFTER_OPEN.sub(r"\1", value)
    value = _REPEATED_PUNCT.sub(r"\1", value)
    return _WHITESPACE.sub(" ", value).strip()


def _naive(text: str) -> str:
    """The ablation arm: lowercase, strip punctuation, remove stopwords."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    lowered = _PUNCTUATION.sub(" ", _basic_clean(text).lower())
    tokens = [token for token in lowered.split() if token and token not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def standardize(
    text: str,
    mode: str = "meaning_preserving",
    vocabulary: frozenset[str] | None = None,
) -> tuple[str, NormalizationReport]:
    """Standardise ``text`` and return the result plus an audit report."""
    if mode not in ("meaning_preserving", "naive"):
        raise ValueError(f"unknown norm_mode {mode!r}")

    original = text or ""
    negations_before = negations_in(original)
    cleaned = _basic_clean(original)

    repairs: tuple[tuple[str, str], ...] = ()
    if mode == "meaning_preserving":
        cleaned, repairs = repair_ocr_artifacts(cleaned, vocabulary)
        # Hard guarantee: a repair can never silently delete a negation.
        if negations_in(cleaned) != negations_before:
            cleaned = _basic_clean(original)
            repairs = ()
        output = cleaned
    else:
        output = _naive(original)

    report = NormalizationReport(
        mode=mode,
        input_length=len(original),
        output_length=len(output),
        negations_input=negations_before,
        negations_output=negations_in(output),
        repairs=repairs,
    )
    return output, report


def standardize_batch(
    texts: Sequence[str],
    mode: str = "meaning_preserving",
    vocabulary: frozenset[str] | None = None,
) -> list[str]:
    """Vectorised convenience wrapper used by the scorer fit/predict passes."""
    return [standardize(text, mode=mode, vocabulary=vocabulary)[0] for text in texts]


def negation_survival_rate(pairs: Iterable[tuple[str, str]]) -> float:
    """Share of source texts whose negations all survive normalisation.

    Used by the ablation table: the naive mode should score 0.0 on negated
    answers by construction, and that is the effect H2 measures.
    """
    pairs = list(pairs)
    if not pairs:
        return 0.0
    survived = 0
    for before, after in pairs:
        if set(negations_in(before)).issubset(set(negations_in(after))):
            survived += 1
    return survived / float(len(pairs))


def split_clauses(text: str, min_tokens: int = 2) -> list[str]:
    """Split a student answer into clause-sized units for concept matching.

    Sentence- and clause-level units are used (instead of the whole answer)
    because rubric concepts are local claims; a correct concept elsewhere in a
    long answer should not rescue an unrelated clause, and a negation is scoped
    to the clause that contains it.
    """
    value = _basic_clean(text)
    if not value:
        return []
    parts = re.split(r"(?<=[.;!?])\s+|\s*(?:,|;|\band\b|\bbut\b|\bwhile\b|\bwhereas\b)\s*", value)
    clauses: list[str] = []
    for part in parts:
        part = part.strip(" ,.;")
        if len(part.split()) >= min_tokens:
            clauses.append(part)
    if not clauses and value.strip():
        clauses.append(value.strip())
    return clauses
