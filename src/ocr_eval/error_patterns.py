"""Track 2 OCR defect taxonomy: systematic, measurable handwriting failure modes.

Each detector is a deterministic string-level rule over ``(gt_text, hypothesis)``
pairs.  The taxonomy follows the plan's four named defect families and adds
"false negation insertion", which is the mirror image of a negation drop and is
what makes an incorrect answer look correct downstream in Track 3:

* ``negation_drop``     - a negation present in the transcript is missing.
* ``negation_insert``   - the OCR output invented a negation.
* ``numeric_corruption``- a number/unit in the transcript is missing or altered.
* ``token_split``       - one reference token became two tokens ("pagefault" -> "page fault").
* ``token_merge``       - two reference tokens became one ("page fault" -> "pagefault").
* ``content_omission``  - a whole clause/sentence has no lexical support in the output.
* ``empty_output``      - the engine returned nothing for the image.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Iterable

from src.common.config import NEGATION_TOKENS

SUPPORTED_DEFECTS: tuple[str, ...] = (
    "negation_drop",
    "negation_insert",
    "numeric_corruption",
    "token_split",
    "token_merge",
    "content_omission",
    "empty_output",
)

NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
CLAUSE_SPLIT_PATTERN = re.compile(r"[.;!?]|\bbut\b|\bhowever\b|\bbecause\b", re.IGNORECASE)

# Tokens shorter than this are ignored by split/merge detection (they generate
# mostly false positives, e.g. "a" + "n" == "an").
MIN_SPLIT_TOKEN_LENGTH = 5


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", (text or "").lower())


def _negations(text: str) -> list[str]:
    lowered = (text or "").lower().replace("\u2019", "'")
    found: list[str] = []
    for token in NEGATION_TOKENS:
        if token == "n't":
            if "n't" in lowered:
                found.append(token)
            continue
        if re.search(rf"\b{re.escape(token)}\b", lowered):
            found.append(token)
    return found


def _numbers(text: str) -> list[str]:
    return NUMBER_PATTERN.findall(text or "")


@dataclass
class DefectRecord:
    """Per-(sample, engine, condition) defect counts and illustrative examples."""

    negation_drop: int = 0
    negation_insert: int = 0
    numeric_corruption: int = 0
    token_split: int = 0
    token_merge: int = 0
    content_omission: int = 0
    empty_output: int = 0
    examples: dict[str, list[str]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = asdict(self)
        payload["examples"] = "; ".join(
            f"{kind}: {example}" for kind, items in sorted(self.examples.items()) for example in items
        )
        return payload

    def total(self) -> int:
        return sum(getattr(self, defect) for defect in SUPPORTED_DEFECTS)


def _clause_overlap(clause: str, hypothesis_tokens: set[str]) -> float:
    clause_tokens = set(_tokens(clause))
    if not clause_tokens:
        return 1.0
    return len(clause_tokens & hypothesis_tokens) / float(len(clause_tokens))


def analyse_defects(reference_text: str, hypothesis_text: str) -> DefectRecord:
    """Classify the differences between a transcript and an OCR output."""
    record = DefectRecord()
    reference = reference_text or ""
    hypothesis = hypothesis_text or ""

    if not hypothesis.strip():
        record.empty_output = 1
        record.examples["empty_output"] = [reference[:80]]
        return record

    # -- negation polarity ------------------------------------------------
    reference_negations = _negations(reference)
    hypothesis_negations = _negations(hypothesis)
    missing = list(reference_negations)
    for token in hypothesis_negations:
        if token in missing:
            missing.remove(token)
    invented = list(hypothesis_negations)
    for token in reference_negations:
        if token in invented:
            invented.remove(token)

    record.negation_drop = len(missing)
    record.negation_insert = len(invented)
    if missing:
        record.examples["negation_drop"] = [f"missing {missing!r} in: {hypothesis[:70]}"]
    if invented:
        record.examples["negation_insert"] = [f"invented {invented!r} in: {hypothesis[:70]}"]

    # -- numbers / units --------------------------------------------------
    reference_numbers = _numbers(reference)
    hypothesis_numbers = set(_numbers(hypothesis))
    corrupted = [number for number in reference_numbers if number not in hypothesis_numbers]
    record.numeric_corruption = len(corrupted)
    if corrupted:
        record.examples["numeric_corruption"] = [f"{corrupted!r} lost/altered"]

    # -- split / merged words ---------------------------------------------
    reference_tokens = _tokens(reference)
    hypothesis_tokens = _tokens(hypothesis)
    reference_set = set(reference_tokens)
    hypothesis_set = set(hypothesis_tokens)

    splits: list[str] = []
    for index in range(len(hypothesis_tokens) - 1):
        joined = hypothesis_tokens[index] + hypothesis_tokens[index + 1]
        if len(joined) >= MIN_SPLIT_TOKEN_LENGTH and joined in reference_set:
            splits.append(f"{hypothesis_tokens[index]}|{hypothesis_tokens[index + 1]}")
    record.token_split = len(splits)
    if splits:
        record.examples["token_split"] = splits[:3]

    merges: list[str] = []
    for index in range(len(reference_tokens) - 1):
        joined = reference_tokens[index] + reference_tokens[index + 1]
        if len(joined) >= MIN_SPLIT_TOKEN_LENGTH and joined in hypothesis_set:
            merges.append(joined)
    record.token_merge = len(merges)
    if merges:
        record.examples["token_merge"] = merges[:3]

    # -- whole-clause omissions ------------------------------------------
    clauses = [clause.strip() for clause in CLAUSE_SPLIT_PATTERN.split(reference) if clause.strip()]
    hypothesis_set_tokens = set(hypothesis_tokens)
    omissions = [
        clause
        for clause in clauses
        if len(_tokens(clause)) >= 3 and _clause_overlap(clause, hypothesis_set_tokens) < 0.34
    ]
    record.content_omission = len(omissions)
    if omissions:
        record.examples["content_omission"] = [omissions[0][:70]]

    return record


def aggregate_defects(records: Iterable[DefectRecord]) -> dict[str, float]:
    """Sum defect counts across a group and return counts per sample as well."""
    records = list(records)
    totals = {defect: 0 for defect in SUPPORTED_DEFECTS}
    for record in records:
        for defect in SUPPORTED_DEFECTS:
            totals[defect] += int(getattr(record, defect))
    n = max(1, len(records))
    aggregated: dict[str, float] = {}
    for defect, total in totals.items():
        aggregated[f"{defect}_total"] = float(total)
        aggregated[f"{defect}_per_sample"] = total / float(n)
    aggregated["samples"] = float(len(records))
    aggregated["defects_per_sample"] = float(sum(totals.values())) / float(n)
    return aggregated
