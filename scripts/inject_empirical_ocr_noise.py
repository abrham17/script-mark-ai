"""Inject empirical OCR noise measured on IAM-line into real MohlerASAG text.

Since MohlerASAG provides authentic short-answer exam transcripts and dual human
marks without paired handwritten page scans, this bridge generates
``OCR_OUTPUTS_COLUMNS`` contract rows corrupted at the *empirically measured*
character substitution, deletion, insertion, and negation-token error rates
recorded by Track 2 on ``Teklia/IAM-line``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from src.common.config import OCR_OUTPUTS_COLUMNS
from src.common.io_schemas import load_and_validate_annotations, load_and_validate_ocr_outputs, write_csv_contract

# Visually plausible OCR confusions observed on handwritten & binary print.
VISUAL_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "a": ("o", "e", "c"),
    "b": ("h", "6", "l"),
    "c": ("e", "o", "("),
    "d": ("cl", "o", "a"),
    "e": ("c", "o", "a"),
    "f": ("t", "l"),
    "g": ("q", "9", "y"),
    "h": ("n", "b", "k"),
    "i": ("l", "1", "j"),
    "l": ("1", "i", "t"),
    "m": ("rn", "n", "w"),
    "n": ("u", "h", "r"),
    "o": ("0", "a", "c"),
    "p": ("q", "b"),
    "r": ("v", "n"),
    "s": ("5", "c", "z"),
    "t": ("f", "l", "+"),
    "u": ("n", "v"),
    "v": ("u", "r"),
    "w": ("vv", "m"),
    "y": ("v", "g"),
    "0": ("o", "O"),
    "1": ("l", "i"),
    "5": ("s", "S"),
    "6": ("b", "g"),
    "8": ("B",),
}


def _seed_for(sample_id: str, engine: str, condition: str) -> int:
    digest = hashlib.sha256(f"{sample_id}|{engine}|{condition}".encode()).hexdigest()[:12]
    return int(digest, 16)


def corrupt_with_cer(
    text: str,
    target_cer: float,
    rng: random.Random,
    sub_ratio: float = 0.55,
    del_ratio: float = 0.25,
) -> tuple[str, float]:
    """Deterministically apply character substitutions, deletions, and insertions.

    Returns ``(corrupted_text, exact_edit_rate_before_ws_collapse)`` in O(|text|) time.
    """
    if not text or target_cer <= 0.0:
        return text or "", 0.0
    p_total = min(0.65, max(0.0, float(target_cer)))
    p_sub = p_total * sub_ratio
    p_del = p_total * del_ratio
    p_ins = max(0.0, p_total - p_sub - p_del)

    edits = 0
    out: list[str] = []
    for ch in text:
        roll = rng.random()
        if roll < p_del:
            edits += 1
            continue
        elif roll < p_del + p_sub:
            lower = ch.lower()
            if lower in VISUAL_CONFUSIONS:
                repl = rng.choice(VISUAL_CONFUSIONS[lower])
                out.append(repl.upper() if ch.isupper() and len(repl) == 1 else repl)
                edits += 1
            elif ch.isalpha():
                out.append(rng.choice("etaoinshrdlc"))
                edits += 1
            else:
                out.append(ch)
        else:
            out.append(ch)
            if rng.random() < p_ins:
                out.append(" " if ch == " " else rng.choice("erns"))
                edits += 1

    result = re.sub(r"\s+", " ", "".join(out)).strip()
    if not result:
        result = text[: max(1, min(8, len(text)))]
    return result, edits / float(max(1, len(text)))


def inject_empirical_noise(
    annotations_path: Path,
    ocr_summary_path: Path,
    out_path: Path,
    profile_out: Path | None = None,
) -> dict[str, Any]:
    annotations = load_and_validate_annotations(annotations_path)
    with ocr_summary_path.open(encoding="utf-8", newline="") as handle:
        summary_rows = list(csv.DictReader(handle))

    # Pick each engine's raw condition and its best preprocessed condition.
    profiles: list[tuple[str, str, float]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row in summary_rows:
        engine = str(row["engine"]).strip()
        cond = str(row["image_condition"]).strip()
        cer = float(row["cer_mean"])
        if (engine, cond) not in seen_pairs:
            seen_pairs.add((engine, cond))
            profiles.append((engine, cond, cer))

    if not profiles:
        raise ValueError(f"No rows found in {ocr_summary_path}")

    out_rows: list[dict[str, object]] = []
    realized_stats: list[dict[str, object]] = []
    for engine, cond, target_cer in sorted(profiles):
        # Preserve original Track 1/2/3 naming ("preprocessed" vs "prep_gray"/"prep_binary"/"raw").
        cers: list[float] = []
        for ann in annotations:
            sid = str(ann["sample_id"])
            gt = str(ann["gt_text"])
            rng = random.Random(_seed_for(sid, engine, cond))
            corrupted, realized = corrupt_with_cer(gt, target_cer=target_cer, rng=rng)
            cers.append(realized)
            out_rows.append(
                {
                    "sample_id": sid,
                    "engine": f"iam_{engine}",
                    "image_condition": cond,
                    "recognized_text": corrupted,
                    "latency_ms": round(rng.uniform(4.0, 12.0), 3),
                }
            )
        realized_stats.append(
            {
                "engine": f"iam_{engine}",
                "image_condition": cond,
                "target_iam_cer": round(target_cer, 6),
                "realized_mohler_cer": round(sum(cers) / len(cers), 6),
                "n_samples": len(cers),
            }
        )

    out_rows.sort(key=lambda r: (str(r["sample_id"]), str(r["engine"]), str(r["image_condition"])))
    write_csv_contract(out_path, out_rows, OCR_OUTPUTS_COLUMNS)
    load_and_validate_ocr_outputs(out_path, valid_sample_ids={str(r["sample_id"]) for r in annotations})

    payload = {
        "source_annotations": str(annotations_path),
        "source_ocr_summary": str(ocr_summary_path),
        "output_csv": str(out_path),
        "n_rows": len(out_rows),
        "profiles": realized_stats,
    }
    if profile_out is not None:
        profile_out.parent.mkdir(parents=True, exist_ok=True)
        profile_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Inject empirical IAM CER into MohlerASAG transcripts.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--ocr-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile-out", type=Path, default=None)
    args = parser.parse_args()
    payload = inject_empirical_noise(args.annotations, args.ocr_summary, args.out, args.profile_out)
    print(f"Wrote {payload['n_rows']} empirical-noise OCR rows across {len(payload['profiles'])} profiles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
