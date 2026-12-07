"""Shared deterministic statistical and aggregation utilities across Track 2 and Track 4."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

BOOTSTRAP_RESAMPLES: int = 2000
BOOTSTRAP_SEED: int = 42


def descriptive(values: Iterable[float]) -> dict[str, float]:
    """Mean/SD/median/Q1/Q3/IQR, tolerant of tiny or empty samples."""
    array = np.asarray(
        [value for value in values if value is not None and math.isfinite(value)],
        dtype=float,
    )
    if array.size == 0:
        return {
            "n": 0.0,
            "mean": math.nan,
            "sd": math.nan,
            "median": math.nan,
            "q1": math.nan,
            "q3": math.nan,
            "iqr": math.nan,
            "min": math.nan,
            "max": math.nan,
        }
    q1, median, q3 = np.percentile(array, [25, 50, 75])
    return {
        "n": float(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def bootstrap_ci_mean(
    values: Sequence[float],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a mean; deterministic given ``seed``."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return (math.nan, math.nan)
    if array.size == 1:
        return (float(array[0]), float(array[0]))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_resamples, array.size))
    means = array[indices].mean(axis=1)
    lower, upper = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lower), float(upper))


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict[str, float | str | int]:
    """Two-sided paired Wilcoxon signed-rank test with honest small-n handling."""
    from scipy import stats

    array_a = np.asarray(list(a), dtype=float)
    array_b = np.asarray(list(b), dtype=float)
    if array_a.shape != array_b.shape:
        raise ValueError("paired_wilcoxon requires aligned arrays")
    differences = array_a - array_b
    nonzero = differences[np.abs(differences) > 1e-12]
    n_pairs = int(array_a.size)

    if n_pairs < 2 or nonzero.size < 1:
        return {
            "n_pairs": n_pairs,
            "n_nonzero": int(nonzero.size),
            "statistic": math.nan,
            "p_value": 1.0,
            "method": "not-testable",
            "note": "all paired differences are zero or fewer than 2 pairs",
        }

    exact = nonzero.size <= 25
    result = stats.wilcoxon(
        array_a,
        array_b,
        zero_method="wilcox",
        alternative="two-sided",
        method="exact" if exact else "approx",
    )
    return {
        "n_pairs": n_pairs,
        "n_nonzero": int(nonzero.size),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "method": "exact" if exact else "normal-approximation",
        "note": "",
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment for a family of hypothesis tests."""
    values = [float(p) for p in p_values]
    m = len(values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: values[idx])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * values[idx])
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted


def cohens_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired Cohen's d (mean difference / SD of differences)."""
    array_a = np.asarray(list(a), dtype=float)
    array_b = np.asarray(list(b), dtype=float)
    if array_a.size != array_b.size or array_a.size < 2:
        return math.nan
    diff = array_a - array_b
    sd = float(diff.std(ddof=1))
    if sd == 0.0:
        return math.nan
    return float(diff.mean() / sd)
