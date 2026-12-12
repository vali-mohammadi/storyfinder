"""Segmentation metrics.

A segmentation of n sentences is the sorted list of sentence indices (1..n-1) at which a new
segment starts. Index 0 is never a boundary: the first segment always starts there.

Pk:          Beeferman, Berger, Lafferty (1999). Lower is better.
WindowDiff:  Pevzner and Hearst (2002). Lower is better.
Boundary F1: one-to-one matching of predicted and gold boundaries within a tolerance, in
             sentences. Higher is better.
"""

from __future__ import annotations

from dataclasses import dataclass


def _check(boundaries: list[int], n: int) -> list[int]:
    out = sorted(set(boundaries))
    if out and (out[0] < 1 or out[-1] > n - 1):
        raise ValueError(f"boundaries must lie in 1..{n - 1}, got {out[0]}..{out[-1]}")
    return out


def segment_ids(boundaries: list[int], n: int) -> list[int]:
    """Segment number of every sentence, e.g. boundaries [2] with n=4 gives [0, 0, 1, 1]."""
    starts = set(_check(boundaries, n))
    ids, current = [], 0
    for i in range(n):
        if i in starts:
            current += 1
        ids.append(current)
    return ids


def default_window(gold: list[int], n: int) -> int:
    """Half the mean gold segment length, the usual choice for Pk and WindowDiff."""
    return max(1, round(n / (len(set(gold)) + 1) / 2))


def pk(gold: list[int], pred: list[int], n: int, k: int | None = None) -> float:
    k = k or default_window(gold, n)
    if n <= k:
        return 0.0
    g, p = segment_ids(gold, n), segment_ids(pred, n)
    errors = sum((g[i] == g[i + k]) != (p[i] == p[i + k]) for i in range(n - k))
    return errors / (n - k)


def window_diff(gold: list[int], pred: list[int], n: int, k: int | None = None) -> float:
    k = k or default_window(gold, n)
    if n <= k:
        return 0.0
    g, p = segment_ids(gold, n), segment_ids(pred, n)
    errors = sum((g[i + k] - g[i]) != (p[i + k] - p[i]) for i in range(n - k))
    return errors / (n - k)


@dataclass(frozen=True)
class BoundaryScore:
    matched: int
    n_gold: int
    n_pred: int

    @property
    def precision(self) -> float:
        return self.matched / self.n_pred if self.n_pred else 0.0

    @property
    def recall(self) -> float:
        return self.matched / self.n_gold if self.n_gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def boundary_score(gold: list[int], pred: list[int], n: int, tolerance: int = 0) -> BoundaryScore:
    """Match each predicted boundary to at most one gold boundary within `tolerance` sentences.

    Both lists are sorted, so a two-pointer sweep gives a maximum matching.
    """
    g, p = _check(gold, n), _check(pred, n)
    i = j = matched = 0
    while i < len(g) and j < len(p):
        if abs(g[i] - p[j]) <= tolerance:
            matched += 1
            i += 1
            j += 1
        elif p[j] < g[i]:
            j += 1
        else:
            i += 1
    return BoundaryScore(matched, len(g), len(p))
