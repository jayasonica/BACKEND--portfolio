"""Pure-Python string edit distance and token overlap metrics."""

from __future__ import annotations

from typing import Iterable, Set


def damerau_levenshtein(a: str, b: str) -> int:
    """
    Optimal String Alignment (restricted Damerau-Levenshtein) distance.
    Counts insertions, deletions, substitutions, and adjacent transpositions as cost 1.
    """
    if a == b:
        return 0
    len_a, len_b = len(a), len(b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    d = [[0] * (len_b + 1) for _ in range(len_a + 1)]
    for i in range(len_a + 1):
        d[i][0] = i
    for j in range(len_b + 1):
        d[0][j] = j

    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(
                d[i - 1][j] + 1,      # deletion
                d[i][j - 1] + 1,      # insertion
                d[i - 1][j - 1] + cost,  # substitution
            )
            if (
                i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                best = min(best, d[i - 2][j - 2] + 1)  # transposition
            d[i][j] = best

    return d[len_a][len_b]


def normalized_edit_similarity(a: str, b: str) -> float:
    """Normalized similarity in [0.0, 1.0] based on Damerau-Levenshtein distance."""
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return max(0.0, 1.0 - damerau_levenshtein(a, b) / max_len)


def jaccard_similarity(left: Iterable[str], right: Iterable[str]) -> float:
    """Set Jaccard overlap in [0.0, 1.0]."""
    set_l: Set[str] = set(left)
    set_r: Set[str] = set(right)
    if not set_l and not set_r:
        return 0.0
    union = set_l | set_r
    return len(set_l & set_r) / len(union) if union else 0.0
