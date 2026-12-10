"""Shared string and set similarity utilities."""

from .text_metrics import damerau_levenshtein, jaccard_similarity, normalized_edit_similarity

__all__ = ["damerau_levenshtein", "jaccard_similarity", "normalized_edit_similarity"]
