
"""Custom field-weighted Okapi BM25F implementation in pure Python and NumPy."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence

import numpy as np


class BM25FIndex:
    """
    Field-weighted Okapi BM25F ranking index.

    Supported document fields:
        scope: Entity scope and section title.
        meta: Subsection labels and extracted keywords.
        body: Full document chunk text.

    Scope and metadata receive higher ranking weights than body text.

    Returns raw BM25F scores and calibrated normalized scores in [0, 1].
    """

    FIELDS = ("scope", "meta", "body")

    def __init__(
        self,
        k1: float = 1.5,
        b_scope: float = 0.45,
        b_meta: float = 0.55,
        b_body: float = 0.75,
        w_scope: float = 2.6,
        w_meta: float = 1.8,
        w_body: float = 1.0,
    ) -> None:

        if k1 <= 0:
            raise ValueError("k1 must be greater than zero.")

        b_values = {
            "scope": b_scope,
            "meta": b_meta,
            "body": b_body,
        }

        w_values = {
            "scope": w_scope,
            "meta": w_meta,
            "body": w_body,
        }

        if any(not 0.0 <= value <= 1.0 for value in b_values.values()):
            raise ValueError("All BM25F b parameters must be between 0 and 1.")

        if any(value < 0.0 for value in w_values.values()):
            raise ValueError("All BM25F field weights must be non-negative.")

        self.k1 = k1
        self.field_b = b_values
        self.field_w = w_values

        self._num_docs: int = 0

        self._doc_field_tf: List[Dict[str, Counter[str]]] = []
        self._doc_field_len: List[Dict[str, int]] = []

        self._avg_field_len: Dict[str, float] = {
            field: 1.0 for field in self.FIELDS
        }

        self._idf: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def fit(
        self,
        documents: Sequence[Dict[str, List[str]]],
    ) -> "BM25FIndex":
        """
        Build document frequency and field-length statistics.

        Each document contains token lists for scope, meta, and body.
        Missing fields are treated as empty token lists.
        """

        self._num_docs = len(documents)

        self._doc_field_tf = []
        self._doc_field_len = []

        document_frequency: Counter[str] = Counter()

        field_totals = {
            field: 0 for field in self.FIELDS
        }

        for document in documents:

            tf_map: Dict[str, Counter[str]] = {}
            len_map: Dict[str, int] = {}

            document_vocabulary = set()

            for field in self.FIELDS:

                tokens = document.get(field, [])

                if not isinstance(tokens, list):
                    tokens = list(tokens)

                tf_map[field] = Counter(tokens)
                len_map[field] = len(tokens)

                field_totals[field] += len(tokens)
                document_vocabulary.update(tokens)

            for term in document_vocabulary:
                document_frequency[term] += 1

            self._doc_field_tf.append(tf_map)
            self._doc_field_len.append(len_map)

        denominator = max(self._num_docs, 1)

        for field in self.FIELDS:
            self._avg_field_len[field] = max(
                field_totals[field] / denominator,
                1.0,
            )

        # Robertson-Sparck Jones smoothed inverse document frequency
        self._idf = {
            term: math.log(
                1.0
                + (
                    self._num_docs - frequency + 0.5
                )
                / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

        return self

    # ------------------------------------------------------------------
    # Raw BM25F scoring
    # ------------------------------------------------------------------

    def score_all(
        self,
        query_terms: Sequence[str],
    ) -> np.ndarray:
        """
        Calculate raw BM25F relevance scores for all indexed documents.
        """

        if self._num_docs == 0 or not query_terms:
            return np.zeros(
                self._num_docs,
                dtype=np.float64,
            )

        query_counts = Counter(query_terms)

        scores = np.zeros(
            self._num_docs,
            dtype=np.float64,
        )

        for index in range(self._num_docs):

            tf_map = self._doc_field_tf[index]
            len_map = self._doc_field_len[index]

            document_score = 0.0

            for term, query_frequency in query_counts.items():

                idf = self._idf.get(term)

                if idf is None:
                    continue

                pseudo_tf = 0.0

                for field in self.FIELDS:

                    field_tf = tf_map[field].get(term, 0)

                    if field_tf == 0:
                        continue

                    b = self.field_b[field]
                    weight = self.field_w[field]

                    average_length = self._avg_field_len[field]

                    normalized_length = (
                        (1.0 - b)
                        + b * (
                            len_map[field] / average_length
                        )
                    )

                    pseudo_tf += weight * (
                        field_tf / max(normalized_length, 0.25)
                    )

                if pseudo_tf > 0.0:

                    query_weight = (
                        1.0
                        + 0.25 * math.log(query_frequency)
                    )

                    document_score += (
                        query_weight
                        * idf
                        * (
                            pseudo_tf * (self.k1 + 1.0)
                        )
                        / (pseudo_tf + self.k1)
                    )

            scores[index] = document_score

        return scores

    # ------------------------------------------------------------------
    # Normalized BM25F scoring
    # ------------------------------------------------------------------

    def score_normalized(
        self,
        query_terms: Sequence[str],
    ) -> np.ndarray:
        """
        Return calibrated BM25F scores between 0 and 1.

        Uses:
            1. Saturating normalization.
            2. Top-relative scaling.
            3. Query-length-aware saturation.

        This prevents weak matches from receiving artificially high
        normalized scores.
        """

        raw_scores = self.score_all(query_terms)

        if raw_scores.size == 0:
            return raw_scores

        max_raw = float(np.max(raw_scores))

        if max_raw <= 1e-9:
            return np.zeros_like(raw_scores)

        unique_query_terms = max(
            len(set(query_terms)),
            1,
        )

        saturation_anchor = (
            2.6
            + 1.15 * min(unique_query_terms, 6)
        )

        absolute_factor = (
            raw_scores
            / (raw_scores + saturation_anchor)
        )

        relative_factor = raw_scores / max_raw

        calibrated_relative_factor = (
            relative_factor
            * (max_raw / (max_raw + 2.5))
        )

        normalized_scores = (
            0.65 * absolute_factor
            + 0.35 * calibrated_relative_factor
        )

        return np.clip(
            normalized_scores,
            0.0,
            1.0,
        )
