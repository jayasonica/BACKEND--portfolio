"""Technical-safe sentence splitting, near-duplicate fact filtering, and extractive fusion."""

from __future__ import annotations

import re
from typing import List, Sequence, Set, Tuple

from app.models import ScoredChunk
from app.preprocessing import TextPreprocessingEngine
from app.utils import jaccard_similarity

# Protect dotted technical identifiers, versions, decimals, and URLs before sentence boundary split
SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<!\bNo)(?<!\bv\d)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bvs)(?<!\bNext)(?<!\bNode)(?<!\bVue)(?<!\bpeter-a)(?<=[.!?])\s+(?=[A-Z0-9$<\-])"
)


class SentenceDeduplicator:
    """
    Splits text into technical-safe atomic sentences and removes redundant statements
    using stemmed Jaccard similarity so synthesized answers never repeat facts across sections.
    """

    def __init__(
        self,
        preprocessor: TextPreprocessingEngine,
        similarity_threshold: float = 0.72,
    ) -> None:
        self._preprocessor = preprocessor
        self._threshold = similarity_threshold

    def split_sentences(self, text: str) -> List[str]:
        if not text:
            return []
        sentences: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = SENTENCE_BOUNDARY_RE.split(line)
            for p in parts:
                clean = p.strip()
                if clean:
                    sentences.append(clean)
        return sentences

    def deduplicate(self, items: Sequence[str]) -> List[str]:
        """Keep order while dropping items whose stemmed token Jaccard overlap exceeds threshold."""
        kept: List[str] = []
        kept_sets: List[Set[str]] = []

        for item in items:
            clean = item.strip()
            if not clean:
                continue
            proc = self._preprocessor.process(clean)
            stems = set(proc.stems) or set(proc.linguistic_tokens)
            if not stems:
                continue
            is_dup = False
            for prev_stems in kept_sets:
                if jaccard_similarity(stems, prev_stems) >= self._threshold:
                    is_dup = True
                    break
                # Subset containment check for short overlapping restatements
                smaller = min(len(stems), len(prev_stems))
                if smaller >= 5 and len(stems & prev_stems) / smaller >= 0.85:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(clean)
                kept_sets.append(stems)

        return kept

    def extract_top_sentences(
        self,
        scored_chunks: Sequence[ScoredChunk],
        query_stems: Sequence[str],
        max_sentences: int = 5,
    ) -> List[Tuple[str, ScoredChunk]]:
        """Extractive multi-chunk fact selection for open or newly added custom sections."""
        q_set = set(query_stems)
        candidates: List[Tuple[float, str, ScoredChunk]] = []

        for sc in scored_chunks[:5]:
            for sent in self.split_sentences(sc.chunk.raw_text):
                if len(sent) < 12:
                    continue
                proc = self._preprocessor.process(sent)
                s_stems = set(proc.stems)
                overlap = len(q_set & s_stems) / max(len(q_set), 1) if q_set else 0.0
                score = 0.60 * sc.score + 0.40 * overlap
                candidates.append((score, sent, sc))

        candidates.sort(key=lambda item: -item[0])

        selected: List[Tuple[str, ScoredChunk]] = []
        selected_sets: List[Set[str]] = []
        for _, sent, sc in candidates:
            proc = self._preprocessor.process(sent)
            stems = set(proc.stems) or set(proc.linguistic_tokens)
            if any(jaccard_similarity(stems, prev) >= self._threshold for prev in selected_sets):
                continue
            selected.append((sent, sc))
            selected_sets.append(stems)
            if len(selected) >= max_sentences:
                break

        return selected
