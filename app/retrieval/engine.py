

"""7-Signal Hybrid Information Retrieval Engine for Jaya Sonica's Portfolio.

Combines TF-IDF, BM25F, keyword matching, phrase matching, entity matching,
section-aware ranking, and controlled synonym expansion.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import ConfidenceThresholds, RetrievalWeights
from app.models import (
    DocumentChunk,
    KnowledgeCatalog,
    QuestionAnalysis,
    RetrievalResult,
    ScoredChunk,
    SignalBreakdown,
)
from app.preprocessing import TextPreprocessingEngine

from .bm25 import BM25FIndex
from .synonyms import PortfolioSynonymExpander


# ---------------------------------------------------------------------------
# Intent-based section ranking
# ---------------------------------------------------------------------------

INTENT_CHUNK_PRIORS: Dict[str, Dict[str, float]] = {

    # Personal profile
    "IDENTITY_OVERVIEW": {
        "identity_overview": 1.0,
        "profile_overview": 1.0,
        "professional_overview": 0.95,
        "executive_intro": 0.8,
        "general_paragraph": 0.6,
    },

    "PROFILE_OVERVIEW": {
        "profile_overview": 1.0,
        "identity_overview": 1.0,
        "professional_overview": 0.95,
        "executive_intro": 0.8,
    },

    # Education
    "EDUCATION": {
        "education": 1.0,
        "education_overview": 1.0,
        "academic_background": 0.95,
        "identity_overview": 0.4,
    },

    "EDUCATION_OVERVIEW": {
        "education": 1.0,
        "education_overview": 1.0,
        "academic_background": 0.95,
    },

    # Engineering philosophy and introduction
    "ENGINEERING_PHILOSOPHY": {
        "engineering_philosophy": 1.0,
        "engineering_principles": 1.0,
        "development_philosophy": 0.95,
        "executive_intro": 0.75,
        "identity_overview": 0.4,
    },

    "DEVELOPMENT_PHILOSOPHY": {
        "development_philosophy": 1.0,
        "engineering_philosophy": 1.0,
        "engineering_principles": 0.95,
    },

    "INTRODUCTION": {
        "executive_intro": 1.0,
        "identity_overview": 0.9,
        "profile_overview": 0.85,
        "engineering_philosophy": 0.65,
    },

    # Internship experience
    "INTERNSHIP_OVERVIEW": {
        "internship": 1.0,
        "internship_item": 1.0,
        "internship_overview": 1.0,
        "professional_experience": 0.9,
        "general_paragraph": 0.4,
    },

    "INTERNSHIPS": {
        "internship": 1.0,
        "internship_item": 1.0,
        "internship_overview": 0.95,
    },

    "INTERNSHIP_DETAILS": {
        "internship_item": 1.0,
        "internship": 0.95,
        "internship_overview": 0.9,
    },

    "INTERNSHIP_TECH_STACK": {
        "internship_overview": 1.0,
        "internship_item": 0.95,
        "internship": 0.9,
    },

    "PROFESSIONAL_EXPERIENCE": {
        "internship": 1.0,
        "internship_item": 0.95,
        "professional_experience": 0.9,
    },

    # Projects
    "PROJECT_LIST": {
        "project_list": 1.0,
        "project_overview": 0.92,
    },

    "PROJECT_OVERVIEW": {
        "project_overview": 1.0,
        "project_problem": 0.75,
        "project_outcome": 0.8,
        "project_role": 0.75,
        "project_tech_stack": 0.7,
        "project_capabilities": 0.7,
    },

    "PROJECT_TECH_STACK": {
        "project_tech_stack": 1.0,
        "project_architecture": 0.75,
        "project_overview": 0.6,
    },

    "PROJECT_ARCHITECTURE": {
        "project_architecture": 1.0,
        "project_tech_stack": 0.75,
        "project_overview": 0.6,
        "project_workflow": 0.65,
    },

    "PROJECT_CAPABILITIES": {
        "project_capabilities": 1.0,
        "project_overview": 0.8,
        "project_workflow": 0.7,
    },

    "PROJECT_WORKFLOW": {
        "project_workflow": 1.0,
        "project_architecture": 0.8,
        "project_capabilities": 0.75,
    },

    "PROJECT_ENGINEERING_FOCUS": {
        "project_engineering_focus": 1.0,
        "project_architecture": 0.7,
        "project_overview": 0.6,
    },

    "PROJECT_PROBLEM": {
        "project_problem": 1.0,
        "project_overview": 0.75,
    },

    "PROJECT_ROLE": {
        "project_role": 1.0,
        "project_overview": 0.8,
    },

    "PROJECT_METRICS": {
        "project_metrics": 1.0,
        "project_outcome": 0.85,
        "project_overview": 0.6,
    },

    # Skills
    "SKILLS_OVERVIEW": {
        "skill_category": 1.0,
        "skill_item": 0.8,
        "project_tech_stack": 0.45,
    },

    "SKILLS_BY_CATEGORY": {
        "skill_category": 1.0,
        "skill_item": 0.9,
    },

    "SKILL_SPECIFIC": {
        "skill_item": 1.0,
        "skill_category": 0.7,
        "project_tech_stack": 0.55,
    },

    "CROSS_PROJECT_TECH": {
        "project_tech_stack": 1.0,
        "project_overview": 0.85,
        "skill_item": 0.8,
        "project_architecture": 0.7,
    },

    # Career interests and objectives
    "CAREER_OBJECTIVE": {
        "career_objective": 1.0,
        "career_interests": 0.8,
        "professional_interests": 0.75,
    },

    "CAREER_INTERESTS": {
        "career_interests": 1.0,
        "professional_interests": 0.95,
        "career_objective": 0.7,
    },

    "PROFESSIONAL_INTERESTS": {
        "professional_interests": 1.0,
        "areas_of_interest": 0.9,
        "current_focus": 0.75,
    },

    "AREAS_OF_INTEREST": {
        "areas_of_interest": 1.0,
        "professional_interests": 0.95,
        "current_focus": 0.8,
    },

    # Current technical focus
    "CURRENT_FOCUS": {
        "current_focus": 1.0,
        "technical_focus": 0.9,
        "professional_interests": 0.65,
    },

    # Contact
    "CONTACT_INFO": {
        "contact_info": 1.0,
        "contact": 1.0,
        "identity_overview": 0.3,
    },
}


# ---------------------------------------------------------------------------
# Broad intents
# ---------------------------------------------------------------------------

BROAD_ANCHOR_INTENTS: Set[str] = {
    "IDENTITY_OVERVIEW",
    "PROFILE_OVERVIEW",
    "EDUCATION",
    "EDUCATION_OVERVIEW",
    "ENGINEERING_PHILOSOPHY",
    "DEVELOPMENT_PHILOSOPHY",
    "INTRODUCTION",
    "INTERNSHIP_OVERVIEW",
    "INTERNSHIPS",
    "INTERNSHIP_DETAILS",
    "PROFESSIONAL_EXPERIENCE",
    "PROJECT_LIST",
    "PROJECT_OVERVIEW",
    "PROJECT_TECH_STACK",
    "PROJECT_ARCHITECTURE",
    "PROJECT_CAPABILITIES",
    "PROJECT_WORKFLOW",
    "PROJECT_ENGINEERING_FOCUS",
    "PROJECT_PROBLEM",
    "PROJECT_ROLE",
    "PROJECT_METRICS",
    "SKILLS_OVERVIEW",
    "SKILLS_BY_CATEGORY",
    "CAREER_OBJECTIVE",
    "CAREER_INTERESTS",
    "PROFESSIONAL_INTERESTS",
    "AREAS_OF_INTEREST",
    "CURRENT_FOCUS",
    "CONTACT_INFO",
}


# ---------------------------------------------------------------------------
# Recognized portfolio entities
# ---------------------------------------------------------------------------

CORE_PORTFOLIO_ENTITY_TYPES: Set[str] = {
    "person",
    "project",
    "skill",
    "skill_category",
    "technology",
    "internship",
    "education",
    "organization",
    "company",
}


# Technical-safe TF-IDF token regex.
# Preserves technologies, URLs, email addresses, numbers, and version strings.

TECH_TOKEN_PATTERN = (
    r"(?u)(?:https?://[^\s,;)>\]]+|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"[<>]?\$?\d+(?:[.,]\d+)?(?:ms|min|/month|/class|%|[kKmM]\+?|x)?|"
    r"[A-Za-z0-9]+(?:[._/\-+][A-Za-z0-9]+)*)"
)


class HybridRetrievalEngine:
    """
    Seven-signal hybrid information retrieval engine.

    Retrieval signals:

        1. Word and character TF-IDF similarity.
        2. Field-weighted Okapi BM25F.
        3. IDF-weighted keyword matching.
        4. Phrase and n-gram matching.
        5. Entity matching.
        6. Section-aware intent ranking.
        7. Controlled domain synonym expansion.

    Additional features:

        - Diversity-aware result selection.
        - Project-scope precision.
        - Multi-aspect query support.
        - Follow-up query support.
        - Two-stage confidence gating.

    All retrieval is grounded in the supplied portfolio knowledge base.
    """

    def __init__(
        self,
        catalog: KnowledgeCatalog,
        preprocessor: TextPreprocessingEngine,
        weights: Optional[RetrievalWeights] = None,
        thresholds: Optional[ConfidenceThresholds] = None,
    ) -> None:

        self._catalog = catalog
        self._preprocessor = preprocessor

        self._weights = (
            weights or RetrievalWeights()
        ).normalized()

        self._thresholds = thresholds or ConfidenceThresholds()

        self._synonym_expander = PortfolioSynonymExpander()

        self._chunks: List[DocumentChunk] = list(catalog.chunks)

        self._chunk_tokens: List[Set[str]] = []
        self._chunk_stems: List[Set[str]] = []
        self._chunk_phrases: List[Set[str]] = []
        self._chunk_ngrams: List[Set[str]] = []
        self._chunk_low_text: List[str] = []

        self._corpus_vocab: Set[str] = set()

        self._word_tfidf = TfidfVectorizer(
            token_pattern=TECH_TOKEN_PATTERN,
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
        )

        self._char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            lowercase=True,
        )

        self._bm25 = BM25FIndex()

        self._build_indexes()

    # -----------------------------------------------------------------------
    # Index construction
    # -----------------------------------------------------------------------

    def _build_indexes(self) -> None:
        """Build TF-IDF, BM25F, and token-level indexes."""

        if not self._chunks:
            return

        corpus_texts: List[str] = []
        bm25_docs: List[Dict[str, List[str]]] = []

        for chunk in self._chunks:

            proc_body = self._preprocessor.process(
                chunk.index_text
            )

            proc_scope = self._preprocessor.process(
                f"{chunk.entity_scope} {chunk.section_title}"
            )

            proc_meta = self._preprocessor.process(
                f"{chunk.subsection} "
                f"{' '.join(chunk.keywords)} "
                f"{' '.join(chunk.entities_mentioned)}"
            )

            token_set = (
                set(proc_body.retrieval_tokens)
                | set(proc_scope.retrieval_tokens)
            )

            stem_set = (
                set(proc_body.stems)
                | set(proc_scope.stems)
                | set(proc_meta.stems)
            )

            ngram_set = (
                set(proc_body.bigrams)
                | set(proc_body.trigrams)
            )

            phrase_set = set(proc_body.phrases)

            self._chunk_tokens.append(token_set)
            self._chunk_stems.append(stem_set)
            self._chunk_ngrams.append(ngram_set)
            self._chunk_phrases.append(phrase_set)

            self._chunk_low_text.append(
                chunk.index_text.lower()
            )

            self._corpus_vocab.update(token_set)
            self._corpus_vocab.update(stem_set)

            corpus_texts.append(chunk.index_text)

            bm25_docs.append(
                {
                    "scope": (
                        proc_scope.stems
                        + proc_scope.retrieval_tokens
                    ),
                    "meta": (
                        proc_meta.stems
                        + proc_meta.retrieval_tokens
                    ),
                    "body": (
                        proc_body.stems
                        + proc_body.retrieval_tokens
                    ),
                }
            )

        # Build the two TF-IDF representations
        self._word_matrix = self._word_tfidf.fit_transform(
            corpus_texts
        )

        self._char_matrix = self._char_tfidf.fit_transform(
            corpus_texts
        )

        # Build BM25F field-weighted index
        self._bm25.fit(bm25_docs)

    # -----------------------------------------------------------------------
    # Main retrieval
    # -----------------------------------------------------------------------

    def retrieve(
        self,
        analysis: QuestionAnalysis,
        top_k: int = 6,
        is_follow_up: bool = False,
        excluded_chunk_ids: Optional[Set[str]] = None,
    ) -> RetrievalResult:
        """
        Score portfolio chunks using all seven retrieval signals.

        Applies diversity selection and two-stage confidence gating.
        """

        if analysis.is_greeting:
            return RetrievalResult(
                query_analysis=analysis,
                scored_chunks=[],
                confidence=1.0,
                predicate_coverage=1.0,
                decision="greeting",
                decision_reason=(
                    "Greeting or assistant introduction detected."
                ),
            )

        n_chunks = len(self._chunks)

        if n_chunks == 0:
            return RetrievalResult(
                query_analysis=analysis,
                scored_chunks=[],
                confidence=0.0,
                predicate_coverage=0.0,
                decision="unsupported",
                decision_reason=(
                    "Portfolio knowledge base contains no indexed chunks."
                ),
            )

        proc = analysis.processed

        query_text = analysis.normalized_query
        query_tokens = proc.retrieval_tokens
        query_stems = proc.stems

        query_term_set = (
            set(query_tokens)
            | set(query_stems)
        )

        # -------------------------------------------------------------------
        # Signal 1: Word + Character TF-IDF
        # -------------------------------------------------------------------

        q_word = self._word_tfidf.transform(
            [query_text]
        )

        q_char = self._char_tfidf.transform(
            [query_text]
        )

        word_cos = (
            self._word_matrix @ q_word.T
        ).toarray().ravel()

        char_cos = (
            self._char_matrix @ q_char.T
        ).toarray().ravel()

        tfidf_scores = np.clip(
            0.72 * word_cos + 0.28 * char_cos,
            0.0,
            1.0,
        )

        # -------------------------------------------------------------------
        # Signal 2: Field-weighted BM25F
        # -------------------------------------------------------------------

        bm25_query_terms = list(
            dict.fromkeys(
                query_stems + query_tokens
            )
        )

        bm25_scores = self._bm25.score_normalized(
            bm25_query_terms
        )

        # -------------------------------------------------------------------
        # Signal 7: Controlled synonym expansion
        # -------------------------------------------------------------------

        expanded_terms, _ = self._synonym_expander.expand(
            query_tokens,
            query_stems,
        )

        expanded_stems = [
            self._preprocessor.stemmer.stem(term)
            for term in expanded_terms
        ]

        expanded_set = (
            set(expanded_terms)
            | set(expanded_stems)
        )

        # -------------------------------------------------------------------
        # Query entity preparation
        # -------------------------------------------------------------------

        entity_canonicals = {
            entity.canonical_name
            for entity in analysis.entities
        }

        entity_canonicals_low = {
            canonical.lower()
            for canonical in entity_canonicals
        }

        target_projects_set = set(
            analysis.target_projects
        )

        target_categories_set = set(
            analysis.target_skill_categories
        )

        target_techs_set = set(
            analysis.target_technologies
        )

        # -------------------------------------------------------------------
        # Signal 6: Intent-aware section ranking
        # -------------------------------------------------------------------

        section_priors = dict(
            INTENT_CHUNK_PRIORS.get(
                analysis.intent,
                {},
            )
        )

        for secondary_intent, secondary_confidence in (
            analysis.secondary_intents
        ):

            for chunk_type, value in INTENT_CHUNK_PRIORS.get(
                secondary_intent,
                {},
            ).items():

                section_priors[chunk_type] = max(
                    section_priors.get(chunk_type, 0.0),
                    value * 0.90,
                )

        # -------------------------------------------------------------------
        # Signal 3: IDF-weighted keyword preparation
        # -------------------------------------------------------------------

        idf_map = self._preprocessor.corpus_idf

        default_idf = (
            max(idf_map.values()) * 0.9
            if idf_map
            else 2.0
        )

        query_kw_weights = {
            term: idf_map.get(term, default_idf)
            for term in query_term_set
        }

        total_kw_weight = (
            sum(query_kw_weights.values())
            or 1.0
        )

        # -------------------------------------------------------------------
        # Signal 4: Phrase and n-gram preparation
        # -------------------------------------------------------------------

        query_phrases = set(proc.phrases)

        query_ngrams = (
            set(proc.bigrams)
            | set(proc.trigrams)
        )

        excluded = excluded_chunk_ids or set()

        scored: List[ScoredChunk] = []

        weights = self._weights

        # -------------------------------------------------------------------
        # Score each knowledge-base chunk
        # -------------------------------------------------------------------

        for idx, chunk in enumerate(self._chunks):

            chunk_tokens = self._chunk_tokens[idx]
            chunk_stems = self._chunk_stems[idx]

            chunk_vocab = (
                chunk_tokens
                | chunk_stems
            )

            chunk_text = self._chunk_low_text[idx]

            # ---------------------------------------------------------------
            # Signal 3: Keyword coverage
            # ---------------------------------------------------------------

            matched_terms = sorted(
                query_term_set & chunk_vocab
            )

            matched_weight = sum(
                query_kw_weights[term]
                for term in matched_terms
            )

            keyword_score = min(
                1.0,
                matched_weight / total_kw_weight,
            )

            # ---------------------------------------------------------------
            # Signal 4: Phrase and n-gram matching
            # ---------------------------------------------------------------

            phrase_hits = 0.0
            phrase_denominator = 0.0

            for phrase in query_phrases:

                phrase_denominator += 1.5

                if (
                    phrase in self._chunk_phrases[idx]
                    or phrase in chunk_text
                ):
                    phrase_hits += 1.5

            for ngram in query_ngrams:

                phrase_denominator += 0.5

                if ngram in self._chunk_ngrams[idx]:
                    phrase_hits += 0.5

            phrase_score = (
                min(
                    1.0,
                    phrase_hits / phrase_denominator,
                )
                if phrase_denominator > 0
                else 0.0
            )

            # ---------------------------------------------------------------
            # Signal 5: Entity matching
            # ---------------------------------------------------------------

            entity_score = 0.0

            if entity_canonicals:

                chunk_entities_low = {
                    entity.lower()
                    for entity in chunk.entities_mentioned
                }

                scope_low = chunk.entity_scope.lower()

                if scope_low in entity_canonicals_low:

                    entity_score = 1.0

                else:

                    overlap = len(
                        entity_canonicals_low
                        & chunk_entities_low
                    )

                    if overlap > 0:

                        entity_score = min(
                            0.85,
                            0.55
                            + 0.25 * (
                                overlap
                                / len(entity_canonicals_low)
                            ),
                        )

                # Skill category alignment
                if (
                    target_categories_set
                    and chunk.category in target_categories_set
                ):
                    entity_score = max(
                        entity_score,
                        0.95,
                    )

                # Technology alignment
                if target_techs_set and (
                    chunk.entity_scope in target_techs_set
                    or any(
                        technology.lower() in chunk_text
                        for technology in target_techs_set
                    )
                ):
                    entity_score = max(
                        entity_score,
                        0.88,
                    )

            # ---------------------------------------------------------------
            # Signal 6: Section-aware intent ranking
            # ---------------------------------------------------------------

            section_score = section_priors.get(
                chunk.chunk_type,
                0.0,
            )

            # ---------------------------------------------------------------
            # Signal 7: Synonym expansion
            # ---------------------------------------------------------------

            if expanded_set:

                synonym_hits = len(
                    expanded_set & chunk_vocab
                )

                synonym_score = min(
                    1.0,
                    synonym_hits / min(
                        len(expanded_set),
                        4,
                    ),
                )

            else:
                synonym_score = 0.0

            # ---------------------------------------------------------------
            # Weighted score fusion
            # ---------------------------------------------------------------

            combined = (
                weights["tfidf"] * float(tfidf_scores[idx])
                + weights["bm25"] * float(bm25_scores[idx])
                + weights["keyword"] * keyword_score
                + weights["phrase"] * phrase_score
                + weights["entity"] * entity_score
                + weights["section"] * section_score
                + weights["synonym"] * synonym_score
            )

            # ---------------------------------------------------------------
            # Project-scope precision guard
            # ---------------------------------------------------------------

            if (
                target_projects_set
                and chunk.entity_type == "project"
                and chunk.entity_scope not in target_projects_set
            ):
                combined *= (
                    self._thresholds.entity_mismatch_penalty
                )

            # ---------------------------------------------------------------
            # Avoid repeating previously displayed chunks
            # ---------------------------------------------------------------

            if chunk.chunk_id in excluded:
                combined *= 0.35

            # ---------------------------------------------------------------
            # Signal breakdown
            # ---------------------------------------------------------------

            signals = SignalBreakdown(
                tfidf=round(
                    float(tfidf_scores[idx]),
                    4,
                ),
                bm25=round(
                    float(bm25_scores[idx]),
                    4,
                ),
                keyword=round(keyword_score, 4),
                phrase=round(phrase_score, 4),
                entity=round(entity_score, 4),
                section=round(section_score, 4),
                synonym=round(synonym_score, 4),
            )

            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    score=round(
                        float(combined),
                        4,
                    ),
                    signals=signals,
                    matched_terms=matched_terms,
                )
            )

        # Sort by descending relevance
        scored.sort(
            key=lambda item: -item.score
        )

        # -------------------------------------------------------------------
        # Diversity-aware result selection
        # -------------------------------------------------------------------

        selected = self._select_diverse_top_k(
            scored,
            analysis,
            top_k=top_k,
        )

        # -------------------------------------------------------------------
        # Confidence and predicate coverage
        # -------------------------------------------------------------------

        predicate_coverage = (
            self._compute_predicate_coverage(
                analysis,
                selected[:5],
                expanded_set,
            )
        )

        confidence = (
            selected[0].score
            if selected
            else 0.0
        )

        # -------------------------------------------------------------------
        # Two-stage confidence gate
        # -------------------------------------------------------------------

        decision, reason = self._gate_decision(
            analysis=analysis,
            top_chunks=selected,
            confidence=confidence,
            predicate_coverage=predicate_coverage,
            is_follow_up=is_follow_up,
        )

        return RetrievalResult(
            query_analysis=analysis,
            scored_chunks=selected,
            confidence=round(confidence, 4),
            predicate_coverage=round(
                predicate_coverage,
                4,
            ),
            decision=decision,
            decision_reason=reason,
            expanded_terms=expanded_terms[:12],
        )

    # -----------------------------------------------------------------------
    # Diversity-aware selection
    # -----------------------------------------------------------------------

    def _select_diverse_top_k(
        self,
        ranked: List[ScoredChunk],
        analysis: QuestionAnalysis,
        top_k: int,
    ) -> List[ScoredChunk]:
        """
        Select relevant chunks while maintaining section and entity diversity.
        """

        effective_k = top_k

        broad_diversity_intents = {
            "SKILLS_OVERVIEW",
            "PROJECT_LIST",
            "CROSS_PROJECT_TECH",
            "INTERNSHIPS",
        }

        if (
            analysis.intent in broad_diversity_intents
            or analysis.is_multi_aspect
        ):
            effective_k = max(top_k, 8)

        selected: List[ScoredChunk] = []
        selected_ids: Set[str] = set()

        def add_chunk(scored_chunk: ScoredChunk) -> None:

            chunk_id = scored_chunk.chunk.chunk_id

            if chunk_id not in selected_ids:
                selected.append(scored_chunk)
                selected_ids.add(chunk_id)

        # Include all explicitly mentioned projects when possible
        if len(analysis.target_projects) >= 2:

            for project in analysis.target_projects:

                for scored_chunk in ranked:

                    if (
                        scored_chunk.chunk.entity_scope == project
                        and scored_chunk.score > 0.15
                    ):
                        add_chunk(scored_chunk)
                        break

        # Include strong evidence for secondary intents
        if analysis.secondary_intents:

            for secondary_intent, _ in (
                analysis.secondary_intents[:2]
            ):

                priors = INTENT_CHUNK_PRIORS.get(
                    secondary_intent,
                    {},
                )

                for scored_chunk in ranked:

                    if (
                        scored_chunk.chunk.chunk_type in priors
                        and scored_chunk.score > 0.18
                    ):
                        add_chunk(scored_chunk)
                        break

        # Include matching projects for cross-project technology questions
        if (
            analysis.intent == "CROSS_PROJECT_TECH"
            and analysis.target_technologies
        ):

            for scored_chunk in ranked:

                if (
                    scored_chunk.chunk.entity_type == "project"
                    and scored_chunk.signals.entity >= 0.8
                    and scored_chunk.score > 0.25
                ):
                    add_chunk(scored_chunk)

        # Include all available skill categories for a broad skills query
        if analysis.intent == "SKILLS_OVERVIEW":

            for scored_chunk in ranked:

                if (
                    scored_chunk.chunk.chunk_type == "skill_category"
                ):
                    add_chunk(scored_chunk)

        # Include internship records for internship overview questions
        if analysis.intent in (
            "INTERNSHIP_OVERVIEW",
            "INTERNSHIPS",
        ):

            for scored_chunk in ranked:

                if (
                    scored_chunk.chunk.chunk_type
                    in ("internship", "internship_item", "internship_overview")
                    and scored_chunk.score > 0.15
                ):
                    add_chunk(scored_chunk)

        # Fill remaining slots using highest-scoring chunks
        entity_counts: Dict[str, int] = {}

        max_per_entity = (
            3
            if (
                analysis.is_multi_aspect
                or analysis.intent in (
                    "PROJECT_LIST",
                    "CROSS_PROJECT_TECH",
                )
            )
            else effective_k
        )

        for scored_chunk in ranked:

            if len(selected) >= effective_k:
                break

            chunk_id = scored_chunk.chunk.chunk_id

            if chunk_id in selected_ids:
                continue

            entity_scope = scored_chunk.chunk.entity_scope

            entity_count = entity_counts.get(
                entity_scope,
                0,
            )

            if (
                entity_count >= max_per_entity
                and len(ranked) > effective_k
            ):
                continue

            add_chunk(scored_chunk)

            entity_counts[entity_scope] = entity_count + 1

        selected.sort(
            key=lambda item: -item.score
        )

        return selected[:effective_k]

    # -----------------------------------------------------------------------
    # Predicate coverage
    # -----------------------------------------------------------------------

    def _compute_predicate_coverage(
        self,
        analysis: QuestionAnalysis,
        top_chunks: Sequence[ScoredChunk],
        expanded_set: Set[str],
    ) -> float:
        """
        Measure how much of the question's meaningful predicate information
        is supported by the retrieved portfolio evidence.
        """

        predicates = analysis.predicate_terms

        if not predicates:
            return 1.0

        combined_text = " ".join(
            scored_chunk.chunk.index_text.lower()
            for scored_chunk in top_chunks
        )

        combined_vocab: Set[str] = set()

        chunk_index_map = {
            chunk.chunk_id: index
            for index, chunk in enumerate(self._chunks)
        }

        for scored_chunk in top_chunks:

            index = chunk_index_map.get(
                scored_chunk.chunk.chunk_id
            )

            if index is None:
                continue

            combined_vocab |= (
                self._chunk_tokens[index]
                | self._chunk_stems[index]
            )

        # Resolve fuzzy entity matches
        fuzzy_to_canonical = {
            entity.matched_text.lower(): entity.canonical_name.lower()
            for entity in analysis.entities
            if entity.match_kind in ("fuzzy", "alias")
        }

        matched = 0.0

        for predicate in predicates:

            stem = self._preprocessor.stemmer.stem(
                predicate
            )

            canonical = fuzzy_to_canonical.get(
                predicate
            )

            if (
                predicate in combined_vocab
                or stem in combined_vocab
                or predicate in combined_text
                or (
                    canonical
                    and (
                        canonical in combined_text
                        or canonical in combined_vocab
                    )
                )
            ):
                matched += 1.0

            else:

                # Check curated synonyms for this predicate
                _, expansion_map = self._synonym_expander.expand(
                    [predicate],
                    [stem],
                    max_per_term=6,
                )

                synonym_candidates = (
                    set(expansion_map.get(predicate, []))
                    | set(expansion_map.get(stem, []))
                )

                if any(
                    synonym in combined_vocab
                    or synonym in combined_text
                    for synonym in synonym_candidates
                ):
                    matched += 0.75

                elif any(
                    term in combined_vocab
                    for term in expanded_set
                    if term == predicate or term == stem
                ):
                    matched += 0.75

        return min(
            1.0,
            matched / len(predicates),
        )

    # -----------------------------------------------------------------------
    # Two-stage confidence gating
    # -----------------------------------------------------------------------

    def _gate_decision(
        self,
        analysis: QuestionAnalysis,
        top_chunks: Sequence[ScoredChunk],
        confidence: float,
        predicate_coverage: float,
        is_follow_up: bool,
    ) -> Tuple[str, str]:
        """
        Apply two-stage query validation.

        Stage 1:
            Detect questions unrelated to Jaya's portfolio.

        Stage 2:
            Detect portfolio questions whose requested facts are not
            supported by input.txt.
        """

        core_entities = [
            entity
            for entity in analysis.entities
            if entity.entity_type in CORE_PORTFOLIO_ENTITY_TYPES
        ]

        top_lexical = max(
            (
                max(
                    scored_chunk.signals.tfidf,
                    scored_chunk.signals.bm25,
                    scored_chunk.signals.keyword,
                )
                for scored_chunk in top_chunks[:2]
            ),
            default=0.0,
        )

        # -------------------------------------------------------------------
        # Stage 1: Out-of-domain detection
        # -------------------------------------------------------------------

        if not core_entities and not is_follow_up:

            if (
                analysis.intent == "OUT_OF_DOMAIN"
                and not analysis.has_portfolio_anchor
            ):
                return (
                    "out_of_domain",
                    "Question classified as outside Jaya's portfolio domain.",
                )

            # General location questions without portfolio context
            if (
                analysis.entities
                and all(
                    entity.entity_type == "location"
                    for entity in analysis.entities
                )
            ):

                if (
                    predicate_coverage < 0.50
                    or analysis.intent == "OUT_OF_DOMAIN"
                ):
                    return (
                        "out_of_domain",
                        "Location query has no relevant portfolio context.",
                    )

            if (
                not analysis.has_portfolio_anchor
                and (
                    top_lexical
                    < self._thresholds.out_of_domain_score
                    or (
                        analysis.predicate_terms
                        and predicate_coverage < 0.45
                    )
                )
            ):
                return (
                    "out_of_domain",
                    (
                        f"Low lexical relevance ({top_lexical:.2f}) "
                        "and no portfolio anchor."
                    ),
                )

        # -------------------------------------------------------------------
        # Stage 2: Unsupported portfolio fact detection
        # -------------------------------------------------------------------

        top_text_blob = " ".join(
            scored_chunk.chunk.index_text.lower()
            for scored_chunk in top_chunks[:4]
        )

        # 2a. Explicitly requested unsupported attributes
        if analysis.unsupported_cues:

            cue_terms = [
                cue.split(":", 1)[1]
                if ":" in cue
                else cue
                for cue in analysis.unsupported_cues
            ]

            cue_grounded = any(
                re.search(
                    rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])",
                    top_text_blob,
                )
                for term in cue_terms
                if term
            )

            if not cue_grounded:
                return (
                    "unsupported",
                    (
                        "Portfolio query requests unsupported "
                        f"attribute(s): {', '.join(analysis.unsupported_cues)}."
                    ),
                )

        # 2b. Unknown technologies
        if (
            analysis.unknown_technologies
            and not analysis.target_technologies
        ):
            return (
                "unsupported",
                (
                    "Queried technology is not listed in Jaya's portfolio: "
                    f"{', '.join(analysis.unknown_technologies)}."
                ),
            )

        # 2c. Missing predicate evidence
        if (
            analysis.predicate_terms
            and predicate_coverage
            < self._thresholds.min_predicate_coverage
            and analysis.intent not in BROAD_ANCHOR_INTENTS
        ):
            return (
                "unsupported",
                (
                    f"Low predicate coverage ({predicate_coverage:.2f}) "
                    "for portfolio query."
                ),
            )

        # Catch questions about unsupported personal attributes
        if (
            analysis.predicate_terms
            and predicate_coverage < 0.25
            and not analysis.target_projects
            and not analysis.target_technologies
            and not analysis.target_skill_categories
        ):
            return (
                "unsupported",
                (
                    "Query predicate terms are not supported by "
                    "the portfolio knowledge base: "
                    f"{', '.join(analysis.predicate_terms)}."
                ),
            )

        # Catch unsupported boolean and attribute questions
        if (
            analysis.predicate_terms
            and predicate_coverage == 0.0
            and analysis.question_type in (
                "BOOLEAN_VERIFY",
                "WHEN",
                "WHO",
                "WHERE",
                "WHAT",
            )
            and len(analysis.predicate_terms) >= 1
        ):
            return (
                "unsupported",
                (
                    "No retrieved portfolio evidence supports "
                    f"the requested information: "
                    f"{', '.join(analysis.predicate_terms)}."
                ),
            )

        # 2d. Overall confidence floor
        if (
            confidence < self._thresholds.unsupported_score
            and top_lexical < 0.25
        ):

            if analysis.has_portfolio_anchor or is_follow_up:
                return (
                    "unsupported",
                    (
                        f"Retrieval confidence ({confidence:.2f}) "
                        "is below the supported-answer threshold."
                    ),
                )

            return (
                "out_of_domain",
                (
                    f"Retrieval confidence ({confidence:.2f}) "
                    "is below the out-of-domain threshold."
                ),
            )

        return (
            "answer",
            "Grounded portfolio evidence retrieved successfully.",
        )
