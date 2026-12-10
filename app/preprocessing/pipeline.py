"""Unified text preprocessing engine for Jaya Sonica's portfolio chatbot."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Set

from app.models import DocumentChunk, KnowledgeCatalog, ProcessedText

from .stemmer import ProtectedStemmer
from .tokenizer import TechnicalTokenizer, normalize_text


# Stop words are removed only from retrieval_tokens.
# Linguistic tokens and protected technical terms are preserved.

RETRIEVAL_STOP_WORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "for",
    "from", "get", "give", "got", "had", "has", "have", "he",
    "her", "here", "him", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "know", "like", "me", "more",
    "my", "of", "on", "or", "our", "please", "say", "she",
    "should", "show", "so", "some", "tell", "than", "that",
    "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "us", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "whom", "why",
    "will", "with", "would", "you", "your",
}


# Portfolio-specific phrases based on Jaya's input.txt.
# These phrases help preserve multi-word technical concepts,
# project names, academic terms, and professional terminology.

CURATED_DOMAIN_PHRASES: Set[str] = {
    # Profile and professional identity
    "jaya sonica",
    "jaya sonica s",
    "ai data science engineer",
    "ai and data science",
    "ai ml developer",
    "professional overview",
    "professional summary",
    "professional headline",
    "engineering introduction",
    "development philosophy",
    "engineering principles",
    "learn by building",
    "problem solving",
    "practical innovation",

    # Education
    "bachelor of technology",
    "b tech",
    "artificial intelligence",
    "data science",
    "artificial intelligence and data science",
    "rajalakshmi institute of technology",
    "rit chennai",
    "pre final year",
    "academic status",
    "school education",
    "abs vidya mandhir",
    "class 10",
    "class 12",

    # Internship
    "viyan infotech",
    "ai and machine learning intern",
    "machine learning intern",
    "professional development",
    "python based ai development",
    "data preprocessing",
    "model development",
    "ai application development",
    "ai application integration",

    # General AI and ML
    "machine learning",
    "deep learning",
    "machine learning fundamentals",
    "deep learning fundamentals",
    "natural language processing",
    "generative ai",
    "large language models",
    "large language model",
    "llm applications",
    "transformer architecture",
    "transformer architectures",
    "attention mechanisms",
    "hugging face transformers",
    "computer vision",
    "image recognition",
    "face recognition",
    "sentiment analysis",
    "intelligent automation",

    # RAG and document processing
    "retrieval augmented generation",
    "rag based document question answering",
    "document question answering system",
    "document processing",
    "document understanding",
    "question answering",
    "user uploaded documents",
    "pdf text extraction",
    "text extraction",
    "text chunking",
    "intelligent text chunking",
    "sentence transformers",
    "vector embeddings",
    "embedding generation",
    "vector databases",
    "vector similarity search",
    "semantic search",
    "similarity search",
    "faiss based similarity search",
    "bm25 retrieval",
    "hybrid retrieval",
    "hybrid document retrieval",
    "cross encoder reranking",
    "context aware answer generation",
    "large language model integration",
    "ollama",
    "local language models",

    # Customer Intelligence project
    "ai customer intelligence system",
    "customer intelligence",
    "customer reviews",
    "customer review analysis",
    "customer feedback",
    "customer feedback analysis",
    "text preprocessing",
    "tf idf",
    "tf-idf",
    "logistic regression",
    "sentiment classification",
    "positive sentiment",
    "negative sentiment",
    "neutral sentiment",
    "named entity recognition",
    "bert based named entity recognition",
    "information extraction",
    "unstructured text",

    # Trackora project
    "trackora",
    "karaoke track management",
    "karaoke track storage",
    "audio file management",
    "video file management",
    "audio and video",
    "audio video tracks",
    "mobile and desktop",
    "mobile application development",
    "desktop application development",
    "flutter",

    # Programming languages
    "programming languages",
    "object oriented programming",
    "structured programming",
    "python development",
    "javascript development",
    "database querying",

    # AI/ML technologies
    "scikit learn",
    "scikit-learn",
    "pytorch",
    "tensorflow",
    "opencv",
    "yolo",
    "bert",
    "gpt 2",
    "gpt-2",
    "t5",
    "hugging face",

    # LLM and RAG technologies
    "faiss",
    "sentence transformers",
    "cross encoder",
    "cross encoder reranking",
    "prompt engineering",
    "llm integration",
    "document retrieval",

    # Data science and BI
    "data analytics",
    "business intelligence",
    "power bi",
    "microsoft power bi",
    "data visualization",
    "data analysis",
    "exploratory data analysis",
    "data preprocessing",
    "interactive dashboard development",
    "dashboard development",
    "data analysis and reporting",
    "kpi monitoring",
    "data interpretation",
    "microsoft excel",
    "chart js",
    "chart.js",

    # Frontend development
    "frontend development",
    "front end development",
    "user interface",
    "ui ux design",
    "ui ux",
    "responsive ui development",
    "react js",
    "react.js",
    "html5",
    "css3",
    "tailwind css",
    "figma prototyping",

    # Backend and databases
    "backend development",
    "back end development",
    "python backend development",
    "rest api development",
    "api integration",
    "fastapi",
    "node js",
    "node.js",
    "database integration",
    "database management",
    "postgresql",
    "sqlite",
    "git and github",
    "jupyter notebook",
    "red hat linux",

    # Software engineering
    "full stack application development",
    "full stack ai application development",
    "software architecture",
    "software development",
    "application development",
    "clean architecture",
    "maintainable code",
    "end to end projects",
    "system workflow",
    "technology stack",
    "tech stack",
    "key engineering focus",

    # Career and professional interests
    "career objective",
    "professional interests",
    "areas of interest",
    "ai engineer",
    "machine learning engineer",
    "generative ai developer",
    "llm application developer",
    "rag engineer",
    "python developer",
    "ai software developer",
    "full stack ai developer",
    "data analyst",
    "business intelligence developer",
    "real world challenges",
    "real world problems",
    "intelligent systems",

    # Design and creative interests
    "modern user interfaces",
    "futuristic user interfaces",
    "interactive web experiences",
    "3d visuals",
    "smooth animations",
    "creative frontend development",
    "framer motion",
    "three js",
    "three.js",
    "react three fiber",
    "react bits",
    "lucide react",

    # Music journey included in input.txt
    "music journey",
    "veena performance",
    "veena artist",
    "isai kalaimani",
    "griffin college of london",
    "diploma in music",
    "best young veena artist",
    "stage performances",
    "television showcases",
    "media recognition",
    "artistic expression",
    "continuous learning",

    # Contact and location
    "contact information",
    "professional links",
    "linkedin profile",
    "github profile",
    "thiruvallur tamil nadu",
    "tamil nadu india",
}


class TextPreprocessingEngine:
    """
    Coordinates:
    - Text normalization
    - Technical-safe tokenization
    - Retrieval stop-word handling
    - Protected morphological stemming
    - Bigram and trigram extraction
    - Domain phrase extraction
    - TF-IDF-based keyword extraction

    The engine is designed around the terminology in Jaya's portfolio.
    """

    def __init__(
        self,
        protected_terms: Iterable[str] = (),
        domain_phrases: Iterable[str] = (),
    ) -> None:
        self._protected_terms: Set[str] = {
            term.lower().strip()
            for term in protected_terms
            if term.strip()
        }

        self._domain_phrases: Set[str] = set(CURATED_DOMAIN_PHRASES)

        for phrase in domain_phrases:
            clean = normalize_text(phrase).lower()

            if " " in clean and len(clean) >= 4:
                self._domain_phrases.add(clean)

        self.tokenizer = TechnicalTokenizer(
            protected_terms=self._protected_terms
        )

        self.stemmer = ProtectedStemmer(
            protected_terms=self._protected_terms
        )

        self._corpus_idf: Dict[str, float] = {}

    @classmethod
    def from_catalog(
        cls,
        catalog: KnowledgeCatalog,
    ) -> "TextPreprocessingEngine":
        """
        Build a preprocessor using technologies, entities,
        and project names available in the knowledge catalog.
        """

        protected: Set[str] = set()
        phrases: Set[str] = set()

        for technology in catalog.all_technologies:
            clean = technology.lower().strip()

            if clean:
                protected.add(clean)

                if " " in clean:
                    phrases.add(clean)

        for alias, (canonical, _) in catalog.entity_aliases.items():
            alias_clean = alias.lower().strip()
            canonical_clean = canonical.lower().strip()

            if alias_clean:
                protected.add(alias_clean)

                if " " in alias_clean:
                    phrases.add(alias_clean)

            if canonical_clean:
                protected.add(canonical_clean)

                if " " in canonical_clean:
                    phrases.add(canonical_clean)

        for project in catalog.projects:
            slug = project.slug.lower().strip()
            name = project.name.lower().strip()

            if slug:
                protected.add(slug)

            if name:
                protected.add(name)
                phrases.add(name)

        engine = cls(
            protected_terms=protected,
            domain_phrases=phrases,
        )

        engine.fit_corpus_idf(catalog.chunks)

        return engine

    def fit_corpus_idf(
        self,
        chunks: List[DocumentChunk],
    ) -> Dict[str, float]:
        """
        Compute smooth IDF weights across document chunks
        and populate each chunk's keywords.
        """

        doc_freq: Counter[str] = Counter()
        total_docs = max(len(chunks), 1)

        chunk_processed: List[ProcessedText] = []

        for chunk in chunks:
            processed = self.process(chunk.index_text)
            chunk_processed.append(processed)

            unique_terms = (
                set(processed.retrieval_tokens)
                | set(processed.stems)
            )

            for term in unique_terms:
                doc_freq[term] += 1

        self._corpus_idf = {
            term: math.log(
                (total_docs + 1.0) / (frequency + 1.0)
            ) + 1.0
            for term, frequency in doc_freq.items()
        }

        for chunk, processed in zip(chunks, chunk_processed):
            chunk.keywords = self.extract_keywords_from_processed(
                processed,
                top_n=12,
            )

        return self._corpus_idf

    @property
    def corpus_idf(self) -> Dict[str, float]:
        return self._corpus_idf

    def process(self, text: str) -> ProcessedText:
        """
        Normalize and tokenize text while preserving
        important portfolio-specific technical terminology.
        """

        norm = normalize_text(text)

        linguistic_tokens, tech_tokens = self.tokenizer.tokenize(norm)

        tech_set = (
            set(tech_tokens)
            | self._protected_terms
        )

        retrieval_tokens = [
            token
            for token in linguistic_tokens
            if (
                token not in RETRIEVAL_STOP_WORDS
                or token in tech_set
            )
            and (
                len(token) >= 2
                or token in tech_set
            )
        ]

        # Preserve important single-character technical terms such as C.
        stems = [
            self.stemmer.stem(token)
            for token in retrieval_tokens
        ]

        bigrams = self._extract_ngrams(
            linguistic_tokens,
            2,
        )

        trigrams = self._extract_ngrams(
            linguistic_tokens,
            3,
        )

        phrases = self._extract_phrases(
            norm,
            bigrams,
            trigrams,
        )

        return ProcessedText(
            original=text,
            normalized=norm,
            linguistic_tokens=linguistic_tokens,
            retrieval_tokens=retrieval_tokens,
            stems=stems,
            bigrams=bigrams,
            trigrams=trigrams,
            phrases=phrases,
            technical_tokens=list(dict.fromkeys(tech_tokens)),
        )

    def extract_keywords(
        self,
        text: str,
        top_n: int = 8,
    ) -> List[str]:
        return self.extract_keywords_from_processed(
            self.process(text),
            top_n=top_n,
        )

    def extract_keywords_from_processed(
        self,
        proc: ProcessedText,
        top_n: int = 8,
    ) -> List[str]:
        """
        Rank candidate keywords using TF-IDF.

        Technical terms receive a relevance boost.
        Recognized domain phrases are also included.
        """

        counts = Counter(proc.retrieval_tokens)

        tech_set = (
            set(proc.technical_tokens)
            | self._protected_terms
        )

        default_idf = (
            max(self._corpus_idf.values()) * 0.95
            if self._corpus_idf
            else 2.0
        )

        scores: Dict[str, float] = {}

        for token, frequency in counts.items():
            tf = 1.0 + math.log(frequency)

            idf = self._corpus_idf.get(
                token,
                default_idf,
            )

            boost = 1.35 if token in tech_set else 1.0

            scores[token] = tf * idf * boost

        # Give recognized portfolio phrases additional relevance.
        for phrase in proc.phrases:
            scores[phrase] = (
                scores.get(phrase, 0.0)
                + (default_idf * 1.45)
            )

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        return [
            term
            for term, _ in ranked[:top_n]
        ]

    @staticmethod
    def _extract_ngrams(
        tokens: List[str],
        n: int,
    ) -> List[str]:
        """Extract unique bigrams or trigrams."""

        if len(tokens) < n:
            return []

        ngrams: List[str] = []

        for index in range(len(tokens) - n + 1):
            window = tokens[index:index + n]

            if all(
                token in RETRIEVAL_STOP_WORDS
                for token in window
            ):
                continue

            ngrams.append(" ".join(window))

        return list(dict.fromkeys(ngrams))

    def _extract_phrases(
        self,
        norm_text: str,
        bigrams: List[str],
        trigrams: List[str],
    ) -> List[str]:
        """Extract recognized portfolio phrases from normalized text."""

        low = norm_text.lower()

        found: List[str] = []
        seen: Set[str] = set()

        for phrase in sorted(
            self._domain_phrases,
            key=len,
            reverse=True,
        ):
            if phrase in seen:
                continue

            pattern = (
                rf"(?<![a-z0-9])"
                rf"{re.escape(phrase)}"
                rf"(?![a-z0-9])"
            )

            if re.search(pattern, low):
                found.append(phrase)
                seen.add(phrase)

        for gram in trigrams + bigrams:
            if (
                gram in self._domain_phrases
                and gram not in seen
            ):
                found.append(gram)
                seen.add(gram)

        return found