
"""Custom synonym and acronym dictionary for Jaya Sonica's portfolio."""

from __future__ import annotations

from typing import Dict, List, Sequence, Set, Tuple


# Curated portfolio-domain synonym groups.
# Rule-based expansion only; no external word vectors.

SYNONYM_GROUPS: List[Set[str]] = [
    {
        "stack", "technology", "technologies", "tech",
        "tool", "tools", "framework", "frameworks",
        "library", "libraries"
    },
    {
        "skill", "skills", "capability", "capabilities",
        "proficiency", "expertise", "competency",
        "specialization", "specialize"
    },
    {
        "project", "projects", "work", "built",
        "developed", "created", "implemented",
        "application", "applications"
    },
    {
        "profile", "portfolio", "bio", "background",
        "overview", "summary", "introduction",
        "identity", "about"
    },
    {
        "contact", "reach", "email", "mail",
        "connect", "github", "linkedin"
    },
    {
        "education", "academic", "academics",
        "degree", "qualification", "college",
        "university", "institution", "cgpa"
    },
    {
        "internship", "internships", "experience",
        "training", "intern", "professional experience",
        "work experience"
    },
    {
        "career", "career goal", "career objective",
        "ambition", "aspiration", "future goal",
        "professional goal"
    },
    {
        "interest", "interests", "interested",
        "focus", "specialization", "domain",
        "areas of interest"
    },
    {
        "ai", "artificial intelligence",
        "machine learning", "ml", "deep learning",
        "dl", "neural network", "neural networks"
    },
    {
        "generative ai", "genai", "llm",
        "llms", "large language model",
        "large language models", "transformer",
        "transformers"
    },
    {
        "natural language processing", "nlp",
        "text processing", "text analysis",
        "sentiment analysis", "named entity recognition",
        "ner"
    },
    {
        "rag", "retrieval augmented generation",
        "retrieval", "document question answering",
        "document chatbot", "question answering",
        "hybrid search", "semantic search"
    },
    {
        "vector database", "vector databases",
        "vector store", "vector stores",
        "embeddings", "embedding",
        "similarity search", "faiss"
    },
    {
        "computer vision", "cv", "image recognition",
        "face recognition", "object detection",
        "opencv", "yolo"
    },
    {
        "data analytics", "data analysis",
        "analytics", "data processing",
        "data visualization", "exploratory data analysis",
        "eda"
    },
    {
        "business intelligence", "bi",
        "power bi", "tableau", "dashboard",
        "dashboards", "reporting", "visualization"
    },
    {
        "python", "programming", "programming language",
        "coding", "development"
    },
    {
        "frontend", "front-end", "ui",
        "user interface", "interface",
        "react", "html", "html5",
        "css", "css3", "javascript"
    },
    {
        "backend", "back-end", "server",
        "api", "rest api", "fastapi",
        "django", "node.js"
    },
    {
        "database", "databases", "sql",
        "postgresql", "sqlite", "data storage"
    },
    {
        "machine learning model", "ml model",
        "classification", "classifier",
        "logistic regression", "tf-idf",
        "scikit-learn", "sklearn"
    },
    {
        "bert", "gpt", "gpt-2", "t5",
        "hugging face", "huggingface",
        "pretrained model", "language model"
    },
    {
        "engineering", "software engineering",
        "development", "software development",
        "application development"
    },
    {
        "architecture", "system design",
        "design", "components", "pipeline",
        "workflow", "implementation"
    },
    {
        "challenge", "challenges", "difficulty",
        "difficulties", "problem", "problems",
        "issue", "issues"
    },
    {
        "decision", "decisions", "tradeoff",
        "trade-off", "rationale", "choice"
    },
    {
        "lesson", "lessons", "takeaway",
        "takeaways", "insight", "insights",
        "learned"
    },
    {
        "philosophy", "principle", "principles",
        "mindset", "values", "approach",
        "problem solving", "innovation"
    },
    {
        "location", "where", "city",
        "place", "based in", "thiruvallur",
        "tamil nadu", "chennai", "india"
    },
    {
        "positive", "positive sentiment",
        "favorable", "good feedback"
    },
    {
        "negative", "negative sentiment",
        "unfavorable", "bad feedback"
    },
    {
        "neutral", "neutral sentiment",
        "mixed feedback"
    },
    {
        "mobile application", "mobile app",
        "flutter", "cross platform",
        "audio", "video", "karaoke",
        "track management"
    },
]


class PortfolioSynonymExpander:
    """
    Expands query tokens and stems using curated portfolio-domain
    synonym groups.

    Expanded terms are returned separately from original query terms,
    allowing exact query terms to receive higher retrieval weight.
    """

    def __init__(self) -> None:
        self._lookup: Dict[str, Set[str]] = {}

        for group in SYNONYM_GROUPS:
            norm_group = {
                term.lower().strip()
                for term in group
                if term.strip()
            }

            for term in norm_group:
                self._lookup.setdefault(term, set()).update(
                    norm_group - {term}
                )

    def expand(
        self,
        tokens: Sequence[str],
        stems: Sequence[str],
        max_per_term: int = 5,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        """
        Return:
            expanded_terms:
                Additional terms for retrieval.

            source_to_expansions:
                Mapping between each original term and its expansions.

        Terms already present in the original query are excluded.
        """

        existing = (
            {term.lower() for term in tokens}
            | {stem.lower() for stem in stems}
        )

        expanded: List[str] = []
        seen: Set[str] = set()
        mapping: Dict[str, List[str]] = {}

        for term in dict.fromkeys(list(tokens) + list(stems)):
            low = term.lower()
            candidates = self._lookup.get(low)

            if not candidates:
                continue

            picked: List[str] = []

            for candidate in sorted(candidates):
                if candidate in existing or candidate in seen:
                    continue

                picked.append(candidate)
                expanded.append(candidate)
                seen.add(candidate)

                if len(picked) >= max_per_term:
                    break

            if picked:
                mapping[low] = picked

        return expanded, mapping