"""Protected rule-based morphological stemmer/lemmatizer for Jaya's portfolio."""

from __future__ import annotations

import re
from typing import Iterable, Set


# Explicit mappings for common irregular forms.
IRREGULAR_LEMMAS = {
    # Verbs and inflectional forms
    "built": "build",
    "building": "build",
    "builds": "build",
    "developed": "develop",
    "developing": "develop",
    "develops": "develop",
    "created": "create",
    "creating": "create",
    "creates": "create",
    "designed": "design",
    "designing": "design",
    "designs": "design",
    "implemented": "implement",
    "implementing": "implement",
    "implements": "implement",
    "used": "use",
    "using": "use",
    "uses": "use",
    "worked": "work",
    "working": "work",
    "works": "work",
    "running": "run",
    "runs": "run",
    "ran": "run",
    "made": "make",
    "making": "make",
    "does": "do",
    "did": "do",
    "done": "do",
    "has": "have",
    "had": "have",
    "having": "have",
    "was": "be",
    "were": "be",
    "been": "be",
    "is": "be",
    "are": "be",
    "am": "be",
    "specializes": "specialize",
    "specializing": "specialize",
    "specialized": "specialize",
    "focuses": "focus",
    "focusing": "focus",
    "focused": "focus",
    "explores": "explore",
    "exploring": "explore",
    "explored": "explore",
    "prioritizes": "prioritize",
    "prioritizing": "prioritize",
    "solves": "solve",
    "solving": "solve",
    "solved": "solve",
    "connects": "connect",
    "connecting": "connect",
    "connected": "connect",
    "analyzes": "analyze",
    "analyzing": "analyze",
    "analyzed": "analyze",
    "processes": "process",
    "processing": "process",
    "processed": "process",
    "retrieves": "retrieve",
    "retrieving": "retrieve",
    "retrieved": "retrieve",
    "generates": "generate",
    "generating": "generate",
    "generated": "generate",
    "extracts": "extract",
    "extracting": "extract",
    "extracted": "extract",
    "classifies": "classify",
    "classifying": "classify",
    "classified": "classify",
    "manages": "manage",
    "managing": "manage",
    "managed": "manage",
    "organizes": "organize",
    "organizing": "organize",
    "organized": "organize",
    "supports": "support",
    "supporting": "support",
    "supported": "support",
    "improves": "improve",
    "improving": "improve",
    "improved": "improve",
    "learns": "learn",
    "learning": "learn",
    "learned": "learn",
    "builds": "build",
    "studies": "study",
    "studying": "study",
    "studied": "study",

    # Nouns and domain plurals
    "technologies": "technology",
    "techs": "tech",
    "capabilities": "capability",
    "companies": "company",
    "projects": "project",
    "systems": "system",
    "applications": "application",
    "skills": "skill",
    "frameworks": "framework",
    "libraries": "library",
    "languages": "language",
    "databases": "database",
    "models": "model",
    "pipelines": "pipeline",
    "embeddings": "embedding",
    "transformers": "transformer",
    "architectures": "architecture",
    "principles": "principle",
    "challenges": "challenge",
    "decisions": "decision",
    "lessons": "lesson",
    "insights": "insight",
    "outcomes": "outcome",
    "results": "result",
    "experiences": "experience",
    "backgrounds": "background",
    "qualifications": "qualification",
    "universities": "university",
    "degrees": "degree",
    "students": "student",
    "engineers": "engineer",
    "developers": "developer",
    "years": "year",
    "certifications": "certification",
    "achievements": "achievement",
    "interests": "interest",
    "reviews": "review",
    "customers": "customer",
    "documents": "document",
    "chunks": "chunk",
    "questions": "question",
    "answers": "answer",
    "sentences": "sentence",
    "classifications": "classification",
    "categories": "category",
    "entities": "entity",
    "technicians": "technician",
    "dashboards": "dashboard",
    "visualizations": "visualization",
    "reports": "report",
    "files": "file",
    "tracks": "track",
    "performances": "performance",
    "showcases": "showcase",
    "awards": "award",
    "principles": "principle",
    "objectives": "objective",
    "goals": "goal",
    "tools": "tool",
    "functions": "function",
    "features": "feature",
    "technologists": "technologist",
}


# Technical names, acronyms, programming languages,
# frameworks, project names, and proper nouns that
# must never be damaged by suffix stripping.

DEFAULT_PROTECTED_WORDS = {
    # Personal identity
    "jaya",
    "sonica",
    "jaya sonica",
    "rit",

    # Education and institutions
    "rajalakshmi",
    "institute",
    "technology",
    "chennai",
    "thiruvallur",
    "tamil",
    "nadu",
    "india",
    "griffin",
    "london",
    "abs",
    "vidya",
    "mandhir",

    # Internship organization
    "viyan",
    "infotech",

    # Project names
    "trackora",
    "rag",

    # Programming languages
    "python",
    "c",
    "java",
    "javascript",
    "sql",

    # AI and machine learning
    "ai",
    "ml",
    "nlp",
    "genai",
    "llm",
    "llms",
    "bert",
    "gpt",
    "gpt-2",
    "t5",
    "yolo",
    "opencv",
    "pytorch",
    "tensorflow",
    "sklearn",
    "scikit-learn",

    # RAG and retrieval technologies
    "faiss",
    "bm25",
    "ollama",
    "sqlite",
    "fastapi",
    "sentence",
    "transformers",
    "cross-encoder",
    "tf-idf",
    "tfidf",

    # Data science and analytics
    "pandas",
    "numpy",
    "tableau",
    "excel",
    "chart.js",
    "power",
    "bi",

    # Frontend technologies
    "react",
    "html",
    "html5",
    "css",
    "css3",
    "flutter",
    "tailwind",
    "figma",
    "vite",
    "framer",
    "motion",
    "three.js",

    # Backend technologies
    "django",
    "node",
    "postgresql",
    "rest",
    "api",
    "apis",

    # Development tools
    "git",
    "github",
    "jupyter",
    "vscode",
    "linux",
    "red",
    "hat",

    # Music-related names and terms in input.txt
    "veena",
    "isai",
    "kalaimani",
    "music",
}


VOWEL_RE = re.compile(r"[aeiouy]")


class ProtectedStemmer:
    """
    Lightweight rule-based stemmer/lemmatizer.

    Protects technical acronyms, framework names, programming languages,
    project names, and proper nouns from destructive over-stemming.
    """

    def __init__(
        self,
        protected_terms: Iterable[str] = (),
    ) -> None:
        self._protected: Set[str] = set(DEFAULT_PROTECTED_WORDS)

        for term in protected_terms:
            clean = term.lower().strip()

            if not clean:
                continue

            self._protected.add(clean)

            for part in re.split(r"[\s/,&()]+", clean):
                if len(part) >= 2:
                    self._protected.add(part)

    def stem(self, token: str) -> str:
        low = token.lower().strip()

        if not low or len(low) <= 2:
            return low

        # Preserve technical terms and identifiers.
        if (
            low in self._protected
            or any(
                char in low
                for char in (
                    ".", "/", "@", "+", "$", "%",
                    "<", ">", "_", "#"
                )
            )
            or any(char.isdigit() for char in low)
        ):
            return low

        # Apply explicit irregular mappings first.
        if low in IRREGULAR_LEMMAS:
            return IRREGULAR_LEMMAS[low]

        # Preserve hyphenated technical and compound terms.
        if "-" in low:
            return low

        word = low

        # Step 1: Plural forms.
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"

        elif word.endswith("sses") and len(word) > 5:
            word = word[:-2]

        elif word.endswith(
            ("ches", "shes", "xes", "zes")
        ) and len(word) > 5:
            word = word[:-2]

        elif (
            word.endswith("s")
            and not word.endswith(("ss", "us", "is", "os"))
            and len(word) > 3
        ):
            word = word[:-1]

        if word in IRREGULAR_LEMMAS:
            return IRREGULAR_LEMMAS[word]

        # Step 2: Common noun and adjective suffixes.
        for suffix in (
            "ation",
            "ition",
            "ment",
            "ness",
            "able",
            "ible",
            "less",
            "fully",
        ):
            if (
                word.endswith(suffix)
                and len(word) - len(suffix) >= 4
            ):
                candidate = word[:-len(suffix)]

                if VOWEL_RE.search(candidate):
                    return candidate

        # Step 3: Progressive verb endings.
        if word.endswith("ing") and len(word) > 5:
            base = word[:-3]

            if VOWEL_RE.search(base):
                if (
                    len(base) >= 3
                    and base[-1] == base[-2]
                    and base[-1] not in "lsz"
                ):
                    base = base[:-1]

                return base

        # Step 4: Past-tense endings.
        if word.endswith("ed") and len(word) > 4:
            base = word[:-2]

            if VOWEL_RE.search(base):
                if (
                    len(base) >= 3
                    and base[-1] == base[-2]
                    and base[-1] not in "lsz"
                ):
                    base = base[:-1]

                return base

        # Step 5: Adverb endings.
        if word.endswith("ly") and len(word) > 5:
            base = word[:-2]

            if VOWEL_RE.search(base):
                return base

        return word