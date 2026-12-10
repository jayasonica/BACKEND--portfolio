"""Technical-safe text normalization and tokenization for Jaya Sonica's portfolio."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Set, Tuple


TOKEN_MASTER_RE = re.compile(
    r"""
    (?P<url>https?://[^\s,;)>\]]+)
    | (?P<email>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})
    | (?P<metric>(?:[<>]=?|\$)?\d+(?:[.,]\d+)?(?:\+|ms|min|hrs?|%|[kKmM]\+?|x|/month|/class)?(?![A-Za-z]))
    | (?P<version>[A-Za-z]+_[A-Za-z0-9]+|v\d+(?:\.\d+)+)
    | (?P<dotted_tech>(?:[A-Za-z0-9]+\.(?:js|ts|py|tech|com|io|ai|net|org))(?:/[^\s]*)?)
    | (?P<symbol_tech>C\+\+|C\#|F\#|AI/ML|UI/UX|TF-IDF)
    | (?P<hyphen_tech>[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)
    | (?P<possessive>[A-Za-z][A-Za-z0-9]*['’]s\b)
    | (?P<contraction>[A-Za-z]+['’][A-Za-z]+)
    | (?P<word>[A-Za-z0-9]+)
    """,
    re.VERBOSE | re.IGNORECASE,
)


CONTRACTION_MAP = {
    "what's": ["what", "is"],
    "who's": ["who", "is"],
    "where's": ["where", "is"],
    "how's": ["how", "is"],
    "it's": ["it", "is"],
    "he's": ["he", "is"],
    "that's": ["that", "is"],
    "there's": ["there", "is"],
    "don't": ["do", "not"],
    "doesn't": ["does", "not"],
    "didn't": ["did", "not"],
    "isn't": ["is", "not"],
    "aren't": ["are", "not"],
    "can't": ["cannot"],
    "won't": ["will", "not"],
    "i'm": ["i", "am"],
    "i'd": ["i", "would"],
    "i'll": ["i", "will"],
    "you're": ["you", "are"],
    "they're": ["they", "are"],
    "we're": ["we", "are"],
}


SMART_TRANSLATIONS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": " - ",
        "\u2014": " - ",
        "\u00a0": " ",
    }
)


PORTFOLIO_TECHNICAL_TERMS = {
    "ai/ml",
    "ui/ux",
    "tf-idf",
    "c++",
    "c#",
    "python",
    "java",
    "javascript",
    "sql",
    "html5",
    "css3",
    "react.js",
    "fastapi",
    "django",
    "node.js",
    "flutter",
    "tailwind",
    "postgresql",
    "sqlite",
    "faiss",
    "bm25",
    "ollama",
    "bert",
    "gpt-2",
    "t5",
    "pytorch",
    "tensorflow",
    "opencv",
    "yolo",
    "numpy",
    "pandas",
    "scikit-learn",
    "hugging",
    "face",
    "transformers",
    "cross-encoder",
    "sentence-transformers",
    "power",
    "bi",
    "tableau",
    "chart.js",
    "github",
    "jupyter",
    "figma",
    "rag",
    "genai",
    "llms",
    "nlp",
    "rit",
    "viyan",
    "infotech",
    "trackora",
    "sonica",
    "jaya",
}


def normalize_text(text: str) -> str:
    """Normalize Unicode, punctuation, and whitespace without removing technical symbols."""

    if not text:
        return ""

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(SMART_TRANSLATIONS)
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


class TechnicalTokenizer:
    """
    Portfolio-aware tokenizer.

    Preserves technical identifiers, programming languages, frameworks,
    AI/ML terminology, project names, metrics, URLs, and email addresses.
    """

    def __init__(self, protected_terms: Iterable[str] = ()) -> None:
        self.protected_terms: Set[str] = {
            term.lower().strip()
            for term in PORTFOLIO_TECHNICAL_TERMS
        }

        self.protected_terms.update(
            term.lower().strip()
            for term in protected_terms
            if term and term.strip()
        )

    def tokenize(self, text: str) -> Tuple[List[str], List[str]]:
        """
        Return (tokens, technical_tokens).

        Both lists are lowercase. Technical identifiers retain important
        punctuation such as hyphens, slashes, dots, and numeric suffixes.
        """

        normalized = normalize_text(text)

        tokens: List[str] = []
        technical_tokens: List[str] = []

        for match in TOKEN_MASTER_RE.finditer(normalized):
            kind = match.lastgroup
            raw = match.group(0)
            low = raw.lower()

            if kind in {
                "url",
                "email",
                "metric",
                "version",
                "dotted_tech",
                "symbol_tech",
            }:
                clean = low.rstrip(".,;:!?")

                tokens.append(clean)
                technical_tokens.append(clean)

            elif kind == "hyphen_tech":
                clean = low.rstrip(".,;:!?")

                tokens.append(clean)

                if (
                    clean in self.protected_terms
                    or any(char.isdigit() for char in clean)
                    or clean in {
                        "cross-encoder",
                        "sentence-transformers",
                        "scikit-learn",
                        "full-stack",
                        "front-end",
                        "back-end",
                        "real-time",
                        "rag-based",
                        "ai-powered",
                        "context-aware",
                        "question-answering",
                        "data-preprocessing",
                        "computer-vision",
                    }
                ):
                    technical_tokens.append(clean)

            elif kind == "possessive":
                base = re.sub(r"['’]s$", "", low)

                if base:
                    tokens.append(base)

                    if base in self.protected_terms:
                        technical_tokens.append(base)

            elif kind == "contraction":
                expanded = CONTRACTION_MAP.get(low)

                if expanded:
                    tokens.extend(expanded)
                else:
                    tokens.append(low.replace("'", ""))

            else:
                tokens.append(low)

                if low in self.protected_terms:
                    technical_tokens.append(low)

        return tokens, technical_tokens