
"""Application configuration, retrieval weights, thresholds, and guardrail messages."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

DEFAULT_KB_PATH = BACKEND_DIR / "knowledge_base" / "input.txt"
FALLBACK_KB_PATH = PROJECT_ROOT.parent / "input.txt"


# ---------------------------------------------------------------------------
# Chatbot guardrail messages
# ---------------------------------------------------------------------------

OUT_OF_DOMAIN_MESSAGE = (
    "I'm Jaya Sonica's portfolio assistant. I can help you explore her "
    "background, education, technical skills, AI/ML projects, internship "
    "experience, career interests, and contact information."
)

UNSUPPORTED_PORTFOLIO_MESSAGE = (
    "I couldn't find sufficient information about that in Jaya Sonica's portfolio."
)


# ---------------------------------------------------------------------------
# Default suggested questions
# ---------------------------------------------------------------------------

DEFAULT_SUGGESTED_QUESTIONS: List[str] = [
    "Who is Jaya Sonica?",
    "What are Jaya's technical skills?",
    "Tell me about her AI and ML projects.",
    "Explain her RAG-Based Document Question Answering System.",
    "Tell me about her AI Customer Intelligence System.",
    "What technologies does Jaya work with?",
    "What is her educational background?",
    "Tell me about her internship experience.",
    "What are her career interests?",
    "How can I contact Jaya?",
]


# ---------------------------------------------------------------------------
# Retrieval configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RetrievalWeights:
    """Configurable linear fusion weights for the 7-signal hybrid retrieval engine."""

    tfidf: float = 0.22
    bm25: float = 0.24
    keyword: float = 0.14
    phrase: float = 0.10
    entity: float = 0.14
    section: float = 0.10
    synonym: float = 0.06

    def normalized(self) -> Dict[str, float]:
        raw = {
            "tfidf": self.tfidf,
            "bm25": self.bm25,
            "keyword": self.keyword,
            "phrase": self.phrase,
            "entity": self.entity,
            "section": self.section,
            "synonym": self.synonym,
        }

        total = sum(raw.values()) or 1.0

        return {
            key: value / total
            for key, value in raw.items()
        }


# ---------------------------------------------------------------------------
# Confidence and retrieval thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConfidenceThresholds:
    """Thresholds for grounded, unsupported, and out-of-domain queries."""

    out_of_domain_score: float = 0.19
    unsupported_score: float = 0.24
    min_predicate_coverage: float = 0.34
    dedup_similarity: float = 0.72
    entity_mismatch_penalty: float = 0.52


# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

@dataclass
class AppConfig:
    """Top-level backend application configuration."""

    app_name: str = "Jaya Sonica Portfolio Conversational AI"
    app_version: str = "1.0.0"

    knowledge_base_path: Path = field(
        default_factory=lambda: _resolve_kb_path()
    )

    retrieval_weights: RetrievalWeights = field(
        default_factory=RetrievalWeights
    )

    thresholds: ConfidenceThresholds = field(
        default_factory=ConfidenceThresholds
    )

    default_top_k: int = 6

    max_session_turns: int = 30
    session_ttl_seconds: int = 3600
    max_sessions: int = 1000

    cors_origins: List[str] = field(
        default_factory=lambda: _resolve_cors_origins()
    )

    reload_api_key: str = field(
        default_factory=lambda: os.getenv(
            "RELOAD_API_KEY", ""
        ).strip()
    )

    cms_api_url: str = field(
        default_factory=lambda: os.getenv(
            "CMS_API_URL", ""
        ).strip().rstrip("/")
    )


# ---------------------------------------------------------------------------
# CORS configuration
# ---------------------------------------------------------------------------

def _resolve_cors_origins() -> List[str]:
    """Resolve allowed frontend origins from defaults and environment variables."""

    defaults = [
        # Local development
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:3000",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
        "https://jayasonicaportfolio-beta.vercel.app",
    ]

    extra = os.getenv("CORS_ORIGINS", "")

    if extra:
        for origin in extra.split(","):
            clean = origin.strip().rstrip("/")

            if clean and clean not in defaults:
                defaults.append(clean)

    return defaults


# ---------------------------------------------------------------------------
# Knowledge base path configuration
# ---------------------------------------------------------------------------

def _resolve_kb_path() -> Path:
    """Find the portfolio knowledge base file."""

    env_path = os.getenv("PORTFOLIO_KB_PATH")

    if env_path:
        candidate = Path(env_path).expanduser()

        if candidate.exists() and candidate.is_file():
            return candidate

    if DEFAULT_KB_PATH.exists():
        return DEFAULT_KB_PATH

    if FALLBACK_KB_PATH.exists():
        return FALLBACK_KB_PATH

    return DEFAULT_KB_PATH
