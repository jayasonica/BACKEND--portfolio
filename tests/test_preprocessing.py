
"""Unit tests for Module B: Technical-Safe Text Preprocessing Engine."""

from __future__ import annotations

from app.config import DEFAULT_KB_PATH
from app.ingestion import DocumentIngestionEngine
from app.preprocessing import ProtectedStemmer, TextPreprocessingEngine
from app.utils import (
    damerau_levenshtein,
    jaccard_similarity,
    normalized_edit_similarity,
)


def test_technical_tokens_and_portfolio_details_preserved() -> None:
    catalog = DocumentIngestionEngine(DEFAULT_KB_PATH).load()
    pre = TextPreprocessingEngine.from_catalog(catalog)

    sample = (
        "Jaya's Python, FastAPI, Scikit-learn, FAISS, and Sentence Transformers "
        "systems use BM25, Cross-Encoder, and Ollama with "
        "https://github.com/jayasonica and "
        "veenajayasonica@gmail.com."
    )

    proc = pre.process(sample)

    for expected in (
        "jaya",
        "python",
        "fastapi",
        "scikit-learn",
        "faiss",
        "sentence",
        "transformers",
        "bm25",
        "cross-encoder",
        "ollama",
        "https://github.com/jayasonica",
        "veenajayasonica@gmail.com",
    ):
        assert expected in proc.linguistic_tokens, (
            f"Missing token: {expected}"
        )

        assert expected in proc.retrieval_tokens, (
            f"Dropped from retrieval tokens: {expected}"
        )


def test_dual_mode_stop_words_preserve_pronouns_and_interrogatives() -> None:
    pre = TextPreprocessingEngine()

    proc = pre.process(
        "What technologies does the third one use?"
    )

    assert "what" in proc.linguistic_tokens
    assert "third" in proc.linguistic_tokens
    assert "does" in proc.linguistic_tokens

    assert "what" not in proc.retrieval_tokens
    assert "technologies" in proc.retrieval_tokens
    assert "third" in proc.retrieval_tokens


def test_protected_stemmer_avoids_mangling_tech_terms() -> None:
    stemmer = ProtectedStemmer(
        protected_terms=[
            "Python",
            "Pandas",
            "FAISS",
            "FastAPI",
            "PyTorch",
            "TensorFlow",
            "Scikit-learn",
            "Sentence Transformers",
            "Cross-Encoder",
            "Ollama",
            "Power BI",
            "Tableau",
            "Flutter",
        ]
    )

    # Protected technical terms stay intact after normalization.
    assert stemmer.stem("Python") == "python"
    assert stemmer.stem("Pandas") == "pandas"
    assert stemmer.stem("FAISS") == "faiss"
    assert stemmer.stem("FastAPI") == "fastapi"
    assert stemmer.stem("PyTorch") == "pytorch"
    assert stemmer.stem("TensorFlow") == "tensorflow"
    assert stemmer.stem("Scikit-learn") == "scikit-learn"
    assert stemmer.stem("Ollama") == "ollama"
    assert stemmer.stem("Tableau") == "tableau"
    assert stemmer.stem("Flutter") == "flutter"

    # Regular words are normalized cleanly.
    assert stemmer.stem("technologies") == "technology"
    assert stemmer.stem("developed") == "develop"
    assert stemmer.stem("applications") == "application"
    assert stemmer.stem("architectures") == "architecture"


def test_phrases_ngrams_and_keywords_extraction() -> None:
    catalog = DocumentIngestionEngine(DEFAULT_KB_PATH).load()
    pre = TextPreprocessingEngine.from_catalog(catalog)

    proc = pre.process(
        "Explain the system architecture and technology stack "
        "of the RAG-Based Document Question Answering System."
    )

    assert (
        "rag-based document question answering system"
        in proc.phrases
    )

    assert "system architecture" in proc.phrases

    assert len(proc.bigrams) >= 3

    keywords = pre.extract_keywords(
        "Explain the RAG system using FAISS, BM25, "
        "Sentence Transformers, and Ollama."
    )

    keyword_text = " ".join(keywords).lower()

    assert "faiss" in keyword_text
    assert "bm25" in keyword_text
    assert "ollama" in keyword_text

    assert (
        "sentence transformers" in keyword_text
        or (
            "sentence" in keyword_text
            and "transformers" in keyword_text
        )
    )


def test_string_metrics() -> None:
    assert damerau_levenshtein("python", "pyton") == 1
    assert damerau_levenshtein("fastapi", "fastpai") == 1
    assert damerau_levenshtein("react", "raect") == 1

    assert normalized_edit_similarity("faiss", "faiss") == 1.0

    assert jaccard_similarity(
        ["a", "b"],
        ["b", "c"],
    ) == 1 / 3
