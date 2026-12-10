
"""Unit tests for Module A: Document Ingestion Engine."""

from __future__ import annotations

from pathlib import Path

from app.config import DEFAULT_KB_PATH
from app.ingestion import DocumentIngestionEngine


def test_full_portfolio_ingestion() -> None:
    engine = DocumentIngestionEngine(DEFAULT_KB_PATH)
    catalog = engine.load()

    # Basic document structure
    assert catalog.total_lines > 0
    assert len(catalog.sections) > 0

    # Person information
    assert catalog.person.name == "Jaya Sonica S."
    assert "AI" in catalog.person.role
    assert catalog.person.contact["Email"] == "veenajayasonica@gmail.com"

    # Education and portfolio identity should be represented in the KB.
    full_text = "\n".join(
        chunk.raw_text for chunk in catalog.chunks
    ).lower()

    assert "rajalakshmi institute of technology" in full_text
    assert "8.42" in full_text
    assert "pre-final year" in full_text

    # Internship information
    assert "viyan infotech" in full_text
    assert "ai & machine learning intern" in full_text

    # Projects in canonical order
    expected_projects = [
        "RAG-Based Document Question Answering System",
        "AI Customer Intelligence System",
        "Trackora",
    ]

    assert len(catalog.projects) == 3
    assert [project.name for project in catalog.projects] == expected_projects

    # RAG project
    rag = catalog.projects[0]

    assert rag.order == 1
    assert rag.slug
    assert "Python" in rag.tech_stack
    assert "FastAPI" in rag.tech_stack
    assert "FAISS" in rag.tech_stack

    # Customer Intelligence project
    customer_intelligence = catalog.projects[1]

    assert customer_intelligence.order == 2
    assert "Python" in customer_intelligence.tech_stack
    assert "Scikit-learn" in customer_intelligence.tech_stack

    # Trackora project
    trackora = catalog.projects[2]

    assert trackora.order == 3
    assert "Flutter" in trackora.tech_stack

    # Skills
    assert len(catalog.skills_by_category) > 0
    assert len(catalog.skills) > 0

    skill_names = {
        skill.name.lower()
        for skill in catalog.skills
    }

    expected_skills = {
        "python",
        "java",
        "c",
        "sql",
        "react.js",
        "fastapi",
        "pytorch",
        "tensorflow",
        "power bi",
        "tableau",
        "faiss",
        "bert",
    }

    assert expected_skills.issubset(skill_names)

    # Cross-project technology mapping
    assert "RAG-Based Document Question Answering System" in (
        catalog.tech_to_projects["Python"]
    )

    assert "AI Customer Intelligence System" in (
        catalog.tech_to_projects["Python"]
    )

    assert "Trackora" in catalog.tech_to_projects["Flutter"]

    # Contact information
    assert catalog.person.contact["Email"] == "veenajayasonica@gmail.com"

    assert "linkedin.com/in/jaya-sonica-s-766154334" in (
        catalog.person.contact["LinkedIn"]
    )

    assert "github.com/jayasonica" in (
        catalog.person.contact["GitHub"]
    )

    # Chunks preserve source locations and metadata
    assert len(catalog.chunks) > 0

    for chunk in catalog.chunks:
        assert chunk.line_start >= 1
        assert chunk.line_end >= chunk.line_start
        assert chunk.section_title
        assert chunk.raw_text.strip()

    # Music information must not enter the chatbot knowledge base.
    assert "veena" not in full_text
    assert "music journey" not in full_text
    assert "isai kalaimani" not in full_text


def test_dynamic_reload_handles_document_updates(tmp_path: Path) -> None:
    kb_copy = tmp_path / "input.txt"

    original_text = DEFAULT_KB_PATH.read_text(
        encoding="utf-8"
    )

    kb_copy.write_text(
        original_text,
        encoding="utf-8",
    )

    engine = DocumentIngestionEngine(kb_copy)

    initial = engine.load()

    assert not engine.has_changed()

    # Append an additional AI development section.
    extra = (
        "\n\nAdditional AI Development Experience\n"
        "--------------------------------------\n"
        "Experience with intelligent automation and "
        "AI application development.\n"
    )

    kb_copy.write_text(
        kb_copy.read_text(encoding="utf-8") + extra,
        encoding="utf-8",
    )

    assert engine.has_changed()

    reloaded, changed = engine.reload()

    assert changed is True
    assert reloaded.content_hash != initial.content_hash

    assert any(
        "intelligent automation" in chunk.raw_text.lower()
        for chunk in reloaded.chunks
    )


def test_reload_without_changes_does_not_rebuild_catalog(
    tmp_path: Path,
) -> None:
    kb_copy = tmp_path / "input.txt"

    kb_copy.write_text(
        DEFAULT_KB_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    engine = DocumentIngestionEngine(kb_copy)

    initial = engine.load()

    reloaded, changed = engine.reload(force=False)

    assert changed is False
    assert reloaded.content_hash == initial.content_hash


def test_music_content_is_excluded_from_knowledge_base(
    tmp_path: Path,
) -> None:
    kb_copy = tmp_path / "input.txt"

    source = DEFAULT_KB_PATH.read_text(
        encoding="utf-8"
    )

    # Add a separate section containing excluded content.
    source += (
        "\n\nAdditional Personal Information\n"
        "---------------------------------\n"
        "Veena music journey and music performances.\n"
    )

    kb_copy.write_text(source, encoding="utf-8")

    catalog = DocumentIngestionEngine(kb_copy).load()

    indexed_text = "\n".join(
        chunk.raw_text for chunk in catalog.chunks
    ).lower()

    assert "veena music journey" not in indexed_text
    assert "music performances" not in indexed_text
