
"""Core domain models for Jaya Sonica S.'s portfolio chatbot.

These models represent the verified information in input.txt and the
shared data structures used by ingestion, preprocessing, NLP, retrieval,
conversation, and answer generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# DOCUMENT AND KNOWLEDGE BASE MODELS
# ============================================================

@dataclass
class DocumentChunk:
    """A semantically coherent unit extracted from input.txt."""

    chunk_id: str
    section_id: int
    section_title: str
    subsection: str
    entity_scope: str
    entity_type: str
    chunk_type: str
    line_start: int
    line_end: int
    raw_text: str
    index_text: str
    project_order: Optional[int] = None
    category: Optional[str] = None
    structured_data: Dict[str, Any] = field(default_factory=dict)
    entities_mentioned: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)


# ============================================================
# EDUCATION
# ============================================================

@dataclass
class EducationRecord:
    """Education details provided in the portfolio knowledge base."""

    degree: str = "Bachelor of Technology (B.Tech)"
    specialization: str = "Artificial Intelligence and Data Science"
    institution: str = "Rajalakshmi Institute of Technology (RIT)"
    location: str = "Chennai"
    academic_status: str = "Pre-final-year engineering student"
    cgpa: str = "8.42"
    school: str = "ABS Vidya Mandhir (CBSE)"
    class_10_percentage: str = "81%"
    class_12_percentage: str = "80%"


# ============================================================
# PERSONAL PROFILE
# ============================================================

@dataclass
class PersonRecord:
    """Jaya Sonica S.'s profile and professional information."""

    name: str = "Jaya Sonica S."
    short_name: str = "Jaya"
    aliases: List[str] = field(
        default_factory=lambda: ["Jaya Sonica", "Jaya Sonica S"]
    )

    role: str = "AI & Data Science Engineer | AI/ML Developer"
    headline: str = "AI & Data Science Engineer | AI/ML Developer"

    tagline: str = (
        "Building intelligent applications using Artificial Intelligence, "
        "Machine Learning, Generative AI, and modern software engineering."
    )

    summary: str = (
        "A B.Tech student specializing in Artificial Intelligence and "
        "Data Science, interested in developing practical intelligent "
        "applications, AI systems, LLM-powered applications, and "
        "useful software products."
    )

    website: str = ""

    intro_heading: str = ""
    intro_paragraphs: List[str] = field(default_factory=list)

    current_focus_title: str = ""
    current_focus: str = ""

    core_philosophy_title: str = ""
    core_philosophy: str = ""

    leadership_pillars: List[Tuple[str, str]] = field(default_factory=list)
    engineering_principles: List[Tuple[str, str]] = field(default_factory=list)

    contact: Dict[str, str] = field(
        default_factory=lambda: {
            "email": "veenajayasonica@gmail.com",
            "linkedin": "https://linkedin.com/in/jaya-sonica-s-766154334",
            "github": "https://github.com/jayasonica",
        }
    )

    interests: List[str] = field(
        default_factory=lambda: [
            "Artificial Intelligence",
            "Machine Learning",
            "Generative AI",
            "Large Language Models",
            "Retrieval-Augmented Generation",
            "Transformer architectures",
            "Vector databases",
            "Computer Vision",
            "Natural Language Processing",
            "Business Intelligence",
            "Intelligent automation",
            "Software development",
        ]
    )


# ============================================================
# INTERNSHIP EXPERIENCE
# ============================================================

@dataclass
class InternshipRecord:
    """Internship experience explicitly listed in input.txt."""

    organization: str
    position: str
    year: str
    description: str = ""
    technologies: List[str] = field(default_factory=list)
    areas: List[str] = field(default_factory=list)
    line_start: int = 0
    line_end: int = 0
    chunk_ids: List[str] = field(default_factory=list)


# ============================================================
# PROJECTS
# ============================================================

@dataclass
class ProjectRecord:
    """Structured project information extracted from input.txt."""

    order: int
    name: str
    slug: str

    subtitle: str = ""
    category: str = ""
    description: str = ""

    problem: str = ""
    outcome: str = ""
    role: str = ""

    tech_stack: List[str] = field(default_factory=list)
    metrics: List[Tuple[str, str]] = field(default_factory=list)
    challenges: List[Tuple[str, str]] = field(default_factory=list)

    core_concepts: List[str] = field(default_factory=list)
    features: List[str] = field(default_factory=list)

    team: str = ""
    team_members: List[str] = field(default_factory=list)

    architecture_summary: str = ""
    architecture_components: List[Tuple[str, str]] = field(
        default_factory=list
    )
    decisions: List[Tuple[str, str]] = field(default_factory=list)
    lessons: List[str] = field(default_factory=list)

    line_start: int = 0
    line_end: int = 0
    chunk_ids: List[str] = field(default_factory=list)


# ============================================================
# TECHNICAL SKILLS
# ============================================================

@dataclass
class SkillRecord:
    """Technical skill information extracted from input.txt."""

    name: str
    category: str
    category_description: str = ""
    proficiency: str = "Not specified"
    years_experience: Optional[int] = None
    years_text: str = ""

    projects: List[str] = field(default_factory=list)
    certification: Optional[str] = None
    related: List[str] = field(default_factory=list)

    line_number: int = 0
    chunk_id: str = ""


# ============================================================
# OPTIONAL COMPANY MODELS
# ============================================================

@dataclass
class CompanyDeployment:
    """Compatibility model for company deployment information."""

    order: int
    name: str
    description: str
    line_number: int = 0


@dataclass
class ServicePillar:
    """Compatibility model for company service information."""

    name: str
    subtitle: str
    description: str
    line_number: int = 0


@dataclass
class CompanyRecord:
    """Optional company model.

    input.txt does not currently provide a separate company profile.
    Keep this model for compatibility with existing modules.
    """

    name: str = ""
    aliases: List[str] = field(default_factory=list)
    tagline: str = ""
    overview: str = ""
    headquarters: str = ""
    global_operations: str = ""
    corporate_contact: str = ""
    deployments: List[CompanyDeployment] = field(default_factory=list)
    service_pillars: List[ServicePillar] = field(default_factory=list)
    line_start: int = 0
    line_end: int = 0


# ============================================================
# KNOWLEDGE CATALOG
# ============================================================

@dataclass
class KnowledgeCatalog:
    """Complete ingested representation of the portfolio knowledge base."""

    source_path: str
    content_hash: str
    loaded_at: datetime
    total_lines: int

    sections: Dict[int, str]
    chunks: List[DocumentChunk]
    chunk_map: Dict[str, DocumentChunk]

    person: PersonRecord
    company: CompanyRecord

    projects: List[ProjectRecord]
    skills: List[SkillRecord]

    skills_by_category: Dict[str, List[SkillRecord]]
    category_descriptions: Dict[str, str]

    all_technologies: List[str]
    tech_to_projects: Dict[str, List[str]]

    entity_aliases: Dict[str, Tuple[str, str]]

    # New portfolio-specific records.
    internships: List[InternshipRecord] = field(default_factory=list)
    education: EducationRecord = field(default_factory=EducationRecord)


# ============================================================
# TEXT PREPROCESSING
# ============================================================

@dataclass
class ProcessedText:
    """Multi-view preprocessed text representation."""

    original: str
    normalized: str
    linguistic_tokens: List[str]
    retrieval_tokens: List[str]
    stems: List[str]
    bigrams: List[str]
    trigrams: List[str]
    phrases: List[str]
    technical_tokens: List[str]


# ============================================================
# QUESTION UNDERSTANDING
# ============================================================

@dataclass
class ExtractedEntity:
    """An entity or technical term recognized in a user query."""

    canonical_name: str
    entity_type: str
    matched_text: str
    match_kind: str
    confidence: float


@dataclass
class QuestionAnalysis:
    """Output of the Question Understanding Engine."""

    raw_query: str
    normalized_query: str

    question_type: str
    intent: str
    intent_confidence: float

    secondary_intents: List[Tuple[str, float]]
    entities: List[ExtractedEntity]

    target_projects: List[str]
    target_technologies: List[str]
    target_skill_categories: List[str]

    keywords: List[str]
    anchor_terms: List[str]
    predicate_terms: List[str]

    unsupported_cues: List[str]
    unknown_technologies: List[str]

    has_portfolio_anchor: bool
    is_greeting: bool
    is_comparison: bool
    is_multi_aspect: bool

    processed: ProcessedText


# ============================================================
# RETRIEVAL SCORING
# ============================================================

@dataclass
class SignalBreakdown:
    """Individual retrieval score contributions."""

    tfidf: float = 0.0
    bm25: float = 0.0
    keyword: float = 0.0
    phrase: float = 0.0
    entity: float = 0.0
    section: float = 0.0
    synonym: float = 0.0


@dataclass
class ScoredChunk:
    """A retrieved chunk with combined and individual scores."""

    chunk: DocumentChunk
    score: float
    signals: SignalBreakdown
    matched_terms: List[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    """Output of hybrid retrieval and confidence gating."""

    query_analysis: QuestionAnalysis
    scored_chunks: List[ScoredChunk]

    confidence: float
    predicate_coverage: float

    decision: str
    decision_reason: str

    expanded_terms: List[str] = field(default_factory=list)


# ============================================================
# CONVERSATION CONTEXT
# ============================================================

@dataclass
class ResolvedContext:
    """Result of multi-turn reference resolution."""

    original_query: str
    rewritten_query: str
    was_rewritten: bool

    resolution_notes: List[str] = field(default_factory=list)

    inherited_entity: Optional[str] = None
    inherited_entity_type: Optional[str] = None

    resolved_entities: List[Tuple[str, str]] = field(default_factory=list)

    is_follow_up: bool = False
    is_more_request: bool = False

    excluded_facets: List[str] = field(default_factory=list)


@dataclass
class TurnRecord:
    """A single turn stored in conversation memory."""

    turn_index: int
    timestamp: datetime

    user_message: str
    rewritten_query: str
    intent: str
    decision: str
    answer: str

    active_entity: Optional[str] = None
    active_entity_type: Optional[str] = None

    listed_entities: List[Tuple[str, str]] = field(default_factory=list)
    facets_shown: List[str] = field(default_factory=list)
    source_chunk_ids: List[str] = field(default_factory=list)


@dataclass
class SessionState:
    """Per-session conversational state."""

    session_id: str
    created_at: datetime
    updated_at: datetime

    turns: List[TurnRecord] = field(default_factory=list)

    active_entity: Optional[str] = None
    active_entity_type: Optional[str] = None

    last_listed_entities: List[Tuple[str, str]] = field(default_factory=list)
    last_intent: Optional[str] = None

    shown_facets: Dict[str, List[str]] = field(default_factory=dict)


# ============================================================
# SOURCE CITATIONS
# ============================================================

@dataclass
class SourceCitation:
    """Reference to the original knowledge-base source."""

    chunk_id: str
    section_title: str
    subsection: str
    entity_scope: str

    line_start: int
    line_end: int

    score: float


# ============================================================
# GENERATED ANSWER
# ============================================================

@dataclass
class GeneratedAnswer:
    """Final structured response from the Answer Generation Engine."""

    answer: str
    intent: str
    decision: str
    confidence: float

    resolved_query: str
    was_context_resolved: bool

    resolution_notes: List[str]
    sources: List[SourceCitation]

    suggested_followups: List[str]

    active_entity: Optional[str] = None
    active_entity_type: Optional[str] = None

    listed_entities: List[Tuple[str, str]] = field(default_factory=list)
    facets_shown: List[str] = field(default_factory=list)

    latency_ms: float = 0.0
