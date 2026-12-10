
"""Grounded Answer Generation Engine for Jaya Sonica's Portfolio Chatbot."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from app.config import (
    DEFAULT_SUGGESTED_QUESTIONS,
    OUT_OF_DOMAIN_MESSAGE,
    UNSUPPORTED_PORTFOLIO_MESSAGE,
)
from app.models import (
    GeneratedAnswer,
    KnowledgeCatalog,
    ProjectRecord,
    QuestionAnalysis,
    ResolvedContext,
    RetrievalResult,
    ScoredChunk,
    SkillRecord,
    SourceCitation,
)
from app.preprocessing import TextPreprocessingEngine

from .deduplicator import SentenceDeduplicator


class AnswerGenerationEngine:
    """
    Generates concise, readable, strictly grounded portfolio answers.

    Uses retrieved knowledge-base chunks and the dynamically parsed
    KnowledgeCatalog. Does not use an LLM or external AI API.
    """

    def __init__(
        self,
        catalog: KnowledgeCatalog,
        preprocessor: TextPreprocessingEngine,
        dedup_threshold: float = 0.72,
    ) -> None:
        self._catalog = catalog
        self._preprocessor = preprocessor

        self._deduplicator = SentenceDeduplicator(
            preprocessor,
            similarity_threshold=dedup_threshold,
        )

        self._project_by_name: Dict[str, ProjectRecord] = {
            project.name: project
            for project in catalog.projects
        }

        self._skill_by_lower: Dict[str, SkillRecord] = {
            skill.name.lower(): skill
            for skill in catalog.skills
        }

    # ==============================================================
    # CHUNK FILTERS
    # ==============================================================

    @staticmethod
    def _is_internship_chunk(
        scored_chunk: ScoredChunk,
    ) -> bool:
        chunk = scored_chunk.chunk

        chunk_type = (
            getattr(chunk, "chunk_type", "") or ""
        ).lower()

        section_title = (
            getattr(chunk, "section_title", "") or ""
        ).lower()

        subsection = (
            getattr(chunk, "subsection", "") or ""
        ).lower()

        entity_scope = (
            getattr(chunk, "entity_scope", "") or ""
        ).lower()

        raw_text = (
            getattr(chunk, "raw_text", "") or ""
        ).lower()

        return (
            "internship" in chunk_type
            or "internship" in section_title
            or "internship" in subsection
            or "viyan infotech" in entity_scope
            or "viyan infotech" in raw_text
        )

    # ==============================================================
    # MAIN GENERATION
    # ==============================================================

    def generate(
        self,
        retrieval: RetrievalResult,
        context: ResolvedContext,
    ) -> GeneratedAnswer:

        analysis = retrieval.query_analysis

        citation_chunks = retrieval.scored_chunks

        if analysis.intent == "INTERNSHIP_OVERVIEW":
            citation_chunks = [
                item
                for item in retrieval.scored_chunks
                if self._is_internship_chunk(item)
            ]
        elif analysis.intent == "PROJECT_LIST":
            citation_chunks = [
                item
                for item in retrieval.scored_chunks
                if item.chunk.chunk_type in {"project_list", "project_overview"}
            ]
        elif analysis.intent.startswith("PROJECT_"):
            citation_chunks = [
                item
                for item in retrieval.scored_chunks
                if item.chunk.entity_type == "project"
            ]

        citations = self._build_citations(
            citation_chunks[:5]
        )

        # ----------------------------------------------------------
        # 1. Guardrails
        # ----------------------------------------------------------

        if retrieval.decision == "out_of_domain":
            return GeneratedAnswer(
                answer=OUT_OF_DOMAIN_MESSAGE,
                intent="OUT_OF_DOMAIN",
                decision="out_of_domain",
                confidence=retrieval.confidence,
                resolved_query=context.rewritten_query,
                was_context_resolved=context.was_rewritten,
                resolution_notes=context.resolution_notes,
                sources=[],
                suggested_followups=DEFAULT_SUGGESTED_QUESTIONS[:4],
            )

        catalog_backed_intents = {
            "PROJECT_LIST": bool(self._catalog.projects),
            "SKILLS_OVERVIEW": bool(self._catalog.skills),
            "SKILLS_BY_CATEGORY": bool(self._catalog.skills),
            "CONTACT_INFO": bool(self._catalog.person.contact),
            "INTERNSHIP_OVERVIEW": bool(self._catalog.internships),
            "INTERNSHIP_TECH_STACK": bool(self._catalog.internships),
            "PROFESSIONAL_EXPERIENCE": bool(self._catalog.internships),
        }

        if retrieval.decision == "unsupported" and not catalog_backed_intents.get(
            analysis.intent, False
        ):
            return GeneratedAnswer(
                answer=UNSUPPORTED_PORTFOLIO_MESSAGE,
                intent=analysis.intent,
                decision="unsupported",
                confidence=retrieval.confidence,
                resolved_query=context.rewritten_query,
                was_context_resolved=context.was_rewritten,
                resolution_notes=context.resolution_notes,
                sources=[],
                suggested_followups=[
                    "What are Jaya's technical skills?",
                    "Tell me about her AI projects.",
                    "How can I contact Jaya?",
                ],
            )

        # Music/Veena information is not present in this input.txt.
        if analysis.intent in {
            "MUSIC_OVERVIEW",
            "MUSIC_ACHIEVEMENTS",
            "MUSIC_JOURNEY",
        } and not any(
            "music" in chunk.chunk_type.lower()
            or "veena" in chunk.section_title.lower()
            for chunk in self._catalog.chunks
        ):
            return GeneratedAnswer(
                answer=UNSUPPORTED_PORTFOLIO_MESSAGE,
                intent=analysis.intent,
                decision="unsupported",
                confidence=retrieval.confidence,
                resolved_query=context.rewritten_query,
                was_context_resolved=context.was_rewritten,
                resolution_notes=context.resolution_notes,
                sources=[],
                suggested_followups=DEFAULT_SUGGESTED_QUESTIONS[:3],
            )

        # ----------------------------------------------------------
        # 2. Greeting
        # ----------------------------------------------------------

        if retrieval.decision == "greeting":
            person = self._catalog.person

            greeting_text = (
                f"Hello! I'm the portfolio assistant for "
                f"**{person.name or 'Jaya Sonica S.'}**, "
                f"{person.role or 'AI & Data Science Engineer | AI/ML Developer'}. "
                "I can help you explore her education, internship, "
                "AI and machine learning projects, technical skills, "
                "career interests, and Veena journey. "
                "What would you like to know?"
            )

            return GeneratedAnswer(
                answer=greeting_text,
                intent="GREETING",
                decision="greeting",
                confidence=1.0,
                resolved_query=context.rewritten_query,
                was_context_resolved=False,
                resolution_notes=[],
                sources=[],
                suggested_followups=DEFAULT_SUGGESTED_QUESTIONS[:4],
            )

        

        # ----------------------------------------------------------
        # 4. Project comparison
        # ----------------------------------------------------------

        if analysis.is_comparison and len(analysis.target_projects) >= 2:
            projects = [
                self._project_by_name[name]
                for name in analysis.target_projects
                if name in self._project_by_name
            ]

            if len(projects) >= 2:
                answer_text = self._render_project_comparison(
                    projects
                )

                return self._pack(
                    answer=answer_text,
                    retrieval=retrieval,
                    context=context,
                    citations=citations,
                    active_entity=projects[0].name,
                    active_entity_type="project",
                    listed_entities=[
                        (project.name, "project")
                        for project in projects
                    ],
                    facets_shown=["overview", "tech_stack"],
                    followups=[
                        f"Explain the architecture of {projects[0].name}.",
                        f"What technologies does {projects[1].name} use?",
                    ],
                )

        # ----------------------------------------------------------
        # 5. Multi-aspect questions
        # ----------------------------------------------------------

        if (
            analysis.is_multi_aspect
            and analysis.secondary_intents
            and len(analysis.target_projects) < 2
        ):
            primary_result = self._dispatch_intent(
                analysis.intent,
                analysis,
                retrieval,
                context,
            )

            secondary_intent = analysis.secondary_intents[0][0]

            secondary_result = self._dispatch_intent(
                secondary_intent,
                analysis,
                retrieval,
                context,
            )

            if (
                primary_result
                and secondary_result
                and primary_result[0] != secondary_result[0]
            ):
                combined_text = (
                    f"{primary_result[0]}\n\n---\n\n"
                    f"{secondary_result[0]}"
                )

                return self._pack(
                    answer=combined_text,
                    retrieval=retrieval,
                    context=context,
                    citations=citations,
                    active_entity=primary_result[1],
                    active_entity_type=primary_result[2],
                    listed_entities=(
                        primary_result[3] or secondary_result[3]
                    ),
                    facets_shown=(
                        primary_result[4] + secondary_result[4]
                    ),
                    followups=primary_result[5],
                )

        # ----------------------------------------------------------
        # 6. Intent correction using retrieved chunk type
        # ----------------------------------------------------------

        effective_intent = analysis.intent

        if effective_intent == "OUT_OF_DOMAIN" and retrieval.scored_chunks:
            chunk_to_intent = {
                "identity_overview": "IDENTITY_OVERVIEW",
                "education": "EDUCATION",
                "education_details": "EDUCATION",
                "internship": "INTERNSHIP_OVERVIEW",
                "internship_overview": "INTERNSHIP_OVERVIEW",
                "engineering_philosophy": "ENGINEERING_PHILOSOPHY",
                "engineering_principles": "ENGINEERING_PHILOSOPHY",
                "project_list": "PROJECT_LIST",
                "project_overview": "PROJECT_OVERVIEW",
                "project_problem": "PROJECT_OVERVIEW",
                "project_role": "PROJECT_OVERVIEW",
                "project_tech_stack": "PROJECT_TECH_STACK",
                "project_architecture": "PROJECT_ARCHITECTURE",
                "skill_category": "SKILLS_BY_CATEGORY",
                "skill_item": "SKILL_SPECIFIC",
                "career_interests": "CAREER_INTERESTS",
                "career_objective": "CAREER_OBJECTIVE",
                "music_overview": "MUSIC_OVERVIEW",
                "music_achievements": "MUSIC_ACHIEVEMENTS",
                "contact_info": "CONTACT_INFO",
            }

            effective_intent = chunk_to_intent.get(
                retrieval.scored_chunks[0].chunk.chunk_type,
                effective_intent,
            )

        # ----------------------------------------------------------
        # 7. Primary intent dispatch
        # ----------------------------------------------------------

        rendered = self._dispatch_intent(
            effective_intent,
            analysis,
            retrieval,
            context,
        )

        if rendered is not None:
            (
                answer_text,
                active_entity,
                active_type,
                listed_entities,
                facets_shown,
                followups,
            ) = rendered

            return self._pack(
                answer=answer_text,
                retrieval=retrieval,
                context=context,
                citations=citations,
                active_entity=active_entity,
                active_entity_type=active_type,
                listed_entities=listed_entities,
                facets_shown=facets_shown,
                followups=followups,
                decision=(
                    "answer"
                    if retrieval.decision == "unsupported"
                    and catalog_backed_intents.get(analysis.intent, False)
                    else retrieval.decision
                ),
            )

        # ----------------------------------------------------------
        # 8. Safe extractive fallback
        # ----------------------------------------------------------

        fallback_text = self._render_extractive_fusion(
            retrieval
        )

        top_chunk = (
            retrieval.scored_chunks[0].chunk
            if retrieval.scored_chunks
            else None
        )

        return self._pack(
            answer=fallback_text,
            retrieval=retrieval,
            context=context,
            citations=citations,
            active_entity=(
                top_chunk.entity_scope if top_chunk else None
            ),
            active_entity_type=(
                top_chunk.entity_type if top_chunk else None
            ),
            listed_entities=[],
            facets_shown=[],
            followups=DEFAULT_SUGGESTED_QUESTIONS[:3],
        )

    # ==============================================================
    # INTENT DISPATCH
    # ==============================================================

    def _dispatch_intent(
        self,
        intent: str,
        analysis: QuestionAnalysis,
        retrieval: RetrievalResult,
        context: ResolvedContext,
    ) -> Optional[
        Tuple[
            str,
            Optional[str],
            Optional[str],
            List[Tuple[str, str]],
            List[str],
            List[str],
        ]
    ]:

        if intent == "IDENTITY_OVERVIEW":
            return self._render_identity_overview()

        if intent == "EDUCATION":
            return self._render_retrieved_section(
                retrieval,
                "Education",
                "education",
            )

        if intent in {
            "INTERNSHIP_OVERVIEW",
            "INTERNSHIP_TECH_STACK",
            "PROFESSIONAL_EXPERIENCE",
        }:
            return self._render_internship_overview()

        if intent == "ENGINEERING_PHILOSOPHY":
            return self._render_engineering_philosophy()

        if intent == "PROJECT_LIST":
            return self._render_project_list()

        if intent in (
            "PROJECT_OVERVIEW",
            "PROJECT_TECH_STACK",
            "PROJECT_ARCHITECTURE",
        ):
            project = self._resolve_target_project(
                analysis,
                retrieval,
                context,
            )

            if project is None:
                return self._render_project_list()

            return self._render_project_facet(
                project,
                intent,
                analysis,
                context,
            )

        if intent == "SKILLS_OVERVIEW":
            return self._render_skills_overview()

        if intent == "SKILLS_BY_CATEGORY":
            return self._render_skills_by_category(analysis)

        if intent == "SKILL_SPECIFIC":
            return self._render_skill_specific(
                analysis,
                retrieval,
            )

        if intent == "CROSS_PROJECT_TECH":
            return self._render_cross_project_tech(analysis)

        if intent in ("CAREER_INTERESTS", "CAREER_OBJECTIVE"):
            title = (
                "Career Interests"
                if intent == "CAREER_INTERESTS"
                else "Career Objective"
            )

            return self._render_retrieved_section(
                retrieval,
                title,
                "career",
            )

        if intent in ("MUSIC_OVERVIEW", "MUSIC_ACHIEVEMENTS"):
            title = (
                "Veena and Music Journey"
                if intent == "MUSIC_OVERVIEW"
                else "Music Achievements"
            )

            return self._render_retrieved_section(
                retrieval,
                title,
                "music",
            )

        if intent == "CONTACT_INFO":
            return self._render_contact_info()

        return None

    # ==============================================================
    # IDENTITY
    # ==============================================================

    def _render_identity_overview(self):
        person = self._catalog.person

        parts = [
            f"**{person.name or 'Jaya Sonica S.'}** "
            f"is an **{person.role or 'AI & Data Science Engineer | AI/ML Developer'}**."
        ]

        if person.summary:
            parts.append(person.summary)

        if person.headline:
            parts.append(
                f"**Professional Headline:** {person.headline}"
            )

        if person.current_focus:
            parts.append(
                f"**Current Focus:** {person.current_focus}"
            )

        text = "\n\n".join(
            self._deduplicator.deduplicate(parts)
        )

        return (
            text,
            person.name or "Jaya Sonica S.",
            "person",
            [],
            ["identity_overview"],
            [
                "What are her technical skills?",
                "What projects has she developed?",
                "Tell me about her internship.",
                "What is her educational background?",
            ],
        )

    # ==============================================================
    # ENGINEERING PHILOSOPHY
    # ==============================================================

    def _render_engineering_philosophy(self):
        person = self._catalog.person

        lines = [
            "**Development Philosophy: Learn by Building**"
        ]

        if person.core_philosophy:
            lines.append(f"\n{person.core_philosophy}")

        if person.intro_paragraphs:
            philosophy_paragraphs = [
                paragraph
                for paragraph in person.intro_paragraphs
                if "philosophy" in paragraph.lower()
                or "building" in paragraph.lower()
                or "learning" in paragraph.lower()
            ]

            for paragraph in philosophy_paragraphs:
                lines.append(f"\n{paragraph}")

        if person.engineering_principles:
            lines.append("\n**Core Principles:**")

            for label, description in person.engineering_principles:
                lines.append(
                    f"- **{label}:** {description}"
                )

        if not person.core_philosophy and not person.engineering_principles:
            return None

        return (
            "\n".join(lines),
            person.name or "Jaya Sonica S.",
            "person",
            [],
            ["engineering_philosophy", "engineering_principles"],
            [
                "Tell me about her AI projects.",
                "What are her technical skills?",
                "What technologies does she use?",
            ],
        )

    # ==============================================================
    # EDUCATION, INTERNSHIP, CAREER AND MUSIC
    # ==============================================================

    def _render_internship_overview(self):
        internships = self._catalog.internships
        if not internships:
            return None

        internship = internships[0]
        lines = [
            "**Internship Experience:**",
            f"- **Organization:** {internship.organization}",
            f"- **Position:** {internship.position}",
        ]
        if internship.description:
            lines.extend(["", internship.description])
        if internship.technologies:
            lines.extend(["", "**Technical Focus Areas:**"])
            lines.extend(f"- {item}" for item in internship.technologies)

        return (
            "\n".join(lines),
            internship.organization,
            "company",
            [(internship.organization, "company")],
            ["internship_overview", "technical_focus"],
            [
                "What projects has Jaya developed?",
                "What technologies does she use?",
                "Tell me about her AI and ML skills.",
            ],
        )

    def _render_retrieved_section(
        self,
        retrieval: RetrievalResult,
        title: str,
        entity_type: str,
    ):
        """Generate an answer using only relevant section evidence."""

        scored_chunks = retrieval.scored_chunks

        if entity_type == "internship":
            scored_chunks = [
                item
                for item in retrieval.scored_chunks
                if self._is_internship_chunk(item)
            ]

        elif entity_type == "education":
            scored_chunks = [
                item
                for item in retrieval.scored_chunks
                if (
                    "education"
                    in (
                        getattr(item.chunk, "chunk_type", "")
                        or ""
                    ).lower()
                    or "education"
                    in (
                        getattr(item.chunk, "section_title", "")
                        or ""
                    ).lower()
                )
            ]

        elif entity_type == "career":
            scored_chunks = [
                item
                for item in retrieval.scored_chunks
                if (
                    "career"
                    in (
                        getattr(item.chunk, "chunk_type", "")
                        or ""
                    ).lower()
                    or "career"
                    in (
                        getattr(item.chunk, "section_title", "")
                        or ""
                    ).lower()
                )
            ]

        elif entity_type == "music":
            scored_chunks = [
                item
                for item in retrieval.scored_chunks
                if (
                    "music"
                    in (
                        getattr(item.chunk, "chunk_type", "")
                        or ""
                    ).lower()
                    or "veena"
                    in (
                        getattr(item.chunk, "section_title", "")
                        or ""
                    ).lower()
                )
            ]

        if not scored_chunks:
            return None

        answer = self._render_extractive_fusion(
            retrieval,
            scored_chunks,
        )

        if not answer or answer == UNSUPPORTED_PORTFOLIO_MESSAGE:
            return None

        return (
            f"**{title}:**\n\n{answer}",
            title,
            entity_type,
            [],
            [entity_type],
            [
                "What technologies does her internship involve?",
                "Tell me about her AI projects.",
                "What are her technical skills?",
            ],
        )

    # ==============================================================
    # PROJECTS
    # ==============================================================

    def _render_project_list(self):
        person = self._catalog.person
        projects = self._catalog.projects

        if not projects:
            return None

        lines = [
            f"**{person.short_name or 'Jaya'}'s Projects:**\n"
        ]

        listed: List[Tuple[str, str]] = []

        for index, project in enumerate(projects, start=1):
            subtitle = (
                f" — {project.subtitle}"
                if project.subtitle
                else ""
            )

            lines.append(
                f"{index}. **{project.name}**{subtitle}"
            )

            listed.append((project.name, "project"))

        lines.append(
            "\nYou can ask about a project by name or number."
        )

        return (
            "\n".join(lines),
            person.name or "Jaya Sonica S.",
            "person",
            listed,
            ["project_list"],
            [
                "Tell me more about the RAG project.",
                "Explain the AI Customer Intelligence System.",
                "Tell me about Trackora.",
            ],
        )

    def _render_project_facet(
        self,
        project: ProjectRecord,
        intent: str,
        analysis: QuestionAnalysis,
        context: ResolvedContext,
    ):

        if intent == "PROJECT_TECH_STACK":
            lines = [
                f"**{project.name} — Technology Stack:**\n"
            ]

            if project.tech_stack:
                lines.append(
                    ", ".join(
                        f"**{technology}**"
                        for technology in project.tech_stack
                    )
                )

            if project.architecture_components:
                lines.append(
                    "\n**Architecture Components:**"
                )

                for component, detail in project.architecture_components:
                    lines.append(
                        f"- **{component}:** {detail}"
                    )

            if len(lines) == 1:
                return None

            return (
                "\n".join(lines),
                project.name,
                "project",
                [],
                ["tech_stack"],
                [
                    f"Explain the architecture of {project.name}.",
                    f"Tell me about {project.name}.",
                ],
            )

        if intent == "PROJECT_ARCHITECTURE":
            lines = [
                f"**{project.name} — System Architecture:**"
            ]

            if project.architecture_summary:
                lines.append(
                    f"\n{project.architecture_summary}"
                )

            if project.architecture_components:
                lines.append("\n**Components:**")

                for component, detail in project.architecture_components:
                    lines.append(
                        f"- **{component}:** {detail}"
                    )

            if not project.architecture_summary and not project.architecture_components:
                return None

            return (
                "\n".join(lines),
                project.name,
                "project",
                [],
                ["architecture"],
                [
                    f"What technologies does {project.name} use?",
                    f"Give me an overview of {project.name}.",
                ],
            )

        lines = [
            f"**{project.name}**"
        ]

        if project.subtitle:
            lines[0] += f" — *{project.subtitle}*"

        if project.problem:
            lines.append(
                f"\n**Purpose:** {project.problem}"
            )

        if project.outcome:
            lines.append(
                f"\n**Description / Outcome:** {project.outcome}"
            )

        if project.role:
            lines.append(
                f"\n**Role:** {project.role}"
            )

        if project.tech_stack:
            lines.append(
                f"\n**Technology Stack:** "
                f"{', '.join(project.tech_stack)}"
            )

        return (
            "\n".join(lines),
            project.name,
            "project",
            [],
            ["overview", "problem", "role", "tech_stack"],
            [
                f"What technologies does {project.name} use?",
                f"Explain the architecture of {project.name}.",
                "What other projects has she developed?",
            ],
        )

    def _render_project_comparison(
        self,
        projects: List[ProjectRecord],
    ) -> str:

        names = " vs. ".join(
            project.name for project in projects
        )

        lines = [
            f"**Project Comparison: {names}**"
        ]

        for project in projects:
            lines.append(
                f"\n### {project.name}"
            )

            if project.subtitle:
                lines.append(
                    f"- **Overview:** {project.subtitle}"
                )

            if project.problem:
                lines.append(
                    f"- **Purpose:** {project.problem}"
                )

            if project.tech_stack:
                lines.append(
                    f"- **Technology Stack:** "
                    f"{', '.join(project.tech_stack)}"
                )

            if project.role:
                lines.append(
                    f"- **Role:** {project.role}"
                )

        return "\n".join(lines)

    # ==============================================================
    # SKILLS
    # ==============================================================

    def _render_skills_overview(self):
        person = self._catalog.person
        categories = self._catalog.skills_by_category

        if not categories:
            return None

        lines = [
            f"**{person.short_name or 'Jaya'}'s Technical Skills:**"
        ]

        for category, skill_list in categories.items():
            description = (
                self._catalog.category_descriptions.get(
                    category,
                    "",
                )
            )

            heading = (
                f"\n**{category}** ({description}):"
                if description
                else f"\n**{category}:**"
            )

            lines.append(heading)

            formatted_items = [
                skill.name for skill in skill_list
            ]

            if formatted_items:
                lines.append(
                    "- " + ", ".join(formatted_items)
                )

        return (
            "\n".join(lines),
            "Technical Skills",
            "skill_category",
            [
                (category, "skill_category")
                for category in categories
            ],
            ["skills_overview"],
            [
                "What are her AI and Machine Learning skills?",
                "What are her programming languages?",
                "What are her GenAI and RAG skills?",
                "Which technologies are used in her projects?",
            ],
        )

    def _render_skills_by_category(
        self,
        analysis: QuestionAnalysis,
    ):

        categories = (
            analysis.target_skill_categories
            or list(self._catalog.skills_by_category.keys())
        )

        lines: List[str] = []
        listed: List[Tuple[str, str]] = []

        for category in categories:
            skill_list = (
                self._catalog.skills_by_category.get(
                    category,
                    [],
                )
            )

            if not skill_list:
                continue

            description = (
                self._catalog.category_descriptions.get(
                    category,
                    "",
                )
            )

            heading = (
                f"**{category}** — *{description}*:"
                if description
                else f"**{category}:**"
            )

            lines.append(heading)

            for skill in skill_list:
                details = [skill.proficiency]

                if skill.years_text:
                    details.append(skill.years_text)

                lines.append(
                    f"- **{skill.name}:** "
                    f"{', '.join(details)}"
                )

                listed.append((skill.name, "skill"))

            lines.append("")

        if not lines:
            return self._render_skills_overview()

        primary_category = (
            categories[0]
            if categories
            else "Technical Skills"
        )

        return (
            "\n".join(lines).strip(),
            primary_category,
            "skill_category",
            listed,
            ["skills_by_category"],
            [
                "What are all her technical skills?",
                "Tell me about her AI projects.",
                "Which skills are used in her RAG project?",
            ],
        )

    def _render_skill_specific(
        self,
        analysis: QuestionAnalysis,
        retrieval: RetrievalResult,
    ):

        technologies = analysis.target_technologies

        if not technologies:
            return self._render_skills_overview()

        lines: List[str] = []
        primary_technology = technologies[0]

        for technology in technologies:
            skill = self._find_skill_record(technology)

            used_in = self._find_projects_for_tech(
                technology
            )

            if skill is not None:
                lines.append(
                    f"**{skill.name}** "
                    f"({skill.category}) is listed in her portfolio."
                )

                if skill.proficiency:
                    lines.append(
                        f"- **Proficiency:** {skill.proficiency}"
                    )

                combined_projects = list(
                    dict.fromkeys(skill.projects + used_in)
                )

                if combined_projects:
                    lines.append(
                        f"- **Associated Projects:** "
                        f"{', '.join(combined_projects)}"
                    )

                if skill.related:
                    lines.append(
                        f"- **Related Technologies:** "
                        f"{', '.join(skill.related)}"
                    )

                lines.append("")

            elif used_in:
                lines.append(
                    f"**{technology}** is used in these projects:"
                )

                for project_name in used_in:
                    lines.append(
                        f"- **{project_name}**"
                    )

                lines.append("")

            else:
                snippets = [
                    scored_chunk.chunk.raw_text
                    for scored_chunk in retrieval.scored_chunks[:3]
                    if technology.lower()
                    in scored_chunk.chunk.raw_text.lower()
                ]

                if snippets:
                    lines.append(
                        f"**{technology}** appears in the portfolio:"
                    )
                    lines.append(snippets[0])
                    lines.append("")

        if analysis.unknown_technologies:
            unknown = ", ".join(
                analysis.unknown_technologies
            )

            lines.append(
                f"*The portfolio does not list "
                f"{unknown}.*"
            )

        if not lines:
            return None

        return (
            "\n".join(lines).strip(),
            primary_technology,
            "skill",
            [],
            ["skill_detail"],
            [
                f"Which projects use {primary_technology}?",
                "What are her technical skills?",
                "Tell me about her AI projects.",
            ],
        )

    def _render_cross_project_tech(
        self,
        analysis: QuestionAnalysis,
    ):

        technologies = analysis.target_technologies

        if not technologies:
            return self._render_project_list()

        lines: List[str] = []
        listed: List[Tuple[str, str]] = []
        seen_projects = set()

        for technology in technologies:
            projects = self._find_projects_for_tech(
                technology
            )

            skill = self._find_skill_record(technology)

            if projects:
                lines.append(
                    f"**Projects using {technology}:**\n"
                )

                for index, project_name in enumerate(
                    projects,
                    start=1,
                ):
                    project = self._project_by_name.get(
                        project_name
                    )

                    if project is None:
                        continue

                    lines.append(
                        f"{index}. **{project.name}**"
                    )

                    if project.subtitle:
                        lines.append(
                            f"   {project.subtitle}"
                        )

                    if project.name not in seen_projects:
                        listed.append(
                            (project.name, "project")
                        )
                        seen_projects.add(project.name)

            elif skill is not None:
                lines.append(
                    f"**{skill.name}** is listed under "
                    f"**{skill.category}**."
                )

                if skill.projects:
                    lines.append(
                        f"- **Associated Projects:** "
                        f"{', '.join(skill.projects)}"
                    )

        if not lines:
            return None

        return (
            "\n".join(lines).strip(),
            (
                listed[0][0]
                if len(listed) == 1
                else technologies[0]
            ),
            (
                "project"
                if len(listed) == 1
                else "skill"
            ),
            listed,
            ["cross_project_tech"],
            [
                (
                    f"Tell me more about {listed[0][0]}."
                    if listed
                    else "Tell me about her AI projects."
                ),
                "What are her technical skills?",
            ],
        )

    # ==============================================================
    # CONTACT
    # ==============================================================

    def _render_contact_info(self):
        person = self._catalog.person
        contact = person.contact

        lines = [
            f"**Contact Information — "
            f"{person.name or 'Jaya Sonica S.'}:**\n"
        ]

        ordered_keys = [
            ("Email", "email"),
            ("LinkedIn", "linkedin"),
            ("GitHub", "github"),
            ("Location", "location"),
        ]

        found = False

        for label, key in ordered_keys:
            value = contact.get(key) or contact.get(label)

            if value:
                lines.append(
                    f"- **{label}:** {value}"
                )
                found = True

        if not found:
            return None

        return (
            "\n".join(lines),
            person.name or "Jaya Sonica S.",
            "person",
            [],
            ["contact_info"],
            [
                "What projects has she developed?",
                "What are her technical skills?",
                "Tell me about her internship.",
            ],
        )

    # ==============================================================
    # EXTRACTIVE ANSWER GENERATION
    # ==============================================================

    def _render_extractive_fusion(
        self,
        retrieval: RetrievalResult,
        scored_chunks: Optional[Sequence[ScoredChunk]] = None,
    ) -> str:

        source_chunks = (
            scored_chunks
            if scored_chunks is not None
            else retrieval.scored_chunks
        )

        selected = self._deduplicator.extract_top_sentences(
            source_chunks,
            retrieval.query_analysis.processed.stems,
            max_sentences=5,
        )

        if not selected:
            return UNSUPPORTED_PORTFOLIO_MESSAGE

        grouped: Dict[str, List[str]] = {}

        for sentence, scored_chunk in selected:
            section = scored_chunk.chunk.section_title

            grouped.setdefault(section, []).append(
                sentence
            )

        lines: List[str] = []

        for section, sentences in grouped.items():
            if len(grouped) > 1:
                lines.append(f"**{section}:**")

            if len(sentences) > 1:
                for sentence in sentences:
                    lines.append(f"- {sentence}")
            else:
                lines.extend(sentences)

        return "\n".join(lines)

    # ==============================================================
    # PROJECT RESOLUTION
    # ==============================================================

    def _resolve_target_project(
        self,
        analysis: QuestionAnalysis,
        retrieval: RetrievalResult,
        context: ResolvedContext,
    ) -> Optional[ProjectRecord]:

        if analysis.target_projects:
            for name in analysis.target_projects:
                if name in self._project_by_name:
                    return self._project_by_name[name]

        if context.inherited_entity in self._project_by_name:
            return self._project_by_name[
                context.inherited_entity
            ]

        for scored_chunk in retrieval.scored_chunks[:3]:
            chunk = scored_chunk.chunk

            if (
                chunk.entity_type == "project"
                and chunk.entity_scope in self._project_by_name
            ):
                return self._project_by_name[
                    chunk.entity_scope
                ]

        return None

    # ==============================================================
    # SKILL AND TECHNOLOGY HELPERS
    # ==============================================================

    def _find_skill_record(
        self,
        technology_name: str,
    ) -> Optional[SkillRecord]:

        low = technology_name.lower()

        if low in self._skill_by_lower:
            return self._skill_by_lower[low]

        for key, skill in self._skill_by_lower.items():
            if low in key or key in low:
                return skill

        return None

    def _find_projects_for_tech(
        self,
        technology_name: str,
    ) -> List[str]:

        low = technology_name.lower()
        found: List[str] = []

        for key, projects in self._catalog.tech_to_projects.items():
            key_lower = key.lower()

            if (
                key_lower == low
                or low in key_lower
                or key_lower in low
            ):
                for project_name in projects:
                    if project_name not in found:
                        found.append(project_name)

        for project in self._catalog.projects:
            if any(
                low in technology.lower()
                or technology.lower() in low
                for technology in project.tech_stack
            ):
                if project.name not in found:
                    found.append(project.name)

        return found

    # ==============================================================
    # CITATIONS
    # ==============================================================

    @staticmethod
    def _build_citations(
        scored_chunks: Sequence[ScoredChunk],
    ) -> List[SourceCitation]:

        citations: List[SourceCitation] = []
        seen = set()

        for scored_chunk in scored_chunks:
            chunk = scored_chunk.chunk

            if (
                chunk.chunk_id in seen
                or scored_chunk.score <= 0.05
            ):
                continue

            seen.add(chunk.chunk_id)

            citations.append(
                SourceCitation(
                    chunk_id=chunk.chunk_id,
                    section_title=chunk.section_title,
                    subsection=chunk.subsection,
                    entity_scope=chunk.entity_scope,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    score=scored_chunk.score,
                )
            )

        return citations

    # ==============================================================
    # FINAL RESPONSE PACKER
    # ==============================================================

    @staticmethod
    def _pack(
        answer: str,
        retrieval: RetrievalResult,
        context: ResolvedContext,
        citations: List[SourceCitation],
        active_entity: Optional[str],
        active_entity_type: Optional[str],
        listed_entities: List[Tuple[str, str]],
        facets_shown: List[str],
        followups: List[str],
        decision: Optional[str] = None,
    ) -> GeneratedAnswer:

        return GeneratedAnswer(
            answer=answer,
            intent=retrieval.query_analysis.intent,
            decision=decision or retrieval.decision,
            confidence=retrieval.confidence,
            resolved_query=context.rewritten_query,
            was_context_resolved=context.was_rewritten,
            resolution_notes=context.resolution_notes,
            sources=citations,
            suggested_followups=followups,
            active_entity=active_entity,
            active_entity_type=active_entity_type,
            listed_entities=listed_entities,
            facets_shown=facets_shown,
        )
