
"""Structure-aware parser and hierarchical chunker for Jaya Sonica's portfolio knowledge base."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.models import (
    CompanyRecord,
    DocumentChunk,
    KnowledgeCatalog,
    InternshipRecord,
    PersonRecord,
    ProjectRecord,
    SkillRecord,
)


SECTION_HEADER_RE = re.compile(r"^\s*#{0,6}\s*(\d+)\.\s+(.+?)\s*$")
DASH_RULE_RE = re.compile(r"^[-=]{4,}\s*$")

PROJECT_HEADER_RE = re.compile(
    r"^\s*#{0,6}\s*(?:Project\s+(\d+)|(\d+)\.)\s*:\s*(.+?)(?:\s*\(Slug:\s*([^)]+)\))?\s*$",
    re.IGNORECASE,
)

PROJECT_HEADER_ALT_RE = re.compile(
    r"^\s*#{0,6}\s*Project\s+(\d+):\s*(.+?)(?:\s*\(Slug:\s*([^)]+)\))?\s*$",
    re.IGNORECASE,
)

SKILL_CATEGORY_RE = re.compile(
    r"^([A-Za-z0-9 &/_.+\-]+?)\s*\(([^)]+)\):\s*$"
)

SKILL_ITEM_RE = re.compile(
    r"^-\s+([^:]+):\s*(Expert|Advanced|Intermediate|Beginner|Proficient)"
    r"\s*\((\d+)\s+years?\s+experience\)\s*(?:\|\s*(.+))?$",
    re.IGNORECASE,
)

NUMBERED_ITEM_RE = re.compile(r"^(\d+)\.\s+([^:]+):\s*(.+)$")
BULLET_KV_RE = re.compile(r"^-\s+([^:]+):\s*(.+)$")
KV_LINE_RE = re.compile(
    r"^\*{0,2}([A-Za-z][A-Za-z0-9 &()/_.+\-]{1,60}):\*{0,2}\s*(.+)$"
)


class PortfolioDocumentParser:
    """
    Parses input.txt into:
      1. Structured portfolio metadata.
      2. Hierarchical DocumentChunk objects.
      3. A KnowledgeCatalog for retrieval and answer generation.

    Portfolio facts are read from input.txt. No Peter-specific facts,
    company products, executive roles, or unsupported technologies
    are added by this parser.
    """

    def parse_file(self, path: Path) -> KnowledgeCatalog:
        raw_bytes = path.read_bytes()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8-sig")

        return self.parse_text(
            text=text,
            source_path=str(path),
            content_hash=content_hash,
        )

    def parse_text(
        self,
        text: str,
        source_path: str = "<memory>",
        content_hash: Optional[str] = None,
    ) -> KnowledgeCatalog:

        if content_hash is None:
            content_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

        lines = text.splitlines()
        sections_raw = self._split_top_sections(lines)

        sections_map: Dict[int, str] = {}
        chunks: List[DocumentChunk] = []

        person = PersonRecord()
        company = CompanyRecord()

        projects: List[ProjectRecord] = []
        internships: List[InternshipRecord] = []
        skills: List[SkillRecord] = []

        skills_by_category: Dict[str, List[SkillRecord]] = {}
        category_descriptions: Dict[str, str] = {}

        # Read any metadata before the first numbered section.
        for _, line in self._extract_header(lines):
            match = KV_LINE_RE.match(line.strip())

            if match:
                key = match.group(1).strip().lower()
                value = match.group(2).strip()

                if key == "website":
                    person.website = value

        for sec_id, sec_title, sec_lines in sections_raw:

            sections_map[sec_id] = sec_title
            title = sec_title.lower()

            if any(word in title for word in ("overview", "identity", "profile")):
                chunks.extend(
                    self._parse_identity_section(
                        sec_id,
                        sec_title,
                        sec_lines,
                        person,
                    )
                )

            elif any(
                word in title
                for word in ("philosophy", "development approach", "engineering approach")
            ):
                chunks.extend(
                    self._parse_philosophy_section(
                        sec_id,
                        sec_title,
                        sec_lines,
                        person,
                    )
                )

            elif "internship" in title or "viyan" in title:
                chunks.extend(
                    self._parse_internship_section(
                        sec_id,
                        sec_title,
                        sec_lines,
                        company,
                        person,
                        internships,
                    )
                )

            elif any(
                word in title
                for word in ("project", "case stud")
            ):
                section_chunks, section_projects = self._parse_projects_section(
                    sec_id,
                    sec_title,
                    sec_lines,
                )

                chunks.extend(section_chunks)
                projects.extend(section_projects)

            elif any(
                word in title
                for word in ("skill", "technical expertise", "technical capability")
            ):
                section_chunks, section_skills, descriptions = (
                    self._parse_skills_section(
                        sec_id,
                        sec_title,
                        sec_lines,
                    )
                )

                chunks.extend(section_chunks)
                skills.extend(section_skills)
                category_descriptions.update(descriptions)

                for skill in section_skills:
                    skills_by_category.setdefault(
                        skill.category,
                        [],
                    ).append(skill)

            elif "contact" in title:
                chunks.extend(
                    self._parse_contact_section(
                        sec_id,
                        sec_title,
                        sec_lines,
                        person,
                    )
                )

            else:
                # Some portfolio files place contact details inside the
                # Career section rather than a separate Contact section.
                if "career" in title or "objective" in title:
                    self._extract_contact_fields(sec_lines, person)

                # Education, career, music, achievements, and future
                # sections remain searchable as generic chunks.
                chunks.extend(
                    self._parse_generic_section(
                        sec_id,
                        sec_title,
                        sec_lines,
                    )
                )

        # Keep the internship organization name as metadata only.
        # This does not imply ownership, leadership, or company products.
        if not company.name:
            company.name = "Viyan Infotech"

        if not company.aliases:
            company.aliases = [
                "Viyan Infotech",
                "Viyan Info Tech",
                "Viyan",
            ]

        all_technologies, tech_to_projects = self._build_technology_index(
            projects,
            skills,
            company,
        )

        entity_aliases = self._build_entity_aliases(
            person=person,
            company=company,
            projects=projects,
            skills=skills,

            skills_by_category=skills_by_category,
            all_technologies=all_technologies,
        )

        self._annotate_chunk_entities(
            chunks,
            entity_aliases,
        )

        chunk_map = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }

        return KnowledgeCatalog(
            source_path=source_path,
            content_hash=content_hash,
            loaded_at=datetime.now(timezone.utc),
            total_lines=len(lines),
            sections=sections_map,
            chunks=chunks,
            chunk_map=chunk_map,
            person=person,
            company=company,
            projects=projects,
            skills=skills,
            internships=internships,
            skills_by_category=skills_by_category,
            category_descriptions=category_descriptions,
            all_technologies=all_technologies,
            tech_to_projects=tech_to_projects,
            entity_aliases=entity_aliases,
        )

    @staticmethod
    def _extract_contact_fields(
        sec_lines: List[Tuple[int, str]],
        person: PersonRecord,
    ) -> None:
        for _, raw in sec_lines:
            normalized = raw.strip().replace("**", "").replace("__", "")
            match = KV_LINE_RE.match(normalized)
            if not match:
                continue
            key = match.group(1).strip().lower()
            value = match.group(2).strip()
            if key in {"email", "linkedin", "github", "website", "phone", "location"}:
                person.contact[key] = value
                person.contact[key.title()] = value

    # ------------------------------------------------------------------
    # Section handling
    # ------------------------------------------------------------------

    def _extract_header(
        self,
        lines: List[str],
    ) -> List[Tuple[int, str]]:

        header = []

        for index, line in enumerate(lines, start=1):

            if SECTION_HEADER_RE.match(line.strip()):
                break

            if line.strip() and not DASH_RULE_RE.match(line.strip()):
                header.append((index, line.strip()))

        return header

    def _split_top_sections(
        self,
        lines: List[str],
    ) -> List[Tuple[int, str, List[Tuple[int, str]]]]:

        boundaries: List[Tuple[int, int, str]] = []

        for index, line in enumerate(lines):

            match = SECTION_HEADER_RE.match(line.strip())

            if not match:
                continue

            next_line = (
                lines[index + 1].strip()
                if index + 1 < len(lines)
                else ""
            )

            title = match.group(2).strip()

            if DASH_RULE_RE.match(next_line) or title.isupper():
                boundaries.append(
                    (index, int(match.group(1)), title)
                )

        result = []

        for boundary_index, (start, sec_id, title) in enumerate(boundaries):

            end = (
                boundaries[boundary_index + 1][0]
                if boundary_index + 1 < len(boundaries)
                else len(lines)
            )

            content_start = start + 1

            if (
                content_start < end
                and DASH_RULE_RE.match(lines[content_start].strip())
            ):
                content_start += 1

            section_lines = [
                (line_index + 1, lines[line_index])
                for line_index in range(content_start, end)
            ]

            result.append(
                (sec_id, title, section_lines)
            )

        return result

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    def _parse_identity_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
        person: PersonRecord,
    ) -> List[DocumentChunk]:

        kv_data: Dict[str, str] = {}
        raw_parts = []
        line_numbers = []

        for line_number, raw in sec_lines:

            stripped = raw.strip()

            if not stripped:
                continue

            raw_parts.append(stripped)
            line_numbers.append(line_number)

            match = KV_LINE_RE.match(stripped)

            if match:
                key = match.group(1).strip().lower()
                value = match.group(2).strip()
                kv_data[key] = value

        name_raw = kv_data.get("name", "")

        if "(" in name_raw and ")" in name_raw:
            main_name, alias_part = name_raw.split("(", 1)

            person.name = main_name.strip()
            person.short_name = alias_part.rstrip(")").strip()

        else:
            person.name = name_raw or "Jaya Sonica S."
            person.short_name = person.name

        # Only add aliases belonging to the actual portfolio owner.
        person.aliases = self._dedup_list(
            [
                person.name,
                person.short_name,
                "Jaya Sonica",
                "Jaya",
                "Sonica",
            ]
        )

        person.role = kv_data.get("role", "")
        person.headline = kv_data.get("headline", "")
        person.tagline = kv_data.get("tagline", "")
        person.summary = kv_data.get("summary", "")

        if not raw_parts:
            return []

        raw_text = "\n".join(raw_parts)
        entity_scope = person.name

        return [
            DocumentChunk(
                chunk_id=f"sec{sec_id}_identity_overview",
                section_id=sec_id,
                section_title=sec_title,
                subsection="Professional Overview and Identity",
                entity_scope=entity_scope,
                entity_type="person",
                chunk_type="identity_overview",
                line_start=min(line_numbers),
                line_end=max(line_numbers),
                raw_text=raw_text,
                index_text=(
                    f"{sec_title}. {entity_scope}. "
                    f"{person.role}. {person.headline}. {raw_text}"
                ),
                structured_data=kv_data,
            )
        ]

    # ------------------------------------------------------------------
    # Development philosophy
    # ------------------------------------------------------------------

    def _parse_philosophy_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
        person: PersonRecord,
    ) -> List[DocumentChunk]:

        chunks = []
        intro_lines = []
        focus_lines = []
        philosophy_lines = []
        principles_lines = []

        mode = "intro"

        entity_scope = person.name or "Jaya Sonica S."

        for line_number, raw in sec_lines:

            stripped = raw.strip().replace("**", "").replace("__", "")

            if not stripped:
                continue

            low = stripped.lower()

            if low.startswith("heading:"):
                person.intro_heading = stripped.split(":", 1)[1].strip()
                intro_lines.append((line_number, stripped))
                continue

            if low.startswith("current focus"):
                person.current_focus_title = stripped.rstrip(":")
                mode = "focus"
                focus_lines.append((line_number, stripped))
                continue

            if low.startswith("core philosophy"):
                person.core_philosophy_title = stripped.rstrip(":")
                mode = "philosophy"
                philosophy_lines.append((line_number, stripped))
                continue

            if low.startswith("engineering principles") or low.startswith("development principles"):
                mode = "principles"
                principles_lines.append((line_number, stripped))
                continue

            if mode == "intro":
                intro_lines.append((line_number, stripped))
                person.intro_paragraphs.append(stripped)

            elif mode == "focus":
                focus_lines.append((line_number, stripped))
                person.current_focus = (
                    person.current_focus + " " + stripped
                ).strip()

            elif mode == "philosophy":
                philosophy_lines.append((line_number, stripped))
                person.core_philosophy = (
                    person.core_philosophy + " " + stripped
                ).strip()

            elif mode == "principles":
                principles_lines.append((line_number, stripped))

                match = BULLET_KV_RE.match(stripped)

                if match:
                    person.engineering_principles.append(
                        (
                            match.group(1).strip(),
                            match.group(2).strip(),
                        )
                    )

        if intro_lines:

            raw_text = "\n".join(
                text for _, text in intro_lines
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"sec{sec_id}_professional_intro",
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection="Professional Introduction",
                    entity_scope=entity_scope,
                    entity_type="person",
                    chunk_type="executive_intro",
                    line_start=intro_lines[0][0],
                    line_end=intro_lines[-1][0],
                    raw_text=raw_text,
                    index_text=(
                        f"{sec_title}. {entity_scope}. "
                        f"Professional Introduction. {raw_text}"
                    ),
                    structured_data={
                        "heading": person.intro_heading,
                        "paragraphs": list(person.intro_paragraphs),
                    },
                )
            )

        combined = focus_lines + philosophy_lines

        if combined:

            raw_text = "\n".join(
                text for _, text in combined
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"sec{sec_id}_development_philosophy",
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection="Development Philosophy and Focus",
                    entity_scope=entity_scope,
                    entity_type="person",
                    chunk_type="engineering_philosophy",
                    line_start=min(line for line, _ in combined),
                    line_end=max(line for line, _ in combined),
                    raw_text=raw_text,
                    index_text=(
                        f"{sec_title}. {entity_scope}. "
                        f"Learn by Building. Learning. Engineering. "
                        f"Innovation. Problem Solving. {raw_text}"
                    ),
                    structured_data={
                        "current_focus_title": person.current_focus_title,
                        "current_focus": person.current_focus,
                        "core_philosophy_title": person.core_philosophy_title,
                        "core_philosophy": person.core_philosophy,
                    },
                )
            )

        if principles_lines:

            raw_text = "\n".join(
                text for _, text in principles_lines
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"sec{sec_id}_development_principles",
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection="Development Principles",
                    entity_scope=entity_scope,
                    entity_type="person",
                    chunk_type="engineering_principles",
                    line_start=principles_lines[0][0],
                    line_end=principles_lines[-1][0],
                    raw_text=raw_text,
                    index_text=(
                        f"{sec_title}. {entity_scope}. "
                        f"Development Principles. {raw_text}"
                    ),
                    structured_data={
                        "principles": list(
                            person.engineering_principles
                        )
                    },
                )
            )

        return chunks

    # ------------------------------------------------------------------
    # Internship
    # ------------------------------------------------------------------

    def _parse_internship_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
        company: CompanyRecord,
        person: PersonRecord,
        internships: List[InternshipRecord],
    ) -> List[DocumentChunk]:

        raw_lines = [
            (line_number, raw.strip())
            for line_number, raw in sec_lines
            if raw.strip()
        ]

        if not raw_lines:
            return []

        full_text = "\n".join(
            text for _, text in raw_lines
        )

        # The organization is recorded only as the internship organization.
        for _, text in raw_lines:

            match = KV_LINE_RE.match(text)

            if not match:
                continue

            key = match.group(1).strip().lower()
            value = match.group(2).strip()

            if key in ("company", "organization", "internship organization"):
                company.name = value

        if not company.name:
            company.name = "Viyan Infotech"

        company.aliases = self._dedup_list(
            [
                company.name,
                "Viyan Infotech",
                "Viyan Info Tech",
                "Viyan",
            ]
        )

        entity_scope = company.name

        normalized_lines = [
            (number, text.replace("**", "").replace("__", ""))
            for number, text in raw_lines
        ]
        position = "AI & Machine Learning Intern"
        description_parts: List[str] = []
        focus_areas: List[str] = []
        mode = ""
        for _, text in normalized_lines:
            low = text.lower().strip()
            if low in {"role overview:", "description:"}:
                mode = "description"
                continue
            if low in {"technical focus areas:", "technical focus:"}:
                mode = "focus"
                continue
            if low in {"professional development:", "professional development"}:
                mode = ""
                continue
            field = KV_LINE_RE.match(text)
            if field:
                key = field.group(1).strip().lower()
                value = field.group(2).strip()
                if key in {"position", "role", "designation"}:
                    position = value
                    mode = ""
                    continue
                if key in {"role overview", "description"}:
                    mode = "description"
                    if value:
                        description_parts.append(value)
                    continue
                if key in {"technical focus areas", "technical focus"}:
                    mode = "focus"
                    if value:
                        focus_areas.append(value)
                    continue
                if key in {"professional development"}:
                    mode = ""
                    continue
            if low.startswith("professional development"):
                mode = ""
            elif mode == "focus" and text.startswith("-"):
                focus_areas.append(text.lstrip("- ").strip())
            elif mode == "description" and not text.startswith("-"):
                description_parts.append(text)

        internships.append(
            InternshipRecord(
                organization=entity_scope,
                position=position,
                year="",
                description=" ".join(description_parts),
                technologies=focus_areas,
                areas=focus_areas,
                line_start=raw_lines[0][0],
                line_end=raw_lines[-1][0],
                chunk_ids=[f"sec{sec_id}_internship_overview"],
            )
        )

        return [
            DocumentChunk(
                chunk_id=f"sec{sec_id}_internship_overview",
                section_id=sec_id,
                section_title=sec_title,
                subsection="AI and Machine Learning Internship",
                entity_scope=entity_scope,
                entity_type="company",
                chunk_type="internship_overview",
                line_start=raw_lines[0][0],
                line_end=raw_lines[-1][0],
                raw_text=full_text,
                index_text=(
                    f"{sec_title}. Internship at {entity_scope}. "
                    f"AI and Machine Learning Intern. "
                    f"Python. NLP. LLMs. Transformers. RAG. "
                    f"AI development. {full_text}"
                ),
                structured_data={
                    "organization": entity_scope,
                    "role": "AI & Machine Learning Intern",
                    "details": full_text,
                },
            )
        ]

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------

    def _parse_projects_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
    ) -> Tuple[List[DocumentChunk], List[ProjectRecord]]:

        chunks = []
        projects = []

        project_blocks = []
        current_header = None
        current_lines = []

        for line_number, raw in sec_lines:

            stripped = raw.strip()
            normalized = stripped.replace("**", "").replace("__", "")

            match = PROJECT_HEADER_ALT_RE.match(normalized)

            if not match:
                # Also support headings such as:
                # Project 1: Project Name
                match = PROJECT_HEADER_RE.match(normalized)

            if match:

                if current_header is not None:
                    project_blocks.append(
                        (*current_header, current_lines)
                    )

                if match.group(1):
                    order = int(match.group(1))
                    name = match.group(2).strip()
                    slug = (
                        match.group(3)
                        or name.lower().replace(" ", "-")
                    ).strip()
                else:
                    order = int(match.group(2))
                    name = match.group(3).strip()
                    slug = (
                        match.group(4)
                        or name.lower().replace(" ", "-")
                    ).strip()

                current_header = (order, name, slug)
                current_lines = [(line_number, normalized)]

            elif current_header is not None:
                current_lines.append((line_number, normalized))

        if current_header is not None:
            project_blocks.append(
                (*current_header, current_lines)
            )

        for order, name, slug, project_lines in project_blocks:

            non_empty = [
                (line, text)
                for line, text in project_lines
                if text
            ]

            if not non_empty:
                continue

            project = ProjectRecord(
                order=order,
                name=name,
                slug=slug,
                line_start=non_empty[0][0],
                line_end=non_empty[-1][0],
            )

            buckets: Dict[str, List[Tuple[int, str]]] = {}
            current_subsection: Optional[str] = None

            for line_number, text in non_empty[1:]:

                text = text.replace("**", "").replace("__", "")
                low = text.lower().strip()

                if low.startswith("subtitle:"):
                    project.subtitle = text.split(":", 1)[1].strip()
                    continue

                section_labels = {
                    "problem:": "problem",
                    "overview:": "problem",
                    "description:": "problem",
                    "outcome:": "outcome",
                    "role:": "role",
                    "technology stack:": "tech_stack",
                    "tech stack:": "tech_stack",
                    "key metrics:": "metrics",
                    "key engineering challenges:": "challenges",
                    "system architecture:": "architecture",
                    "key architectural decisions:": "decisions",
                    "lessons learned:": "lessons",
                    "core capabilities:": "features",
                    "system workflow:": "workflow",
                    "key engineering focus:": "engineering_focus",
                }

                if low in section_labels:
                    current_subsection = section_labels[low]
                    buckets.setdefault(current_subsection, [])
                    continue

                if low.startswith("system architecture"):
                    current_subsection = "architecture"
                    buckets.setdefault("architecture", [])

                    if "(" in text and ")" in text:
                        project.architecture_summary = (
                            text.split("(", 1)[1]
                            .rsplit(")", 1)[0]
                            .strip()
                        )

                    continue

                # Support inline key-value fields.
                inline_match = KV_LINE_RE.match(text)

                if inline_match:
                    inline_key = inline_match.group(1).strip().lower()
                    inline_value = inline_match.group(2).strip()

                    inline_map = {
                        "problem": "problem",
                        "overview": "problem",
                        "description": "problem",
                        "outcome": "outcome",
                        "role": "role",
                        "technology stack": "tech_stack",
                        "tech stack": "tech_stack",
                        "architecture": "architecture",
                    }

                    if inline_key in inline_map:
                        current_subsection = inline_map[inline_key]
                        buckets.setdefault(current_subsection, [])
                        buckets[current_subsection].append(
                            (line_number, inline_value)
                        )
                        continue

                if current_subsection:
                    buckets[current_subsection].append(
                        (line_number, text)
                    )

            project.problem = " ".join(
                text for _, text in buckets.get("problem", [])
            )

            project.outcome = " ".join(
                text for _, text in buckets.get("outcome", [])
            )

            project.role = " ".join(
                text for _, text in buckets.get("role", [])
            )

            stack_text = " ".join(
                text for _, text in buckets.get("tech_stack", [])
            )

            if stack_text:
                project.tech_stack = [
                    item.strip()
                    for item in re.split(r",|;", stack_text)
                    if item.strip()
                ]

            # Preserve optional structured fields if the input actually
            # contains them. The parser does not generate missing values.
            for _, text in buckets.get("metrics", []):
                match = BULLET_KV_RE.match(text)
                if match:
                    project.metrics.append(
                        (
                            match.group(1).strip(),
                            match.group(2).strip(),
                        )
                    )

            for _, text in buckets.get("challenges", []):
                match = BULLET_KV_RE.match(text)
                if match:
                    project.challenges.append(
                        (
                            match.group(1).strip(),
                            match.group(2).strip(),
                        )
                    )

            for _, text in buckets.get("architecture", []):
                match = BULLET_KV_RE.match(text)

                if match:
                    project.architecture_components.append(
                        (
                            match.group(1).strip(),
                            match.group(2).strip(),
                        )
                    )

            for _, text in buckets.get("decisions", []):
                match = BULLET_KV_RE.match(text)

                if match:
                    project.decisions.append(
                        (
                            match.group(1).strip(),
                            match.group(2).strip(),
                        )
                    )

            for _, text in buckets.get("lessons", []):
                project.lessons.append(text.lstrip("- ").strip())

            for _, text in buckets.get("features", []):
                feature = text.lstrip("- ").strip()
                if feature:
                    project.features.append(feature)

            # Create the main project chunk.
            summary_parts = [
                f"Project {order}: {name}",
                f"Subtitle: {project.subtitle}" if project.subtitle else "",
                f"Description: {project.problem}" if project.problem else "",
                f"Outcome: {project.outcome}" if project.outcome else "",
                f"Role: {project.role}" if project.role else "",
                (
                    f"Technology Stack: {', '.join(project.tech_stack)}"
                    if project.tech_stack
                    else ""
                ),
            ]

            summary_text = "\n".join(
                part for part in summary_parts if part
            )

            summary_id = (
                f"sec{sec_id}_project_{order}_overview"
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=summary_id,
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection="Project Overview",
                    entity_scope=name,
                    entity_type="project",
                    project_order=order,
                    chunk_type="project_overview",
                    line_start=project.line_start,
                    line_end=project.line_end,
                    raw_text=summary_text,
                    index_text=(
                        f"{sec_title}. Project {order}. "
                        f"{name}. {slug}. {summary_text}"
                    ),
                    structured_data={
                        "order": order,
                        "name": name,
                        "slug": slug,
                        "subtitle": project.subtitle,
                        "problem": project.problem,
                        "outcome": project.outcome,
                        "role": project.role,
                        "tech_stack": list(project.tech_stack),
                    },
                )
            )

            project.chunk_ids.append(summary_id)

            facet_specs = [
                (
                    "problem",
                    "Project Description",
                    "project_problem",
                    {"problem": project.problem},
                ),
                (
                    "outcome",
                    "Project Outcome",
                    "project_outcome",
                    {"outcome": project.outcome},
                ),
                (
                    "role",
                    "Project Role",
                    "project_role",
                    {"role": project.role},
                ),
                (
                    "tech_stack",
                    "Technology Stack",
                    "project_tech_stack",
                    {"tech_stack": list(project.tech_stack)},
                ),
                (
                    "architecture",
                    "Project Architecture",
                    "project_architecture",
                    {
                        "summary": project.architecture_summary,
                        "components": list(project.architecture_components),
                    },
                ),
                (
                    "metrics",
                    "Project Metrics",
                    "project_metrics",
                    {"metrics": list(project.metrics)},
                ),
                (
                    "challenges",
                    "Project Challenges",
                    "project_challenges",
                    {"challenges": list(project.challenges)},
                ),
                (
                    "decisions",
                    "Project Decisions",
                    "project_decisions",
                    {"decisions": list(project.decisions)},
                ),
                (
                    "lessons",
                    "Project Lessons",
                    "project_lessons",
                    {"lessons": list(project.lessons)},
                ),
            ]

            for key, label, chunk_type, structured_data in facet_specs:

                bucket = buckets.get(key)

                if not bucket:
                    continue

                body = "\n".join(
                    text for _, text in bucket
                )

                if key == "architecture" and project.architecture_summary:
                    body = (
                        f"Architecture Summary: "
                        f"{project.architecture_summary}\n{body}"
                    )

                chunk_id = (
                    f"sec{sec_id}_project_{order}_{key}"
                )

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        section_id=sec_id,
                        section_title=sec_title,
                        subsection=label,
                        entity_scope=name,
                        entity_type="project",
                        project_order=order,
                        chunk_type=chunk_type,
                        line_start=bucket[0][0],
                        line_end=bucket[-1][0],
                        raw_text=body,
                        index_text=(
                            f"{name}. {slug}. {label}. {body}"
                        ),
                        structured_data=structured_data,
                    )
                )

                project.chunk_ids.append(chunk_id)

            projects.append(project)

        # Project directory for project-listing questions.
        if projects:

            listing = [
                (
                    f"{project.order}. {project.name}: "
                    f"{project.subtitle or project.problem}. "
                    f"Stack: {', '.join(project.tech_stack)}"
                )
                for project in projects
            ]

            chunks.append(
                DocumentChunk(
                    chunk_id=f"sec{sec_id}_projects_directory",
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection="Portfolio Projects",
                    entity_scope="Portfolio Projects",
                    entity_type="project_list",
                    chunk_type="project_list",
                    line_start=projects[0].line_start,
                    line_end=projects[-1].line_end,
                    raw_text="\n".join(listing),
                    index_text=(
                        f"{sec_title}. Jaya Sonica's portfolio projects. "
                        + " ".join(listing)
                    ),
                    structured_data={
                        "projects": [
                            project.name
                            for project in projects
                        ]
                    },
                )
            )

        return chunks, projects

    # ------------------------------------------------------------------
    # Skills
    # ------------------------------------------------------------------

    def _parse_skills_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
    ) -> Tuple[List[DocumentChunk], List[SkillRecord], Dict[str, str]]:

        chunks = []
        skills = []
        category_descriptions = {}

        current_category: Optional[str] = None
        current_description = ""

        category_buckets: Dict[
            str,
            List[Tuple[int, str, SkillRecord]],
        ] = {}

        for line_number, raw in sec_lines:

            stripped = raw.strip()

            if not stripped:
                continue

            heading = re.sub(r"^#{1,6}\s*", "", stripped).strip()
            category_match = SKILL_CATEGORY_RE.match(heading)

            if heading != stripped and not stripped.startswith("-"):
                current_category = heading.rstrip(":")
                current_description = ""
                category_descriptions.setdefault(current_category, "")
                category_buckets.setdefault(current_category, [])
                continue

            if category_match and not stripped.startswith("-"):

                current_category = category_match.group(1).strip()
                current_description = category_match.group(2).strip()

                category_descriptions[current_category] = (
                    current_description
                )

                category_buckets.setdefault(
                    current_category,
                    [],
                )

                continue

            if not current_category:
                continue

            normalized_skill_line = stripped.replace("**", "").replace("__", "")
            had_bullet = normalized_skill_line.startswith("-")
            if had_bullet:
                normalized_skill_line = normalized_skill_line[1:].strip()
            elif " — " not in normalized_skill_line and ":" not in normalized_skill_line:
                continue

            if " — " in normalized_skill_line and ":" not in normalized_skill_line:
                skill_name, skill_description = normalized_skill_line.split(" — ", 1)
                normalized_skill_line = f"- {skill_name.strip()}: {skill_description.strip()}"
            elif not normalized_skill_line.startswith("-"):
                normalized_skill_line = f"- {normalized_skill_line}"

            skill = self._parse_skill_line(
                line_number=line_number,
                line_text=normalized_skill_line,
                category=current_category,
                category_desc=current_description,
                sec_id=sec_id,
            )

            if not skill:
                continue

            skills.append(skill)

            category_buckets[current_category].append(
                (line_number, stripped, skill)
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=skill.chunk_id,
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection=current_category,
                    entity_scope=skill.name,
                    entity_type="skill",
                    category=current_category,
                    chunk_type="skill_item",
                    line_start=line_number,
                    line_end=line_number,
                    raw_text=normalized_skill_line.lstrip("- ").strip(),
                    index_text=(
                        f"{sec_title}. {current_category}. "
                        f"{current_description}. "
                        f"Skill: {skill.name}. "
                        f"{normalized_skill_line.lstrip('- ').strip()}"
                    ),
                    structured_data={
                        "name": skill.name,
                        "category": skill.category,
                        "proficiency": skill.proficiency,
                        "years_experience": skill.years_experience,
                        "projects": list(skill.projects),
                        "certification": skill.certification,
                        "related": list(skill.related),
                    },
                )
            )

        for category, rows in category_buckets.items():

            if not rows:
                continue

            slug = re.sub(
                r"[^a-z0-9]+",
                "_",
                category.lower(),
            ).strip("_")

            description = category_descriptions.get(
                category,
                "",
            )

            raw_body = (
                f"{category}:\n"
                + "\n".join(
                    text for _, text, _ in rows
                )
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"sec{sec_id}_skills_{slug}",
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection=category,
                    entity_scope=category,
                    entity_type="skill_category",
                    category=category,
                    chunk_type="skill_category",
                    line_start=rows[0][0],
                    line_end=rows[-1][0],
                    raw_text=raw_body,
                    index_text=(
                        f"{sec_title}. Technical Skills. "
                        f"{category}. {raw_body}"
                    ),
                    structured_data={
                        "category": category,
                        "description": description,
                        "skills": [
                            skill.name
                            for _, _, skill in rows
                        ],
                    },
                )
            )

        # If the skills section uses simple bullets rather than
        # category headings, retain it as a searchable section.
        if not chunks:
            chunks.extend(
                self._parse_generic_section(
                    sec_id,
                    sec_title,
                    sec_lines,
                )
            )

        return chunks, skills, category_descriptions

    def _parse_skill_line(
        self,
        line_number: int,
        line_text: str,
        category: str,
        category_desc: str,
        sec_id: int,
    ) -> Optional[SkillRecord]:

        match = SKILL_ITEM_RE.match(line_text)

        if not match:

            kv = BULLET_KV_RE.match(line_text)

            if not kv:
                if not line_text.startswith("-"):
                    return None
                name = line_text[1:].strip()
            else:
                name = kv.group(1).strip()

            slug = re.sub(
                r"[^a-z0-9]+",
                "_",
                name.lower(),
            ).strip("_")

            return SkillRecord(
                name=name,
                category=category,
                category_description=category_desc,
                proficiency="",
                years_experience=None,
                years_text="",
                line_number=line_number,
                chunk_id=f"sec{sec_id}_skill_{slug}",
            )

        name = match.group(1).strip()
        proficiency = match.group(2).strip()
        years = int(match.group(3))
        extra = match.group(4) or ""

        projects = []
        certification = None
        related = []

        for part in [
            item.strip()
            for item in extra.split("|")
            if item.strip()
        ]:

            if ":" not in part:
                continue

            key, value = part.split(":", 1)

            key = key.strip().lower()
            value = value.strip()

            if key == "projects":
                projects = [
                    item.strip()
                    for item in value.split(",")
                    if item.strip()
                ]

            elif key == "certification":
                certification = value

            elif key == "related":
                related = [
                    item.strip()
                    for item in value.split(",")
                    if item.strip()
                ]

        slug = re.sub(
            r"[^a-z0-9]+",
            "_",
            name.lower(),
        ).strip("_")

        return SkillRecord(
            name=name,
            category=category,
            category_description=category_desc,
            proficiency=proficiency,
            years_experience=years,
            years_text=f"{years} years",
            projects=projects,
            certification=certification,
            related=related,
            line_number=line_number,
            chunk_id=f"sec{sec_id}_skill_{slug}",
        )

    # ------------------------------------------------------------------
    # Contact
    # ------------------------------------------------------------------

    def _parse_contact_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
        person: PersonRecord,
    ) -> List[DocumentChunk]:

        raw_lines = []

        for line_number, raw in sec_lines:

            stripped = raw.strip()

            if not stripped:
                continue

            raw_lines.append((line_number, stripped))

            match = KV_LINE_RE.match(stripped)

            if match:

                key = match.group(1).strip()
                value = match.group(2).strip()

                person.contact[key] = value

        if not raw_lines:
            return []

        entity_scope = person.name or "Jaya Sonica S."

        full_text = "\n".join(
            text for _, text in raw_lines
        )

        return [
            DocumentChunk(
                chunk_id=f"sec{sec_id}_contact_info",
                section_id=sec_id,
                section_title=sec_title,
                subsection="Contact Information",
                entity_scope=entity_scope,
                entity_type="contact",
                chunk_type="contact_info",
                line_start=raw_lines[0][0],
                line_end=raw_lines[-1][0],
                raw_text=full_text,
                index_text=(
                    f"{sec_title}. Contact information for "
                    f"{entity_scope}. Email. LinkedIn. GitHub. "
                    f"Location. {full_text}"
                ),
                structured_data=dict(person.contact),
            )
        ]

    # ------------------------------------------------------------------
    # Generic sections: education, career, music, achievements, etc.
    # ------------------------------------------------------------------

    def _parse_generic_section(
        self,
        sec_id: int,
        sec_title: str,
        sec_lines: List[Tuple[int, str]],
    ) -> List[DocumentChunk]:

        chunks = []
        paragraphs = []
        current_paragraph = []

        for line_number, raw in sec_lines:

            stripped = raw.strip()

            if not stripped:

                if current_paragraph:
                    paragraphs.append(current_paragraph)
                    current_paragraph = []

            else:
                current_paragraph.append(
                    (line_number, stripped)
                )

        if current_paragraph:
            paragraphs.append(current_paragraph)

        title = sec_title.lower()

        if "education" in title:
            chunk_type = "education"
            entity_type = "education"
            subsection = "Education"

        elif "career" in title or "objective" in title:
            chunk_type = "career_interests"
            entity_type = "person"
            subsection = "Career Interests and Objective"

        elif any(
            word in title
            for word in ("music", "veena", "artist", "achievement")
        ):
            chunk_type = "music_overview"
            entity_type = "person"
            subsection = "Music Journey and Achievements"

        else:
            chunk_type = "general_paragraph"
            entity_type = "general"
            subsection = sec_title

        for index, paragraph in enumerate(paragraphs, start=1):

            raw_text = "\n".join(
                text for _, text in paragraph
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"sec{sec_id}_para_{index}",
                    section_id=sec_id,
                    section_title=sec_title,
                    subsection=subsection,
                    entity_scope=sec_title,
                    entity_type=entity_type,
                    chunk_type=chunk_type,
                    line_start=paragraph[0][0],
                    line_end=paragraph[-1][0],
                    raw_text=raw_text,
                    index_text=(
                        f"{sec_title}. {subsection}. {raw_text}"
                    ),
                    structured_data={
                        "section": sec_title,
                        "content": raw_text,
                    },
                )
            )

        return chunks

    # ------------------------------------------------------------------
    # Technology index
    # ------------------------------------------------------------------

    def _build_technology_index(
        self,
        projects: List[ProjectRecord],
        skills: List[SkillRecord],
        company: CompanyRecord,
    ) -> Tuple[List[str], Dict[str, List[str]]]:

        technology_map: Dict[str, str] = {}
        tech_to_projects: Dict[str, List[str]] = {}

        def register_technology(
            name: str,
            project_name: Optional[str] = None,
        ) -> None:

            clean = name.strip()

            if not clean:
                return

            key = clean.lower()

            canonical = technology_map.setdefault(
                key,
                clean,
            )

            if project_name:

                linked_projects = tech_to_projects.setdefault(
                    canonical,
                    [],
                )

                if project_name not in linked_projects:
                    linked_projects.append(project_name)

        # Skills are the primary source of technologies.
        for skill in skills:

            register_technology(skill.name)

            if "&" in skill.name:

                for part in skill.name.split("&"):
                    register_technology(part.strip())

            for related in skill.related:
                register_technology(related)

        # Technologies explicitly listed in each project.
        for project in projects:

            for technology in project.tech_stack:
                register_technology(
                    technology,
                    project.name,
                )

            architecture_text = " ".join(
                f"{key} {value}"
                for key, value in project.architecture_components
            )

            architecture_candidates = (
                "Python",
                "FastAPI",
                "FAISS",
                "Sentence Transformers",
                "BM25",
                "Cross-Encoder",
                "Ollama",
                "SQLite",
                "Pandas",
                "NumPy",
                "Scikit-learn",
                "TF-IDF",
                "Logistic Regression",
                "BERT",
                "Flutter",
            )

            for candidate in architecture_candidates:

                if candidate.lower() in architecture_text.lower():
                    register_technology(
                        candidate,
                        project.name,
                    )

        # Link skill references to projects only when the project
        # name is explicitly present in the input data.
        project_lookup = {
            project.name.lower(): project.name
            for project in projects
        }

        for skill in skills:

            for project_reference in skill.projects:

                canonical_project = project_lookup.get(
                    project_reference.lower()
                )

                if canonical_project:
                    register_technology(
                        skill.name,
                        canonical_project,
                    )

        return (
            sorted(
                technology_map.values(),
                key=str.lower,
            ),
            tech_to_projects,
        )

    # ------------------------------------------------------------------
    # Entity aliases
    # ------------------------------------------------------------------

    def _build_entity_aliases(
        self,
        person: PersonRecord,
        company: CompanyRecord,
        projects: List[ProjectRecord],
        skills: List[SkillRecord],
        skills_by_category: Dict[str, List[SkillRecord]],
        all_technologies: List[str],
    ) -> Dict[str, Tuple[str, str]]:

        aliases: Dict[str, Tuple[str, str]] = {}

        def add(
            alias: str,
            canonical: str,
            entity_type: str,
        ) -> None:

            key = alias.strip().lower()

            if key and key not in aliases:
                aliases[key] = (
                    canonical,
                    entity_type,
                )

        # Person aliases.
        person_name = person.name or "Jaya Sonica S."

        for alias in person.aliases:
            add(alias, person_name, "person")

        add("Jaya Sonica", person_name, "person")
        add("Jaya", person_name, "person")
        add("Sonica", person_name, "person")

        # Internship organization.
        company_name = company.name or "Viyan Infotech"

        for alias in company.aliases:
            add(alias, company_name, "company")

        add("Viyan Infotech", company_name, "company")
        add("Viyan Info Tech", company_name, "company")
        add("Viyan", company_name, "company")

        # Projects and aliases derived from actual project names.
        for project in projects:

            add(project.name, project.name, "project")
            add(project.slug, project.name, "project")

            add(
                project.slug.replace("-", " "),
                project.name,
                "project",
            )

            low_name = project.name.lower()

            if "rag" in low_name:

                for alias in (
                    "RAG project",
                    "RAG system",
                    "document question answering",
                    "document chatbot",
                    "document question answering system",
                ):
                    add(alias, project.name, "project")

            if "customer intelligence" in low_name:

                for alias in (
                    "customer reviews",
                    "sentiment analysis project",
                    "customer sentiment analysis",
                    "review analysis",
                ):
                    add(alias, project.name, "project")

            if "trackora" in low_name:

                for alias in (
                    "karaoke application",
                    "karaoke app",
                    "karaoke track manager",
                ):
                    add(alias, project.name, "project")

        # Skill categories.
        for category in skills_by_category:

            add(
                category,
                category,
                "skill_category",
            )

            low = category.lower()

            if "programming" in low:
                for alias in (
                    "programming",
                    "programming languages",
                    "coding languages",
                ):
                    add(alias, category, "skill_category")

            elif "ai" in low or "machine learning" in low:
                for alias in (
                    "ai",
                    "ai/ml",
                    "machine learning",
                    "deep learning",
                    "artificial intelligence",
                    "data science",
                ):
                    add(alias, category, "skill_category")

            elif "data" in low or "business intelligence" in low:
                for alias in (
                    "data analytics",
                    "business intelligence",
                    "bi",
                    "data visualization",
                ):
                    add(alias, category, "skill_category")

            elif "frontend" in low:
                for alias in (
                    "frontend",
                    "front end",
                    "front-end",
                    "web development",
                ):
                    add(alias, category, "skill_category")

            elif "backend" in low:
                for alias in (
                    "backend",
                    "back end",
                    "back-end",
                    "server side",
                ):
                    add(alias, category, "skill_category")

        # Skills and technologies.
        for skill in skills:

            add(skill.name, skill.name, "skill")

            compact = re.sub(
                r"[\s.\-]+",
                "",
                skill.name.lower(),
            )

            if compact != skill.name.lower() and len(compact) >= 3:
                add(compact, skill.name, "skill")

        for technology in all_technologies:
            add(
                technology,
                technology,
                "technology",
            )

        # Only use shorthand aliases whose targets exist in the catalog.
        technology_shortcuts = {
            "js": "JavaScript",
            "nodejs": "Node.js",
            "node js": "Node.js",
            "postgres": "PostgreSQL",
            "sklearn": "Scikit-learn",
            "scikit learn": "Scikit-learn",
            "tf-idf": "TF-IDF",
            "rag": "RAG",
            "bi": "Business Intelligence",
        }

        technology_lookup = {
            technology.lower(): technology
            for technology in all_technologies
        }

        skill_lookup = {
            skill.name.lower(): skill.name
            for skill in skills
        }

        for shortcut, target in technology_shortcuts.items():

            canonical = technology_lookup.get(
                target.lower()
            ) or skill_lookup.get(target.lower())

            if canonical:

                entity_type = (
                    "skill"
                    if canonical.lower() in skill_lookup
                    else "technology"
                )

                add(
                    shortcut,
                    canonical,
                    entity_type,
                )

        return aliases

    # ------------------------------------------------------------------
    # Chunk entity annotation
    # ------------------------------------------------------------------

    def _annotate_chunk_entities(
        self,
        chunks: List[DocumentChunk],
        entity_aliases: Dict[str, Tuple[str, str]],
    ) -> None:

        sorted_aliases = sorted(
            entity_aliases.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        )

        for chunk in chunks:

            low_text = chunk.index_text.lower()

            found = []
            seen = set()

            if chunk.entity_scope:
                found.append(chunk.entity_scope)
                seen.add(chunk.entity_scope)

            for alias, (canonical, _) in sorted_aliases:

                if canonical in seen or len(alias) < 2:
                    continue

                pattern = (
                    rf"(?<![a-z0-9])"
                    rf"{re.escape(alias)}"
                    rf"(?![a-z0-9])"
                )

                if re.search(pattern, low_text):

                    found.append(canonical)
                    seen.add(canonical)

            chunk.entities_mentioned = found

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _dedup_list(items: List[str]) -> List[str]:

        seen = set()
        result = []

        for item in items:

            clean = item.strip()

            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                result.append(clean)

        return result
