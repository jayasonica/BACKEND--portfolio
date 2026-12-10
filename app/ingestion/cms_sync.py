"""Live CMS-to-Chatbot Knowledge Base Synthesizer for Jaya's AI/ML portfolio."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx


MUSIC_SECTION_TERMS = (
    "music",
    "veena",
    "musician",
    "musical",
    "artist award",
    "stage performance",
    "music journey",
    "music achievement",
    "diploma in music",
)


def _is_music_section(section_text: str) -> bool:
    """Identify music-related sections that must not enter the chatbot knowledge base."""
    first_line = section_text.splitlines()[0].lower() if section_text else ""
    return any(term in first_line for term in MUSIC_SECTION_TERMS)


def _extract_raw_sections(base_text: str) -> Dict[int, str]:
    """Extract numbered sections from the base input.txt file."""
    lines = base_text.splitlines()

    header_re = re.compile(r"^(\d+)\.\s+(.+?)\s*$")
    separator_re = re.compile(r"^[-=]{4,}\s*$")

    boundaries: List[Tuple[int, int]] = []

    for idx, line in enumerate(lines):
        match = header_re.match(line.strip())

        if not match:
            continue

        next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""

        if separator_re.match(next_line) or match.group(2).strip().isupper():
            boundaries.append((idx, int(match.group(1))))

    sections: Dict[int, str] = {}

    for i, (start, section_id) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(lines)

        section_text = "\n".join(lines[start:end]).strip()

        if section_text and not _is_music_section(section_text):
            sections[section_id] = section_text

    return sections


def _clean_values(values: Any) -> List[str]:
    """Convert a list of CMS values into clean strings."""
    if not isinstance(values, list):
        return []

    cleaned = []

    for value in values:
        if isinstance(value, str):
            item = value.strip()
        elif isinstance(value, dict):
            item = str(
                value.get("name")
                or value.get("title")
                or value.get("label")
                or ""
            ).strip()
        else:
            item = ""

        if item:
            cleaned.append(item)

    return cleaned


def _render_projects_section(
    projects: List[Dict[str, Any]],
) -> str:
    """Render published AI/ML portfolio projects without inventing project details."""

    published = [
        project
        for project in projects
        if isinstance(project, dict)
        and str(project.get("status", "published")).lower() != "draft"
    ]

    if not published:
        return ""

    def sort_key(item: Dict[str, Any]) -> Tuple[int, str]:
        raw_number = str(item.get("number", "999")).strip()
        digits = re.sub(r"\D+", "", raw_number)

        return (
            int(digits) if digits else 999,
            str(item.get("title") or ""),
        )

    published.sort(key=sort_key)

    output = [
        "4. PROJECTS",
        "------------",
        "",
    ]

    project_number = 0

    for project in published:
        title = str(project.get("title") or "").strip()

        if not title:
            continue

        project_number += 1

        output.append(f"Project {project_number}: {title}")
        output.append("")

        description = str(
            project.get("description")
            or project.get("overview")
            or project.get("problem")
            or ""
        ).strip()

        if description:
            output.extend([
                "Overview:",
                description,
                "",
            ])

        role = str(project.get("role") or "").strip()

        if role:
            output.extend([
                "Role:",
                role,
                "",
            ])

        technologies = _clean_values(
            project.get("tech")
            or project.get("technologies")
            or project.get("techStack")
            or []
        )

        if technologies:
            output.extend([
                "Technology Stack:",
                ", ".join(technologies),
                "",
            ])

        architecture = project.get("architecture")

        if isinstance(architecture, dict):
            architecture_description = str(
                architecture.get("description") or ""
            ).strip()

            components = architecture.get("components") or []

            if architecture_description or components:
                output.append("System Architecture:")

                if architecture_description:
                    output.append(architecture_description)

                for component in components:
                    if not isinstance(component, dict):
                        continue

                    name = str(component.get("name") or "").strip()
                    description = str(
                        component.get("description") or ""
                    ).strip()

                    if name:
                        output.append(
                            f"- {name}: {description}"
                            if description
                            else f"- {name}"
                        )

                output.append("")

        elif isinstance(architecture, str) and architecture.strip():
            output.extend([
                "System Architecture:",
                architecture.strip(),
                "",
            ])

        output.append("")

    if project_number == 0:
        return ""

    return "\n".join(output).strip()


def _render_capabilities_section(
    capabilities: List[Dict[str, Any]],
) -> str:
    """Render technical skills without inventing proficiency or experience."""

    if not capabilities:
        return ""

    output = [
        "5. TECHNICAL SKILLS",
        "-------------------",
        "",
    ]

    for domain in capabilities:
        if not isinstance(domain, dict):
            continue

        title = str(
            domain.get("title")
            or domain.get("name")
            or ""
        ).strip()

        if not title:
            continue

        output.append(f"{title}:")

        skills = domain.get("skills") or []

        for skill in skills:
            if isinstance(skill, str):
                name = skill.strip()

                if name:
                    output.append(f"- {name}")

                continue

            if not isinstance(skill, dict):
                continue

            name = str(skill.get("name") or "").strip()

            if not name:
                continue

            output.append(f"- {name}")

        output.append("")

    return "\n".join(output).strip()


def _merge_contact_section(
    base_sec6: str,
    portfolio_data: Optional[Dict[str, Any]],
) -> str:
    """Merge supported contact information into the base contact section."""

    if not portfolio_data:
        return base_sec6

    contact = portfolio_data.get("contact")

    if not isinstance(contact, dict):
        return base_sec6

    lines = base_sec6.splitlines() if base_sec6 else [
        "6. CONTACT INFORMATION",
        "-----------------------",
    ]

    updates: Dict[str, str] = {}

    if contact.get("email"):
        updates["Email"] = str(contact["email"]).strip()

    social_links = contact.get("socialLinks") or []

    for link in social_links:
        if not isinstance(link, dict):
            continue

        label = str(link.get("label") or "").strip().lower()
        href = str(link.get("href") or "").strip()

        if not href:
            continue

        if label == "github":
            updates["GitHub"] = href

        elif label == "linkedin":
            updates["LinkedIn"] = href

    if contact.get("github"):
        updates["GitHub"] = str(contact["github"]).strip()

    if contact.get("linkedin"):
        updates["LinkedIn"] = str(contact["linkedin"]).strip()

    if contact.get("location"):
        updates["Location"] = str(contact["location"]).strip()

    if not updates:
        return base_sec6

    new_lines: List[str] = []
    replaced = set()

    for line in lines:
        matched_key = None

        for key in updates:
            if line.lower().startswith(f"{key.lower()}:"):
                matched_key = key
                break

        if matched_key:
            new_lines.append(f"{matched_key}: {updates[matched_key]}")
            replaced.add(matched_key)
        else:
            new_lines.append(line)

    for key, value in updates.items():
        if key not in replaced:
            new_lines.append(f"{key}: {value}")

    return "\n".join(new_lines).strip()


def _render_internship_section(
    viyan_data: Optional[Dict[str, Any]],
) -> str:
    """Render Viyan Infotech only as an internship entry."""

    if not isinstance(viyan_data, dict) or not viyan_data:
        return ""

    company = str(
        viyan_data.get("companyName")
        or viyan_data.get("company")
        or "Viyan Infotech"
    ).strip()

    role = str(
        viyan_data.get("role")
        or viyan_data.get("position")
        or "AI & Machine Learning Intern"
    ).strip()

    domain = str(viyan_data.get("domain") or "").strip()

    description = str(
        viyan_data.get("description")
        or viyan_data.get("overview")
        or ""
    ).strip()

    technologies = _clean_values(
        viyan_data.get("technologies")
        or viyan_data.get("techStack")
        or []
    )

    responsibilities = _clean_values(
        viyan_data.get("responsibilities")
        or viyan_data.get("work")
        or []
    )

    output = [
        "3. INTERNSHIP EXPERIENCE",
        "------------------------",
        f"Organization: {company}",
        f"Role: {role}",
    ]

    if domain:
        output.append(f"Domain: {domain}")

    if description:
        output.extend([
            "",
            "Description:",
            description,
        ])

    if technologies:
        output.extend([
            "",
            "Technologies:",
            ", ".join(technologies),
        ])

    if responsibilities:
        output.extend([
            "",
            "Responsibilities:",
        ])

        for item in responsibilities:
            output.append(f"- {item}")

    return "\n".join(output).strip()


def build_merged_kb_text(
    base_kb_text: str,
    portfolio_data: Optional[Dict[str, Any]] = None,
    projects: Optional[List[Dict[str, Any]]] = None,
    capabilities: Optional[List[Dict[str, Any]]] = None,
    viyan_data: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Merge live CMS data with the authoritative AI/ML portfolio knowledge base.

    Music-related sections are excluded.
    Viyan Infotech is represented only as an internship.
    """

    base_sections = _extract_raw_sections(base_kb_text)

    header_lines: List[str] = []

    for line in base_kb_text.splitlines():
        if re.match(r"^1\.\s+", line.strip()):
            break

        header_lines.append(line)

    header = "\n".join(header_lines).strip()

    sec1 = base_sections.get(1, "")
    sec2 = base_sections.get(2, "")

    internship_section = (
        _render_internship_section(viyan_data)
        if viyan_data
        else base_sections.get(3, "")
    )

    projects_section = (
        _render_projects_section(projects)
        if projects
        else base_sections.get(4, "")
    )

    skills_section = (
        _render_capabilities_section(capabilities)
        if capabilities
        else base_sections.get(5, "")
    )

    contact_section = _merge_contact_section(
        base_sections.get(6, ""),
        portfolio_data,
    )

    # Exclude music-related sections, including custom sections 7+.
    extra_sections = [
        base_sections[section_id]
        for section_id in sorted(base_sections)
        if section_id >= 7
        and not _is_music_section(base_sections[section_id])
    ]

    blocks = [
        block
        for block in [
            header,
            sec1,
            sec2,
            internship_section,
            projects_section,
            skills_section,
            contact_section,
            *extra_sections,
        ]
        if block
    ]

    return "\n\n".join(blocks).strip() + "\n"


def fetch_cms_snapshot(
    cms_api_url: str,
    timeout_seconds: float = 65.0,
) -> Tuple[
    Optional[Dict[str, Any]],
    Optional[List[Dict[str, Any]]],
    Optional[List[Dict[str, Any]]],
    Optional[Dict[str, Any]],
]:
    """
    Fetch portfolio information, projects, skills, and internship data
    from the Express CMS.
    """

    base = cms_api_url.strip().rstrip("/")

    if not base:
        return None, None, None, None

    portfolio_data: Optional[Dict[str, Any]] = None
    projects: Optional[List[Dict[str, Any]]] = None
    capabilities: Optional[List[Dict[str, Any]]] = None
    viyan_data: Optional[Dict[str, Any]] = None

    with httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
    ) as client:

        endpoints = [
            (
                "/api/portfolio",
                "portfolio",
            ),
            (
                "/api/projects",
                "projects",
            ),
            (
                "/api/capabilities",
                "capabilities",
            ),
            (
                "/api/internship",
                "internship",
            ),
        ]

        for endpoint, data_type in endpoints:
            try:
                response = client.get(f"{base}{endpoint}")

                if response.status_code != 200:
                    continue

                parsed = response.json()

                if data_type == "portfolio" and isinstance(parsed, dict):
                    portfolio_data = parsed

                elif data_type == "projects" and isinstance(parsed, list):
                    if parsed:
                        projects = parsed

                elif data_type == "capabilities" and isinstance(parsed, list):
                    if parsed:
                        capabilities = parsed

                elif data_type == "internship" and isinstance(parsed, dict):
                    if parsed:
                        viyan_data = parsed

            except (httpx.HTTPError, ValueError, TypeError):
                continue

    return portfolio_data, projects, capabilities, viyan_data


def load_merged_from_cms(
    cms_api_url: str,
    base_kb_path: Path,
    timeout_seconds: float = 65.0,
) -> Optional[str]:
    """
    Fetch CMS data and merge it with input.txt.

    Returns None if the CMS does not provide any usable data.
    """

    (
        portfolio_data,
        projects,
        capabilities,
        viyan_data,
    ) = fetch_cms_snapshot(
        cms_api_url,
        timeout_seconds=timeout_seconds,
    )

    if not any([
        portfolio_data,
        projects,
        capabilities,
        viyan_data,
    ]):
        return None

    base_text = Path(base_kb_path).read_text(
        encoding="utf-8-sig"
    )

    return build_merged_kb_text(
        base_kb_text=base_text,
        portfolio_data=portfolio_data,
        projects=projects,
        capabilities=capabilities,
        viyan_data=viyan_data,
    )