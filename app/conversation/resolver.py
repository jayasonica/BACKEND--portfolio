
"""Deterministic multi-turn reference resolver and context-aware query rewriter (zero LLM)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from app.models import KnowledgeCatalog, ResolvedContext, SessionState
from app.nlp.entities import PortfolioEntityRecognizer
from app.preprocessing import TextPreprocessingEngine


ORDINAL_WORDS: Dict[str, int] = {
    "first": 0,
    "1st": 0,
    "one": 0,
    "1": 0,
    "second": 1,
    "2nd": 1,
    "two": 1,
    "2": 1,
    "third": 2,
    "3rd": 2,
    "three": 2,
    "3": 2,
    "fourth": 3,
    "4th": 3,
    "four": 3,
    "4": 3,
    "fifth": 4,
    "5th": 4,
    "five": 4,
    "5": 4,
    "last": -1,
    "final": -1,
}


ORDINAL_PHRASE_RE = re.compile(
    r"\b(?:the\s+)?(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last|final)"
    r"(?:\s+(one|project|system|item|case\s+study))?\b",
    re.IGNORECASE,
)


NUMBERED_REF_RE = re.compile(
    r"\b(project|item|option|number|#)\s*#?\s*(1|2|3|4|5|one|two|three|four|five)\b",
    re.IGNORECASE,
)


MORE_REQUEST_RE = re.compile(
    r"^(?:tell\s+me\s+more|more\s+details?|more\s+info(?:rmation)?|"
    r"go\s+on|continue|elaborate|what\s+else|anything\s+else)"
    r"(?:\s+(?:about\s+(?:it|that|this|them)))?[.!?]*$",
    re.IGNORECASE,
)


FOLLOWUP_FACET_RE = re.compile(
    r"\b(tech|technolog\w+|stack|tools?|frameworks?|"
    r"architecture|components?|pipeline|retrieval|chunking|"
    r"embeddings?|reranking|sentiment|ner|"
    r"how\s+does\s+it\s+work|"
    r"role|problem|features?|"
    r"skills?|programming|languages?|"
    r"education|degree|college|university|cgpa|"
    r"internship|experience|"
    r"career|objective|"
    r"music|veena|awards?|performances?|"
    r"achievements?|diploma|"
    r"email|contact|github|linkedin|location)\b",
    re.IGNORECASE,
)


ELLIPTIC_PREFIX_RE = re.compile(
    r"^(?:what\s+about|how\s+about|and\s+(?:the|its|her|their|what)?|also|any)\b",
    re.IGNORECASE,
)


OOD_TOPIC_SHIFT_RE = re.compile(
    r"\b(weather|capital\s+of|world\s+cup|recipe|poem|joke|"
    r"president|movie|stock\s+price|photosynthesis|"
    r"mount\s+everest|translate)\b",
    re.IGNORECASE,
)


class ConversationContextResolver:
    """
    Resolves pronouns, ordinals, demonstratives, and short follow-ups
    using SessionState.

    Rewrites visitor questions into self-contained queries for
    portfolio knowledge retrieval without using an LLM.
    """

    def __init__(
        self,
        catalog: KnowledgeCatalog,
        preprocessor: TextPreprocessingEngine,
    ) -> None:
        self._catalog = catalog
        self._preprocessor = preprocessor
        self._entity_recognizer = PortfolioEntityRecognizer(catalog)

    def resolve(
        self,
        query: str,
        session: Optional[SessionState],
    ) -> ResolvedContext:

        clean = query.strip()

        if not clean:
            return ResolvedContext(
                original_query=query,
                rewritten_query="",
                was_rewritten=False,
            )

        # Do not inherit portfolio context for unrelated questions.
        if OOD_TOPIC_SHIFT_RE.search(clean):
            return ResolvedContext(
                original_query=query,
                rewritten_query=clean,
                was_rewritten=False,
            )

        processed = self._preprocessor.process(clean)

        explicit_entities, _ = self._entity_recognizer.extract(
            clean,
            processed,
        )

        explicit_non_person = [
            entity
            for entity in explicit_entities
            if entity.entity_type in (
                "project",
                "skill",
                "skill_category",
                "company",
                "person",
            )
        ]

        rewritten = clean
        notes: List[str] = []
        resolved_entities: List[Tuple[str, str]] = []

        inherited_entity: Optional[str] = None
        inherited_entity_type: Optional[str] = None

        is_follow_up = False
        is_more_request = False
        excluded_facets: List[str] = []

        # --------------------------------------------------------------
        # 1. Handle continuation requests.
        # --------------------------------------------------------------

        if session and session.active_entity and MORE_REQUEST_RE.match(clean):

            entity = session.active_entity
            entity_type = session.active_entity_type or "general"

            rewritten = f"Tell me more details about {entity}"

            inherited_entity = entity
            inherited_entity_type = entity_type

            resolved_entities.append((entity, entity_type))

            is_follow_up = True
            is_more_request = True

            excluded_facets = list(
                session.shown_facets.get(entity, [])
            )

            notes.append(
                f"Expanded continuation request to active entity '{entity}'"
            )

            return ResolvedContext(
                original_query=query,
                rewritten_query=rewritten,
                was_rewritten=True,
                resolution_notes=notes,
                inherited_entity=inherited_entity,
                inherited_entity_type=inherited_entity_type,
                resolved_entities=resolved_entities,
                is_follow_up=is_follow_up,
                is_more_request=is_more_request,
                excluded_facets=excluded_facets,
            )

        # --------------------------------------------------------------
        # 2. Resolve ordinal and numbered references.
        # --------------------------------------------------------------

        rewritten, ordinal_entities, ordinal_notes = self._resolve_ordinals(
            rewritten,
            session,
        )

        if ordinal_entities:
            resolved_entities.extend(ordinal_entities)
            notes.extend(ordinal_notes)

            inherited_entity, inherited_entity_type = ordinal_entities[-1]
            is_follow_up = True

        # --------------------------------------------------------------
        # 3. Resolve personal pronouns to Jaya Sonica.
        # --------------------------------------------------------------

        person_name = self._catalog.person.name or "Jaya Sonica S."

        if re.search(
            r"\b(she|her|hers|herself)\b",
            rewritten,
            re.IGNORECASE,
        ):

            rewritten = re.sub(
                r"\bhers\b",
                f"{person_name}'s",
                rewritten,
                flags=re.IGNORECASE,
            )

            rewritten = re.sub(
                r"\bher\b",
                f"{person_name}'s",
                rewritten,
                flags=re.IGNORECASE,
            )

            rewritten = re.sub(
                r"\b(she|herself)\b",
                person_name,
                rewritten,
                flags=re.IGNORECASE,
            )

            notes.append(
                f"Resolved personal pronoun to '{person_name}'"
            )

            resolved_entities.append((person_name, "person"))

            if session and session.turns:
                is_follow_up = True

        # --------------------------------------------------------------
        # 4. Resolve neuter pronouns and demonstratives.
        # --------------------------------------------------------------

        if session and not explicit_non_person and not ordinal_entities:

            target_pair = self._pick_neuter_target(
                rewritten,
                session,
            )

            if target_pair:

                target_name, target_type = target_pair
                replaced = False

                demo_pattern = re.compile(
                    r"\b(?:this|that|the)\s+"
                    r"(?:project|system|platform|one|skill|tool|"
                    r"technology|degree|internship)\b",
                    re.IGNORECASE,
                )

                if demo_pattern.search(rewritten):
                    rewritten = demo_pattern.sub(
                        target_name,
                        rewritten,
                    )
                    replaced = True

                if re.search(r"\bits\b", rewritten, re.IGNORECASE):
                    rewritten = re.sub(
                        r"\bits\b",
                        f"{target_name}'s",
                        rewritten,
                        flags=re.IGNORECASE,
                    )
                    replaced = True

                if (
                    re.search(r"\bit\b", rewritten, re.IGNORECASE)
                    and not re.search(
                        r"\bis\s+it\s+(?:possible|available|free|open)\b",
                        rewritten,
                        re.IGNORECASE,
                    )
                ):
                    rewritten = re.sub(
                        r"\bit\b",
                        target_name,
                        rewritten,
                        flags=re.IGNORECASE,
                    )
                    replaced = True

                if (
                    not replaced
                    and re.search(
                        r"\b(?:about|for|in|of|with|powers?|uses?)\s+that\b",
                        rewritten,
                        re.IGNORECASE,
                    )
                ):
                    rewritten = re.sub(
                        r"(\b(?:about|for|in|of|with|powers?|uses?)\s+)that\b",
                        lambda match: f"{match.group(1)}{target_name}",
                        rewritten,
                        flags=re.IGNORECASE,
                    )
                    replaced = True

                if replaced:

                    inherited_entity = target_name
                    inherited_entity_type = target_type

                    resolved_entities.append(
                        (target_name, target_type)
                    )

                    is_follow_up = True

                    notes.append(
                        f"Resolved pronoun/demonstrative to "
                        f"'{target_name}' ({target_type})"
                    )

        # --------------------------------------------------------------
        # 5. Resolve plural pronouns using previously listed projects.
        # --------------------------------------------------------------

        if (
            session
            and not explicit_non_person
            and re.search(
                r"\b(they|them|their|theirs)\b",
                rewritten,
                re.IGNORECASE,
            )
        ):

            if session.last_listed_entities:

                names = [
                    name
                    for name, _ in session.last_listed_entities
                ]

                if len(names) > 1:

                    joined_names = ", ".join(names)

                    rewritten = re.sub(
                        r"\b(their|theirs)\b",
                        f"of {joined_names}",
                        rewritten,
                        flags=re.IGNORECASE,
                    )

                    rewritten = re.sub(
                        r"\b(they|them)\b",
                        joined_names,
                        rewritten,
                        flags=re.IGNORECASE,
                    )

                    resolved_entities.extend(
                        session.last_listed_entities
                    )

                    is_follow_up = True

                    notes.append(
                        f"Resolved plural pronoun to listed entities: "
                        f"{joined_names}"
                    )

        # --------------------------------------------------------------
        # 6. Resolve short elliptical follow-up questions.
        # --------------------------------------------------------------

        if (
            session
            and session.active_entity
            and not explicit_entities
            and not resolved_entities
            and len(processed.linguistic_tokens) <= 8
            and (
                FOLLOWUP_FACET_RE.search(rewritten)
                or ELLIPTIC_PREFIX_RE.search(rewritten)
            )
        ):

            target_entity = session.active_entity
            target_type = session.active_entity_type or "general"

            # Prefer the latest project for project-specific questions.
            if target_type == "person" and re.search(
                r"\b(architecture|pipeline|retrieval|chunking|"
                r"embeddings|reranking|stack|components|sentiment)\b",
                rewritten,
                re.IGNORECASE,
            ):

                recent_project = self._recent_entity(
                    session,
                    ("project",),
                )

                if recent_project:
                    target_entity, target_type = recent_project

            stripped_query = re.sub(
                r"^(?:and|also|what\s+about|how\s+about)\s+",
                "",
                rewritten,
                flags=re.IGNORECASE,
            ).strip(" ?.")

            if stripped_query:
                rewritten = (
                    f"{stripped_query} of {target_entity}"
                )
            else:
                rewritten = (
                    f"Tell me more about {target_entity}"
                )

            inherited_entity = target_entity
            inherited_entity_type = target_type

            resolved_entities.append(
                (target_entity, target_type)
            )

            is_follow_up = True

            notes.append(
                f"Inherited active entity '{target_entity}' "
                f"for elliptical follow-up"
            )

        was_rewritten = (
            rewritten.strip().lower() != clean.lower()
        )

        return ResolvedContext(
            original_query=query,
            rewritten_query=rewritten,
            was_rewritten=was_rewritten,
            resolution_notes=notes,
            inherited_entity=inherited_entity,
            inherited_entity_type=inherited_entity_type,
            resolved_entities=resolved_entities,
            is_follow_up=is_follow_up,
            is_more_request=is_more_request,
            excluded_facets=excluded_facets,
        )

    # ------------------------------------------------------------------
    # Ordinal reference resolution
    # ------------------------------------------------------------------

    def _resolve_ordinals(
        self,
        text: str,
        session: Optional[SessionState],
    ) -> Tuple[str, List[Tuple[str, str]], List[str]]:

        resolved: List[Tuple[str, str]] = []
        notes: List[str] = []

        def pick_candidate_list(
            noun_hint: str,
        ) -> List[Tuple[str, str]]:

            hint = (noun_hint or "").lower()

            if "project" in hint or "case" in hint:

                if (
                    session
                    and session.last_listed_entities
                    and all(
                        entity_type == "project"
                        for _, entity_type in session.last_listed_entities
                    )
                ):
                    return session.last_listed_entities

                return [
                    (project.name, "project")
                    for project in self._catalog.projects
                ]

            if session and session.last_listed_entities:
                return session.last_listed_entities

            return [
                (project.name, "project")
                for project in self._catalog.projects
            ]

        def replace_ordinal(match: re.Match[str]) -> str:

            ordinal_word = match.group(1).lower()
            noun = (match.group(2) or "").lower()

            before = text[
                max(0, match.start() - 12):match.start()
            ].lower()

            after = text[
                match.end():min(len(text), match.end() + 12)
            ].lower()

            # Avoid resolving unrelated ordinal expressions.
            if not noun and (
                before.endswith(
                    ("systems ", "privacy ", "edge ", "streaming ")
                )
                or after.startswith(
                    (" year", " month", " time", " sentence", " name")
                )
            ):
                return match.group(0)

            if (
                not noun
                and "the " not in match.group(0).lower()
                and not (
                    session
                    and session.last_listed_entities
                )
            ):
                return match.group(0)

            candidates = pick_candidate_list(noun)

            index = ORDINAL_WORDS.get(ordinal_word)

            if index is None or not candidates:
                return match.group(0)

            if index == -1:
                chosen = candidates[-1]

            elif 0 <= index < len(candidates):
                chosen = candidates[index]

            else:
                return match.group(0)

            resolved.append(chosen)

            notes.append(
                f"Resolved '{match.group(0)}' to "
                f"'{chosen[0]}' ({chosen[1]})"
            )

            return chosen[0]

        rewritten = ORDINAL_PHRASE_RE.sub(
            replace_ordinal,
            text,
        )

        def replace_numbered(match: re.Match[str]) -> str:

            noun = match.group(1).lower()
            number_word = match.group(2).lower()

            candidates = pick_candidate_list(noun)
            index = ORDINAL_WORDS.get(number_word)

            if (
                index is None
                or not (0 <= index < len(candidates))
            ):
                return match.group(0)

            chosen = candidates[index]

            resolved.append(chosen)

            notes.append(
                f"Resolved '{match.group(0)}' to "
                f"'{chosen[0]}' ({chosen[1]})"
            )

            return chosen[0]

        rewritten = NUMBERED_REF_RE.sub(
            replace_numbered,
            rewritten,
        )

        return rewritten, resolved, notes

    # ------------------------------------------------------------------
    # Context target selection
    # ------------------------------------------------------------------

    def _pick_neuter_target(
        self,
        text: str,
        session: SessionState,
    ) -> Optional[Tuple[str, str]]:

        low = text.lower()

        if re.search(
            r"\b(project|system|architecture|pipeline|"
            r"retrieval|chunking|embeddings|sentiment)\b",
            low,
        ):
            return self._recent_entity(
                session,
                ("project",),
            )

        if re.search(
            r"\b(skill|language|framework|library|technology)\b",
            low,
        ):
            return self._recent_entity(
                session,
                ("skill", "technology", "project"),
            )

        if re.search(
            r"\b(internship|company|organization)\b",
            low,
        ):
            return self._recent_entity(
                session,
                ("company", "person"),
            )

        if re.search(
            r"\b(education|degree|college|university|cgpa)\b",
            low,
        ):
            return self._recent_entity(
                session,
                ("person",),
            )

        if re.search(
            r"\b(music|veena|award|performance)\b",
            low,
        ):
            return self._recent_entity(
                session,
                ("person",),
            )

        return self._recent_entity(
            session,
            ("project", "skill", "technology", "person"),
        )

    @staticmethod
    def _recent_entity(
        session: SessionState,
        allowed_types: Tuple[str, ...],
    ) -> Optional[Tuple[str, str]]:

        if (
            session.active_entity
            and session.active_entity_type in allowed_types
        ):
            return (
                session.active_entity,
                session.active_entity_type,
            )

        for turn in reversed(session.turns):

            if (
                turn.active_entity
                and turn.active_entity_type in allowed_types
            ):
                return (
                    turn.active_entity,
                    turn.active_entity_type,
                )

        return None
