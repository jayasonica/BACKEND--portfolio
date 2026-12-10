"""Dynamic portfolio entity, project, skill, and unknown-technology recognizer."""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

from app.models import ExtractedEntity, KnowledgeCatalog, ProcessedText
from app.utils import damerau_levenshtein


# External technologies not currently listed in the portfolio.
# Technologies already present in input.txt are automatically excluded.
CANDIDATE_EXTERNAL_TECHS: Dict[str, str] = {
    "rust": "Rust",
    "golang": "Go",
    "go": "Go",
    "c++": "C++",
    "c#": "C#",
    "php": "PHP",
    "ruby": "Ruby",
    "rails": "Ruby on Rails",
    "ruby on rails": "Ruby on Rails",
    "swift": "Swift",
    "kotlin": "Kotlin",
    "scala": "Scala",
    "elixir": "Elixir",
    "perl": "Perl",
    "matlab": "MATLAB",
    "angular": "Angular",
    "vue": "Vue.js",
    "vue.js": "Vue.js",
    "vuejs": "Vue.js",
    "svelte": "Svelte",
    "flask": "Flask",
    "spring": "Spring",
    "springboot": "Spring Boot",
    "spring boot": "Spring Boot",
    "laravel": "Laravel",
    ".net": ".NET",
    "dotnet": ".NET",
    "mysql": "MySQL",
    "oracle": "Oracle DB",
    "cassandra": "Cassandra",
    "dynamodb": "DynamoDB",
    "elasticsearch": "Elasticsearch",
    "kafka": "Apache Kafka",
    "rabbitmq": "RabbitMQ",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "azure": "Microsoft Azure",
    "jenkins": "Jenkins",
    "ansible": "Ansible",
    "react native": "React Native",
    "solidity": "Solidity",
    "blockchain": "Blockchain",
    "web3": "Web3",
    "unity": "Unity",
    "unreal": "Unreal Engine",
    "unreal engine": "Unreal Engine",
    "haskell": "Haskell",
    "clojure": "Clojure",
    "zig": "Zig",
    "dart": "Dart",
    "objective-c": "Objective-C",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "spark": "Apache Spark",
    "airflow": "Apache Airflow",
}


# Common words excluded from fuzzy entity matching.
FUZZY_BLOCKLIST: Set[str] = {
    "about",
    "after",
    "again",
    "against",
    "build",
    "built",
    "cloud",
    "could",
    "design",
    "does",
    "doing",
    "email",
    "every",
    "first",
    "focus",
    "found",
    "great",
    "group",
    "hello",
    "hours",
    "human",
    "issue",
    "learn",
    "level",
    "local",
    "model",
    "money",
    "month",
    "other",
    "owner",
    "paper",
    "phone",
    "place",
    "point",
    "power",
    "price",
    "print",
    "quick",
    "reach",
    "right",
    "scale",
    "score",
    "serve",
    "share",
    "short",
    "since",
    "skill",
    "small",
    "smart",
    "solve",
    "sound",
    "space",
    "speak",
    "speed",
    "stack",
    "start",
    "state",
    "still",
    "store",
    "story",
    "study",
    "style",
    "super",
    "table",
    "teach",
    "thank",
    "their",
    "there",
    "these",
    "thing",
    "think",
    "third",
    "those",
    "three",
    "times",
    "today",
    "tools",
    "total",
    "touch",
    "track",
    "trade",
    "train",
    "trust",
    "under",
    "using",
    "value",
    "video",
    "voice",
    "water",
    "where",
    "which",
    "while",
    "whole",
    "whose",
    "world",
    "would",
    "write",
    "years",
    "young",
}


# Locations explicitly mentioned in the portfolio.
KNOWN_LOCATIONS: Set[str] = {
    "chennai",
    "thiruvallur",
    "tiruvallur",
    "tamil nadu",
    "india",
    "london",
}


class PortfolioEntityRecognizer:
    """
    Portfolio entity recognizer using:

    1. Longest-span exact and alias matching.
    2. Portfolio location recognition.
    3. Unknown external technology detection.
    4. Bounded Damerau-Levenshtein fuzzy matching.

    No pretrained NER model is required.
    """

    def __init__(self, catalog: KnowledgeCatalog) -> None:
        self._catalog = catalog

        # Match longer aliases before shorter aliases.
        self._sorted_aliases: List[Tuple[str, Tuple[str, str]]] = sorted(
            catalog.entity_aliases.items(),
            key=lambda item: (-len(item[0]), item[0]),
        )

        # Build vocabulary for typo recovery.
        self._fuzzy_vocab: Dict[str, Tuple[str, str]] = {}

        for alias, target in catalog.entity_aliases.items():
            if (
                " " not in alias
                and len(alias) >= 5
                and target[1] in {
                    "person",
                    "company",
                    "project",
                    "skill",
                    "technology",
                    "skill_category",
                }
            ):
                self._fuzzy_vocab[alias] = target

        # Remove technologies already defined in the portfolio catalog.
        known_lower = {
            technology.lower().strip()
            for technology in catalog.all_technologies
        }

        known_lower.update(
            alias.lower().strip()
            for alias in catalog.entity_aliases
        )

        self._external_techs: Dict[str, str] = {
            alias: canonical
            for alias, canonical in CANDIDATE_EXTERNAL_TECHS.items()
            if alias.lower().strip() not in known_lower
        }

    def extract(
        self,
        query: str,
        processed: ProcessedText,
    ) -> Tuple[List[ExtractedEntity], List[str]]:
        """
        Return (entities, unknown_technologies) found in the query.
        """

        low = processed.normalized.lower()

        entities: List[ExtractedEntity] = []
        unknown_techs: List[str] = []

        occupied_spans: List[Tuple[int, int]] = []
        seen_canonical: Set[Tuple[str, str]] = set()

        def overlaps(start: int, end: int) -> bool:
            return any(
                not (end <= existing_start or start >= existing_end)
                for existing_start, existing_end in occupied_spans
            )

        # Tier 1: Longest-first exact and alias matching.
        for alias, (canonical, entity_type) in self._sorted_aliases:
            if len(alias) < 2:
                continue

            pattern = (
                rf"(?<![a-z0-9])"
                rf"{re.escape(alias)}"
                rf"(?![a-z0-9])"
            )

            for match in re.finditer(pattern, low):
                start, end = match.span()

                if overlaps(start, end):
                    continue

                # Avoid treating standalone AI as a category entity.
                if alias == "ai" and entity_type == "skill_category":
                    continue

                key = (canonical, entity_type)

                if key not in seen_canonical:
                    match_kind = (
                        "exact"
                        if alias == canonical.lower()
                        else "alias"
                    )

                    entities.append(
                        ExtractedEntity(
                            canonical_name=canonical,
                            entity_type=entity_type,
                            matched_text=match.group(0),
                            match_kind=match_kind,
                            confidence=(
                                1.0 if match_kind == "exact" else 0.95
                            ),
                        )
                    )

                    seen_canonical.add(key)

                occupied_spans.append((start, end))

        # Tier 2: Recognize locations mentioned in the portfolio.
        for location in sorted(
            KNOWN_LOCATIONS,
            key=len,
            reverse=True,
        ):
            pattern = (
                rf"(?<![a-z0-9])"
                rf"{re.escape(location)}"
                rf"(?![a-z0-9])"
            )

            for match in re.finditer(pattern, low):
                start, end = match.span()

                if overlaps(start, end):
                    continue

                canonical = (
                    "Thiruvallur"
                    if location == "tiruvallur"
                    else location.title()
                )

                key = (canonical, "location")

                if key not in seen_canonical:
                    entities.append(
                        ExtractedEntity(
                            canonical_name=canonical,
                            entity_type="location",
                            matched_text=match.group(0),
                            match_kind="exact",
                            confidence=0.95,
                        )
                    )

                    seen_canonical.add(key)

                occupied_spans.append((start, end))

        # Tier 3: Detect external technologies not in the portfolio.
        # This happens before fuzzy matching to avoid incorrect skill matches.
        for external_alias, external_canonical in sorted(
            self._external_techs.items(),
            key=lambda item: -len(item[0]),
        ):
            pattern = (
                rf"(?<![a-z0-9])"
                rf"{re.escape(external_alias)}"
                rf"(?![a-z0-9])"
            )

            for match in re.finditer(pattern, low):
                start, end = match.span()

                if overlaps(start, end):
                    continue

                if external_canonical not in unknown_techs:
                    unknown_techs.append(external_canonical)

                occupied_spans.append((start, end))

        # Context-aware detection of Go as a programming language.
        go_pattern = (
            r"\b(?:"
            r"go\s+(?:language|lang|programming)"
            r"|program(?:ming)?\s+in\s+go"
            r"|know\s+go"
            r"|use\s+go"
            r")\b"
        )

        if (
            re.search(go_pattern, low)
            and "go" not in {
                technology.lower()
                for technology in self._catalog.all_technologies
            }
            and "Go" not in unknown_techs
        ):
            unknown_techs.append("Go")

        # Context-aware detection of R as a programming language.
        r_pattern = (
            r"\b(?:"
            r"r\s+programming"
            r"|programming\s+in\s+r"
            r"|r\s+language"
            r")\b"
        )

        if (
            re.search(r_pattern, low)
            and "r" not in {
                technology.lower()
                for technology in self._catalog.all_technologies
            }
            and "R" not in unknown_techs
        ):
            unknown_techs.append("R")

        # Tier 4: Fuzzy typo recovery for unmatched portfolio entities.
        matched_words = {
            entity.matched_text.lower()
            for entity in entities
        }

        matched_words.update(
            technology.lower()
            for technology in unknown_techs
        )

        for token in processed.retrieval_tokens:
            if (
                len(token) < 5
                or token in matched_words
                or token in FUZZY_BLOCKLIST
                or token in self._external_techs
                or any(
                    character in token
                    for character in ("/", "@", "$", "%", "<", ">")
                )
            ):
                continue

            max_distance = 1 if len(token) <= 7 else 2

            best_match: Tuple[int, str, str, str] | None = None

            for alias, (canonical, entity_type) in self._fuzzy_vocab.items():
                if abs(len(alias) - len(token)) > max_distance:
                    continue

                # Require the same first character for shorter tokens.
                if len(token) <= 6 and alias[0] != token[0]:
                    continue

                distance = damerau_levenshtein(token, alias)

                if 0 < distance <= max_distance:
                    if (
                        best_match is None
                        or distance < best_match[0]
                    ):
                        best_match = (
                            distance,
                            alias,
                            canonical,
                            entity_type,
                        )

            if best_match is None:
                continue

            distance, _, canonical, entity_type = best_match
            key = (canonical, entity_type)

            if key not in seen_canonical:
                confidence = round(
                    max(
                        0.75,
                        1.0 - distance / max(len(token), 1),
                    ),
                    3,
                )

                entities.append(
                    ExtractedEntity(
                        canonical_name=canonical,
                        entity_type=entity_type,
                        matched_text=token,
                        match_kind="fuzzy",
                        confidence=confidence,
                    )
                )

                seen_canonical.add(key)

        return entities, unknown_techs