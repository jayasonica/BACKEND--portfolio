
"""Question Understanding Engine for Jaya Sonica's portfolio chatbot."""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from app.models import ExtractedEntity, KnowledgeCatalog, QuestionAnalysis
from app.preprocessing import TextPreprocessingEngine

from .entities import PortfolioEntityRecognizer
from .intent_data import INTENT_TRAINING_SAMPLES


# Subject and framing terms, not specific factual attributes.
ANCHOR_TERMS: Set[str] = {
    "jaya",
    "sonica",
    "rit",
    "rajalakshmi",
    "viyan",
    "infotech",
    "portfolio",
    "she",
    "her",
    "hers",
    "me",
    "my",
    "you",
    "your",
    "tell",
    "about",
    "know",
    "use",
    "used",
    "using",
    "have",
    "has",
    "does",
    "did",
    "work",
    "worked",
    "build",
    "built",
    "develop",
    "developed",
    "create",
    "created",
    "make",
    "made",
    "give",
    "show",
    "list",
    "explain",
    "describe",
    "detail",
    "details",
    "info",
    "information",
    "more",
    "also",
    "please",
    "project",
    "projects",
    "system",
    "systems",
    "application",
    "applications",
    "skill",
    "skills",
    "experience",
    "background",
    "technology",
    "technologies",
    "tech",
    "tool",
    "tools",
    "professional",
    "career",
    "profile",
    "bio",
    "summary",
    "overview",
    "introduction",
    "introduce",
    "general",
    "main",
    "key",
    "all",
    "full",
    "complete",
    "brief",
    "detailed",
    "specific",
    "different",
    "various",
    "her",
}


# Attributes not provided in the portfolio.
# Supported information such as education, awards, email, LinkedIn,
# and GitHub is deliberately excluded from this list.
UNSUPPORTED_ATTRIBUTE_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "compensation",
        re.compile(
            r"\b(salary|compensation|hourly\s+rate|day\s+rate|"
            r"pricing|charge|fees?|net\s+worth|income)\b",
            re.I,
        ),
    ),
    (
        "personal_bio",
        re.compile(
            r"\b(age|how\s+old|birthday|born|birth\s+date|"
            r"married|spouse|wife|husband|children|kids|"
            r"favorite\s+(?:book|movie|food|color|sport)|pet|pets)\b",
            re.I,
        ),
    ),
    (
        "phone_social",
        re.compile(
            r"\b(phone\s+number|mobile\s+number|cell\s+number|"
            r"whatsapp|telegram|twitter|x\.com|instagram|"
            r"facebook|youtube|discord|skype)\b",
            re.I,
        ),
    ),
    (
        "company_financials",
        re.compile(
            r"\b(employee\s+count|headcount|team\s+size|"
            r"annual\s+revenue|valuation|funding|investors|"
            r"series\s+[abc]|company\s+revenue)\b",
            re.I,
        ),
    ),
    (
        "publications",
        re.compile(
            r"\b(patent|patents|research\s+papers?|publications?|"
            r"published\s+papers?|nobel|resume\s+pdf|"
            r"download\s+(?:cv|resume))\b",
            re.I,
        ),
    ),
    (
        "past_employers",
        re.compile(
            r"\b(previous\s+employers?|former\s+companies|"
            r"past\s+companies|work(?:ed)?\s+at\s+google|"
            r"work(?:ed)?\s+at\s+meta|"
            r"work(?:ed)?\s+at\s+amazon|"
            r"work(?:ed)?\s+at\s+microsoft)\b",
            re.I,
        ),
    ),
]


# Words and concepts that establish a connection to this portfolio.
PORTFOLIO_DOMAIN_CUES: Set[str] = {
    "jaya",
    "sonica",
    "portfolio",
    "engineering",
    "engineer",
    "education",
    "college",
    "degree",
    "cgpa",
    "internship",
    "viyan",
    "infotech",
    "rag",
    "document",
    "question",
    "answering",
    "customer",
    "intelligence",
    "sentiment",
    "trackora",
    "karaoke",
    "flutter",
    "veena",
    "music",
    "isai",
    "skills",
    "skill",
    "projects",
    "project",
    "architecture",
    "features",
    "philosophy",
    "principles",
    "career",
    "interests",
    "programming",
    "frontend",
    "backend",
    "database",
    "contact",
    "email",
    "github",
    "linkedin",
    "collaborate",
    "collaboration",
    "genai",
    "llm",
    "llms",
    "transformer",
    "transformers",
    "machine",
    "learning",
    "analytics",
    "tableau",
    "power",
    "bi",
    "python",
    "fastapi",
    "faiss",
    "bm25",
    "bert",
    "pytorch",
    "tensorflow",
    "opencv",
    "yolo",
}


GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|greetings|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"yo|howdy|thanks|thank\s+you)"
    r"(?:\s+(?:there|assistant|bot))?[!.,?]*$",
    re.I,
)

META_BOT_RE = re.compile(
    r"^(?:who\s+are\s+you|what\s+are\s+you|"
    r"what\s+can\s+you\s+(?:do|help\s+me\s+with)|"
    r"how\s+can\s+you\s+help)\??$",
    re.I,
)

COMPARISON_RE = re.compile(
    r"\b(compare|comparison|versus|vs\.?|"
    r"difference\s+between|differ\s+from)\b",
    re.I,
)


class QuestionUnderstandingEngine:
    """
    Understands portfolio questions without pretrained language models.

    Components:
      - Question-type detection.
      - Portfolio entity and technology extraction.
      - Word and character TF-IDF intent classification.
      - Logistic Regression intent prediction.
      - Rule-based intent refinement.
      - Anchor and predicate decomposition.
      - Unsupported attribute detection.
    """

    def __init__(
        self,
        catalog: KnowledgeCatalog,
        preprocessor: TextPreprocessingEngine,
    ) -> None:
        self._catalog = catalog
        self._preprocessor = preprocessor
        self._entity_recognizer = PortfolioEntityRecognizer(catalog)

        self._vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
            ]
        )

        self._classifier = LogisticRegression(
            C=4.5,
            max_iter=500,
            random_state=42,
        )

        self._train_intent_classifier()

    def _train_intent_classifier(self) -> None:
        """Train the local statistical classifier from curated samples."""

        texts: List[str] = []
        labels: List[str] = []

        for intent, examples in INTENT_TRAINING_SAMPLES.items():
            for example in examples:
                cleaned = example.lower().strip()

                if cleaned:
                    texts.append(cleaned)
                    labels.append(intent)

        # Dynamically add project-specific examples from the knowledge catalog.
        for project in self._catalog.projects:
            name = project.name.lower()

            project_examples = [
                (
                    f"tell me about {name}",
                    "PROJECT_OVERVIEW",
                ),
                (
                    f"explain {name}",
                    "PROJECT_OVERVIEW",
                ),
                (
                    f"what technologies does {name} use",
                    "PROJECT_TECH_STACK",
                ),
                (
                    f"what is the technology stack of {name}",
                    "PROJECT_TECH_STACK",
                ),
                (
                    f"what features does {name} have",
                    "PROJECT_FEATURES",
                ),
                (
                    f"how does {name} work",
                    "PROJECT_ARCHITECTURE",
                ),
                (
                    f"explain the architecture of {name}",
                    "PROJECT_ARCHITECTURE",
                ),
            ]

            for example, intent in project_examples:
                texts.append(example)
                labels.append(intent)

        if not texts:
            raise ValueError(
                "Intent training data is empty. "
                "Check INTENT_TRAINING_SAMPLES."
            )

        x_matrix = self._vectorizer.fit_transform(texts)
        self._classifier.fit(x_matrix, labels)

        self._classes = [
            str(class_name)
            for class_name in self._classifier.classes_
        ]

    def analyze(self, query: str) -> QuestionAnalysis:
        """Analyze a visitor question and return structured question information."""

        processed = self._preprocessor.process(query)
        low = processed.normalized.lower()

        entities, unknown_techs = self._entity_recognizer.extract(
            query,
            processed,
        )

        q_type = self._detect_question_type(
            low,
            processed.linguistic_tokens,
        )

        is_greeting = bool(
            GREETING_RE.match(low)
            or META_BOT_RE.match(low)
        )

        is_comparison = bool(COMPARISON_RE.search(low))

        target_projects = [
            entity.canonical_name
            for entity in entities
            if entity.entity_type == "project"
        ]

        target_technologies = [
            entity.canonical_name
            for entity in entities
            if entity.entity_type in ("skill", "technology")
        ]

        target_skill_categories = [
            entity.canonical_name
            for entity in entities
            if entity.entity_type == "skill_category"
        ]

        # Detect attributes that are not documented in input.txt.
        unsupported_cues: List[str] = []

        for cue_name, pattern in UNSUPPORTED_ATTRIBUTE_PATTERNS:
            match = pattern.search(low)

            if match:
                unsupported_cues.append(
                    f"{cue_name}:{match.group(0).lower()}"
                )

        # Stage 1: Statistical TF-IDF + Logistic Regression prediction.
        probabilities = self._classifier.predict_proba(
            self._vectorizer.transform([low])
        )[0]

        ranked_indices = np.argsort(probabilities)[::-1]

        stat_scores: Dict[str, float] = {
            self._classes[index]: float(probabilities[index])
            for index in ranked_indices
        }

        # Stage 2: Entity, question cue, and slot-based refinement.
        intent, intent_conf, secondary_intents, is_multi_aspect = (
            self._refine_intent(
                low=low,
                q_type=q_type,
                is_greeting=is_greeting,
                entities=entities,
                target_projects=target_projects,
                target_technologies=target_technologies,
                target_skill_categories=target_skill_categories,
                unknown_techs=unknown_techs,
                stat_scores=stat_scores,
            )
        )

        # Determine whether the question refers to the portfolio.
        token_set = set(processed.linguistic_tokens)

        has_portfolio_anchor = bool(
            entities
            or (token_set & PORTFOLIO_DOMAIN_CUES)
            or any(
                token in token_set
                for token in ("she", "her", "hers")
            )
            or re.search(
                r"\b(jaya|sonica|your\s+portfolio|this\s+portfolio)\b",
                low,
            )
        )

        # Split subject/framing words from factual predicates.
        anchor_terms: List[str] = []
        predicate_terms: List[str] = []

        for token, stem in zip(
            processed.retrieval_tokens,
            processed.stems,
        ):
            if token in ANCHOR_TERMS or stem in ANCHOR_TERMS:
                anchor_terms.append(token)
            else:
                predicate_terms.append(token)

        keywords = self._preprocessor.extract_keywords_from_processed(
            processed,
            top_n=10,
        )

        return QuestionAnalysis(
            raw_query=query,
            normalized_query=processed.normalized,
            question_type=q_type,
            intent=intent,
            intent_confidence=round(intent_conf, 4),
            secondary_intents=secondary_intents,
            entities=entities,
            target_projects=target_projects,
            target_technologies=target_technologies,
            target_skill_categories=target_skill_categories,
            keywords=keywords,
            anchor_terms=list(dict.fromkeys(anchor_terms)),
            predicate_terms=list(dict.fromkeys(predicate_terms)),
            unsupported_cues=unsupported_cues,
            unknown_technologies=unknown_techs,
            has_portfolio_anchor=has_portfolio_anchor,
            is_greeting=is_greeting,
            is_comparison=is_comparison,
            is_multi_aspect=is_multi_aspect,
            processed=processed,
        )

    @staticmethod
    def _detect_question_type(
        low: str,
        tokens: List[str],
    ) -> str:
        """Identify the main grammatical question type."""

        if GREETING_RE.match(low) or META_BOT_RE.match(low):
            return "GREETING"

        if not tokens:
            return "WHAT"

        first = tokens[0]

        question_words = {
            "who": "WHO",
            "what": "WHAT",
            "how": "HOW",
            "where": "WHERE",
            "when": "WHEN",
            "why": "WHY",
            "which": "WHICH",
        }

        if first in question_words:
            return question_words[first]

        if first in (
            "is",
            "are",
            "does",
            "do",
            "did",
            "can",
            "has",
            "have",
            "was",
            "were",
            "will",
        ):
            return "BOOLEAN_VERIFY"

        if first in (
            "tell",
            "explain",
            "describe",
            "list",
            "show",
            "give",
            "summarize",
            "outline",
            "compare",
        ):
            return "COMMAND_DESCRIBE"

        # Embedded interrogatives.
        for word, label in question_words.items():
            if word in tokens[:6]:
                return label

        return "COMMAND_DESCRIBE"

    def _refine_intent(
        self,
        low: str,
        q_type: str,
        is_greeting: bool,
        entities: List[ExtractedEntity],
        target_projects: List[str],
        target_technologies: List[str],
        target_skill_categories: List[str],
        unknown_techs: List[str],
        stat_scores: Dict[str, float],
    ) -> Tuple[str, float, List[Tuple[str, float]], bool]:
        """Refine statistical intent scores using portfolio-specific rules."""

        if is_greeting:
            return "GREETING", 0.99, [], False

        scores = dict(stat_scores)

        def boost(intent_name: str, delta: float) -> None:
            scores[intent_name] = min(
                1.0,
                scores.get(intent_name, 0.0) + delta,
            )

        has_person = any(
            entity.entity_type == "person"
            for entity in entities
        ) or bool(
            re.search(r"\b(she|her|hers|jaya|sonica)\b", low)
        )

        # ---------------------------------------------------------
        # Education
        # ---------------------------------------------------------
        if re.search(
            r"\b(education|educational|college|degree|"
            r"b\.?tech|engineering\s+degree|"
            r"cgpa|academic|pre[- ]final|"
            r"rajalakshmi|rit)\b",
            low,
        ):
            boost("EDUCATION", 0.85)

        # ---------------------------------------------------------
        # Internship
        # ---------------------------------------------------------
        if re.search(
            r"\b(internship|intern|interned|"
            r"viyan\s+infotech|professional\s+experience)\b",
            low,
        ):
            if re.search(
                r"\b(technologies|technology|stack|"
                r"tools|python|rag|nlp|llm|machine\s+learning)\b",
                low,
            ):
                boost("INTERNSHIP_TECH_STACK", 0.85)
            else:
                boost("INTERNSHIP_OVERVIEW", 0.85)

        # ---------------------------------------------------------
        # Project-specific intents
        # ---------------------------------------------------------
        if target_projects:
            if re.search(
                r"\b(tech|technolog\w+|stack|tools?|frameworks?|"
                r"libraries?|built\s+with|powered\s+by|languages?)\b",
                low,
            ):
                boost("PROJECT_TECH_STACK", 0.80)

            if re.search(
                r"\b(features?|functionality|capabilities|"
                r"what\s+can|does\s+it\s+support|"
                r"what\s+does\s+it\s+do)\b",
                low,
            ):
                boost("PROJECT_FEATURES", 0.82)

            if re.search(
                r"\b(architecture|architected|components?|"
                r"pipeline|how\s+does|how\s+it\s+works|"
                r"under\s+the\s+hood|retrieval|"
                r"embedding|reranking|database|"
                r"workflow|processing)\b",
                low,
            ):
                boost("PROJECT_ARCHITECTURE", 0.80)

            if re.search(
                r"\b(why|reason|chose|choose|"
                r"decision|decisions|used\s+instead|"
                r"trade[- ]?off)\b",
                low,
            ):
                boost("PROJECT_DECISIONS", 0.70)

            if not any(
                scores.get(name, 0.0) > 0.70
                for name in (
                    "PROJECT_TECH_STACK",
                    "PROJECT_FEATURES",
                    "PROJECT_ARCHITECTURE",
                    "PROJECT_DECISIONS",
                )
            ):
                boost("PROJECT_OVERVIEW", 0.70)

        # ---------------------------------------------------------
        # Cross-project technology lookup
        # ---------------------------------------------------------
        if (
            (target_technologies or unknown_techs)
            and re.search(
                r"\b(which\s+projects?|what\s+projects?|"
                r"where\s+(?:did|was|is).*use|"
                r"projects?\s+(?:use|using|used|with|built))\b",
                low,
            )
        ):
            boost("CROSS_PROJECT_TECH", 0.90)

        # ---------------------------------------------------------
        # Project listing
        # ---------------------------------------------------------
        if (
            not target_projects
            and re.search(
                r"\b(projects?|applications?|"
                r"what\s+has\s+(?:she|jaya)\s+"
                r"(?:built|developed|created|made))\b",
                low,
            )
        ):
            boost("PROJECT_LIST", 0.75)

        # ---------------------------------------------------------
        # Skills and technologies
        # ---------------------------------------------------------
        if target_skill_categories and not target_projects:
            boost("SKILLS_BY_CATEGORY", 0.85)

        if (
            (target_technologies or unknown_techs)
            and not target_projects
        ):
            if re.search(
                r"\b(know|knows|experience|proficiency|"
                r"level|familiar|skill|skills|"
                r"does\s+she\s+know|can\s+she\s+use)\b",
                low,
            ):
                boost("SKILL_SPECIFIC", 0.82)

            elif re.search(
                r"\b(which\s+projects?|what\s+projects?)\b",
                low,
            ):
                boost("CROSS_PROJECT_TECH", 0.82)

        if (
            not target_projects
            and not target_skill_categories
            and not target_technologies
            and re.search(
                r"\b(technical\s+skills?|skills?|"
                r"technologies|tech\s+stack|"
                r"specialize|capabilities|"
                r"programming\s+languages?)\b",
                low,
            )
        ):
            boost("SKILLS_OVERVIEW", 0.82)

        # ---------------------------------------------------------
        # Career interests and career objective
        # ---------------------------------------------------------
        if re.search(
            r"\b(career\s+interests?|job\s+roles?|"
            r"roles?\s+(?:interested|looking)|"
            r"ai\s+engineer|machine\s+learning\s+engineer|"
            r"genai\s+developer|rag\s+engineer|"
            r"data\s+analyst|bi\s+developer|"
            r"career\s+paths?)\b",
            low,
        ):
            boost("CAREER_INTERESTS", 0.85)

        if re.search(
            r"\b(career\s+objective|career\s+goal|"
            r"future\s+ambition|long[- ]term\s+goal|"
            r"professional\s+aspiration|"
            r"what\s+does\s+she\s+want\s+to\s+become)\b",
            low,
        ):
            boost("CAREER_OBJECTIVE", 0.85)

        # ---------------------------------------------------------
        # Music journey and achievements
        # ---------------------------------------------------------
        if re.search(
            r"\b(veena|music|musical|"
            r"isai\s+kalaimani|griffin\s+college|"
            r"music\s+diploma|music\s+journey)\b",
            low,
        ):
            if re.search(
                r"\b(award|awards|achievement|"
                r"performances?|stage|television|"
                r"tv|showcase|12\s*\+?|years?)\b",
                low,
            ):
                boost("MUSIC_ACHIEVEMENTS", 0.88)
            else:
                boost("MUSIC_JOURNEY", 0.85)

        if re.search(
            r"\b(best\s+young\s+veena|"
            r"music\s+awards?|veena\s+awards?|"
            r"stage\s+performances?|"
            r"television\s+showcases?)\b",
            low,
        ):
            boost("MUSIC_ACHIEVEMENTS", 0.88)

        # ---------------------------------------------------------
        # Development philosophy
        # ---------------------------------------------------------
        if re.search(
            r"\b(philosophy|principles?|"
            r"learn\s+by\s+building|"
            r"problem\s+solving|"
            r"innovation|engineering\s+mindset|"
            r"development\s+approach|"
            r"development\s+philosophy)\b",
            low,
        ):
            boost("ENGINEERING_PHILOSOPHY", 0.85)

        # ---------------------------------------------------------
        # Contact information
        # ---------------------------------------------------------
        if re.search(
            r"\b(contact|email|gmail|github|"
            r"linkedin|reach\s+(?:her|jaya)|"
            r"contact\s+details|"
            r"connect\s+with\s+(?:her|jaya)|"
            r"where\s+is\s+(?:she|jaya)\s+located|"
            r"location)\b",
            low,
        ):
            boost("CONTACT_INFO", 0.88)

        # ---------------------------------------------------------
        # Collaboration
        # ---------------------------------------------------------
        if re.search(
            r"\b(collaborat\w+|"
            r"professional\s+inquir\w+|"
            r"job\s+opportunit\w+|"
            r"internship\s+opportunit\w+|"
            r"project\s+opportunit\w+)\b",
            low,
        ):
            boost("COLLABORATION_AVAILABILITY", 0.78)

        # ---------------------------------------------------------
        # Identity overview
        # ---------------------------------------------------------
        if (
            has_person
            and not target_projects
            and not target_technologies
            and not target_skill_categories
            and re.search(
                r"\b(who\s+is|tell\s+me\s+about|"
                r"background|bio|overview|"
                r"introduce|summary|role|"
                r"headline|profile)\b",
                low,
            )
        ):
            boost("IDENTITY_OVERVIEW", 0.85)

        # ---------------------------------------------------------
        # Rank the refined scores
        # ---------------------------------------------------------
        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        top_intent, top_score = ranked[0]

        # Group related intents to detect distinct aspects.
        distinct_aspect_groups = {
            "IDENTITY_OVERVIEW": "identity",
            "EDUCATION": "education",
            "ENGINEERING_PHILOSOPHY": "philosophy",
            "INTERNSHIP_OVERVIEW": "internship",
            "INTERNSHIP_TECH_STACK": "internship",
            "PROJECT_LIST": "projects",
            "PROJECT_OVERVIEW": "projects",
            "PROJECT_TECH_STACK": "project_stack",
            "PROJECT_FEATURES": "project_features",
            "PROJECT_ARCHITECTURE": "project_architecture",
            "PROJECT_DECISIONS": "project_decisions",
            "SKILLS_OVERVIEW": "skills",
            "SKILLS_BY_CATEGORY": "skills",
            "SKILL_SPECIFIC": "skills",
            "CROSS_PROJECT_TECH": "cross_project",
            "CAREER_INTERESTS": "career",
            "CAREER_OBJECTIVE": "career",
            "MUSIC_JOURNEY": "music",
            "MUSIC_ACHIEVEMENTS": "music",
            "CONTACT_INFO": "contact",
            "COLLABORATION_AVAILABILITY": "contact",
        }

        top_group = distinct_aspect_groups.get(
            top_intent,
            top_intent,
        )

        secondary: List[Tuple[str, float]] = []

        for candidate, candidate_score in ranked[1:5]:
            if candidate in ("OUT_OF_DOMAIN", "GREETING"):
                continue

            candidate_group = distinct_aspect_groups.get(
                candidate,
                candidate,
            )

            if (
                candidate_score >= 0.65
                and candidate_group != top_group
            ):
                secondary.append(
                    (candidate, round(candidate_score, 4))
                )

        is_multi_aspect = (
            bool(secondary)
            or len(target_projects) >= 2
        )

        return (
            top_intent,
            top_score,
            secondary,
            is_multi_aspect,
        )
