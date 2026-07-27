import re

from backend.config.enums import IntentClass

# A message carrying any of these reads as a request to compute something.
# It suppresses the meta/out-of-scope keyword patterns, which otherwise fire on
# incidental words ("help me compare revenue", "tell me a breakdown of sales")
# and answer an analysis question with a canned blurb or a refusal.
_ANALYTICAL_SIGNAL = re.compile(
    r"\b(analy[sz]e|compare|breakdown|break\s+down|plot|chart|graph|trend|"
    r"average|avg|mean|median|sum|total|count|correlat\w*|distribution|"
    r"outlier\w*|top|bottom|rank|group(?:ed)?\s+by|by\s+\w+|per\s+\w+|"
    r"over\s+time|highest|lowest|max|min|filter|where|between|versus|vs)\b",
    re.IGNORECASE,
)


class TurnRouter:
    """Classifies user messages code-first using regex/keywords with LLM fallback."""

    def __init__(self) -> None:
        # Greetings patterns
        self._chitchat_patterns = [
            re.compile(
                r"^\s*(hi|hello|hey|good\s+morning|good\s+afternoon|yo|greetings|howdy)\b",
                re.IGNORECASE,
            ),
            re.compile(r"^\s*(how\s+are\s+you|what\'s\s+up|sup)\b", re.IGNORECASE),
        ]
        # Out of scope patterns.
        # The creative-request verbs must bind to a creative-artifact noun:
        # a bare "tell me a ..." also opens "tell me a breakdown of revenue".
        self._out_of_scope_patterns = [
            re.compile(
                r"\b(poem|joke|recipe|song|translate|write\s+code|code\s+a\s+game)\b", re.IGNORECASE
            ),
            re.compile(
                r"\b(write|tell|sing|compose)\s+(me\s+)?(a|an|the)\s+"
                r"(poem|joke|story|song|recipe|essay|limerick|rap)\b",
                re.IGNORECASE,
            ),
        ]
        # Meta patterns.
        # "help" is only meta when it is the whole request — never as a verb
        # inside an analysis question ("help me compare revenue by region").
        self._meta_patterns = [
            re.compile(r"^\s*help\s*[?!.]*\s*$", re.IGNORECASE),
            re.compile(
                r"\b(what\s+can\s+you\s+do|what\s+columns|list\s+columns|show\s+columns|columns\s+in\s+dataset)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(how\s+did\s+you\s+calculate|how\s+did\s+you\s+get|provenance|source\s+columns)\b",
                re.IGNORECASE,
            ),
        ]
        # Deterministic follow-up patterns
        self._follow_up_patterns = [
            re.compile(
                r"\b(same\s+but\s+for|add\s+|remove\s+|go\s+back|break\s+that\s+down\s+by|exclude\s+(?:the\s+)?outliers|remove\s+(?:the\s+)?outliers|keep\s+(?:the\s+)?outliers|restore\s+(?:the\s+)?outliers)\b",
                re.IGNORECASE,
            ),
            re.compile(r"^\s*(what\s+about|how\s+about)\b", re.IGNORECASE),
        ]

    def classify_code_first(
        self, message: str, has_pending_clarification: bool = False
    ) -> IntentClass | None:
        """Classify message intent deterministically using code-first rules.

        Returns IntentClass if classified, or None if ambiguous.
        """
        msg = message.strip()
        if not msg:
            return IntentClass.UNKNOWN

        # 1. Clarification
        if has_pending_clarification:
            return IntentClass.CLARIFICATION

        # An explicit ask to compute something outranks every keyword pattern
        # below, all of which match on incidental vocabulary.
        is_analytical = bool(_ANALYTICAL_SIGNAL.search(msg))

        # 2. Out of scope
        if not is_analytical:
            for pat in self._out_of_scope_patterns:
                if pat.search(msg):
                    return IntentClass.OUT_OF_SCOPE

        # 3. Chitchat / Greetings
        if not is_analytical:
            for pat in self._chitchat_patterns:
                if pat.search(msg):
                    return IntentClass.CHITCHAT

        # 4. Meta queries.
        # Provenance questions ("how did you calculate that average?") stay meta
        # even though they name an analytical word.
        for pat in self._meta_patterns:
            if pat.search(msg):
                if pat is self._meta_patterns[1] and is_analytical:
                    continue
                return IntentClass.META

        # 5. Deterministic follow-ups
        for pat in self._follow_up_patterns:
            if pat.search(msg):
                return IntentClass.FOLLOW_UP

        # Ambiguous -> LLM fallback
        return None
