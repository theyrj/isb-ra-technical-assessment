# Here, we are defining all paths and regex patterns for Task 1 (10-K Keyword & Synonym Search).
# We keep our synonym definitions in one central config file so they are easy to audit and refine
# during our loop-engineering iterations.

import re
from pathlib import Path

# Here, we use relative paths anchored to this file so the project works on any machine.

TASK1_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK1_DIR.parent / "RA_Technical Assessment"
TENK_DIR = DATA_DIR / "10K"
INTERMEDIATE_DIR = TASK1_DIR / "intermediate"
OUTPUT_DIR = TASK1_DIR / "output"

# ---- HIGH COMPETITION SYNONYM PATTERNS ----
#
# During our initial corpus scan of all 240 filings, we noticed that literal "high competition"
# appears 0 times in SEC 10-K legal language. Instead, filings consistently use phrases like
# "highly competitive", "increased competition", "competitive pressures", "intense competition",
# "significant competition", and "intensely competitive".
#
# We explicitly avoid generic words like "competitive prices", "remain competitive", or "our competitors"
# because those do not indicate high competitive intensity.

HIGH_COMPETITION_PATTERNS = [
    r"high(?:er)?\s+(?:level|levels|degree|degrees|intensity)\s+of\s+competition",
    r"(?:high|higher|intense|significant|substantial|fierce|stiff|strong|stronger|severe|vigorous|aggressive|increasing|increased|growing|greater|heightened|escalating|intensifying|considerable|keen|heavy|extreme|tough|hard|cut[-\s]?throat)\s+(?:competition|rivalry)",
    r"competitive\s+(?:pressure|pressures|intensity)",
    r"(?:highly|intensely|fiercely|extremely|heavily|strongly|increasingly|very)\s+competitive(?!\s+(?:pric|rate|salary|wage|bid|advantage|position|offer|cost|term))",
]

# ---- TECHNOLOGY COMPETITION SYNONYM PATTERNS ----
#
# Here, we capture variants of "technology competition" and "technological competitors" grounded
# in real 10-K phrasing (like "competition in technological innovation", "competitive technologies",
# "competing technologies", and "technological advances by existing competitors").
#
# We use strict word boundaries and explicit phrasing so we never falsely match "technological competencies",
# proper-noun company names like "Avago Technologies", or two separate list items like "competition and technological change".

TECH_COMPETITION_PATTERNS = [
    r"technolog(?:y|ical)[-\s]+(?:driven|based|oriented|focused|intensive)\s+(?:competition|competitors?|rivalry)",
    r"technolog(?:y|ical)\s+(?:competition|competitors?|competitiveness|rivalry)",
    r"technolog(?:y|ical)\s+and\s+\w+\s+(?:competition|competitors?)",
    r"tech\s+(?:competition|competitors?|rivalry)",
    r"competing\s+technolog(?:y|ies)",
    r"competitive\s+(?:process\s+)?technolog(?:y|ies)",
    r"competitive\s+technological(?:\s+(?:advances?|capabilities|changes?|developments?|innovations?|leadership|position))?",
    r"competition\s+(?:in|on|over|around|through)\s+technological(?:\s+(?:innovation|innovations|development|developments|advances?|advancement|leadership|features|performance))?",
    r"competition\s+(?:is\s+)?based\s+(?:primarily\s+|largely\s+|mainly\s+)?on\s+technological(?:\s+\w+)?",
    r"technolog(?:y|ical)\s+(?:advances?|innovations?|introductions?|developments?|breakthroughs?)\s+by\s+(?:our\s+|existing\s+|new\s+|current\s+|other\s+)?competitors?",
    r"technolog(?:y|ies)\s+developed\s+by\s+(?:our\s+|existing\s+|new\s+|current\s+|other\s+)?competitors?",
]


def _compile_combined_pattern(patterns):
    """
    Here, we are combining a list of regex patterns into one single compiled alternation regex.
    Doing one pass per category instead of looping over every synonym separately makes scanning
    across 684 MB of 10-K filings much faster and prevents double-counting overlapping matches.
    """

    joined = "|".join(patterns)
    return re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)


# We pre-compile both category regexes at module import time so worker processes reuse them.

HIGH_COMP_REGEX = _compile_combined_pattern(HIGH_COMPETITION_PATTERNS)
TECH_COMP_REGEX = _compile_combined_pattern(TECH_COMPETITION_PATTERNS)
