# Here, we are building the keyword/synonym matcher and snippet auditor for Task 1.
# Every match is extracted along with its surrounding context so we can verify precision
# and catch any missed synonyms or false positives during loop engineering.

import re
from typing import Dict, List, Tuple

from config import HIGH_COMP_REGEX, TECH_COMP_REGEX

# Here, we define lightweight probe patterns used ONLY for our loop-engineering near-miss audit.
# These help us discover phrases around "competition" or "technolog*" that our main rules didn't catch yet.

_NEAR_MISS_ADJ_COMP_RE = re.compile(r"\b([a-z-]+)\s+(competition|competitive|rivalry)\b")
_NEAR_MISS_TECH_COMP_RE = re.compile(
    r"\b(?:technolog\w*(?:\s+\w+){0,3}\s+compet\w*|compet\w*(?:\s+\w+){0,3}\s+technolog\w*)\b"
)


def _collect_matches(
    pattern: re.Pattern,
    clean_text: str,
    year: str,
    filename: str,
    category: str,
    context_chars: int = 75,
) -> List[Dict[str, str]]:
    """
    Here, we are scanning clean_text with one compiled category regex and capturing every
    match alongside a short context snippet for auditability.
    """

    rows: List[Dict[str, str]] = []
    text_len = len(clean_text)

    for match in pattern.finditer(clean_text):
        start, end = match.span()
        ctx_start = max(0, start - context_chars)
        ctx_end = min(text_len, end + context_chars)
        snippet = clean_text[ctx_start:ctx_end].strip()

        rows.append({
            "year": year,
            "filename": filename,
            "category": category,
            "matched_phrase": match.group(0),
            "context_snippet": snippet,
        })

    return rows


def count_and_extract(
    clean_text: str,
    year: str,
    filename: str,
) -> Tuple[int, int, List[Dict[str, str]]]:
    """
    Here, we are counting both "high competition" and "technology competition" occurrences
    in a single cleaned 10-K filing, and returning both counts along with every matched snippet.
    """

    high_rows = _collect_matches(
        HIGH_COMP_REGEX, clean_text, year, filename, "high_competition"
    )
    tech_rows = _collect_matches(
        TECH_COMP_REGEX, clean_text, year, filename, "tech_competition"
    )

    all_snippets = high_rows + tech_rows
    return len(high_rows), len(tech_rows), all_snippets


def find_near_misses(clean_text: str) -> Tuple[List[str], List[str]]:
    """
    Here, we are collecting candidate phrases around competition/technology that did NOT match
    our main regexes. We use this during loop engineering to spot any valid synonyms we missed.
    """

    adj_misses: List[str] = []
    for m in _NEAR_MISS_ADJ_COMP_RE.finditer(clean_text):
        phrase = m.group(0)
        if not HIGH_COMP_REGEX.fullmatch(phrase):
            adj_misses.append(phrase)

    tech_misses: List[str] = []
    for m in _NEAR_MISS_TECH_COMP_RE.finditer(clean_text):
        phrase = m.group(0)
        if not TECH_COMP_REGEX.search(phrase):
            tech_misses.append(phrase)

    return adj_misses, tech_misses
