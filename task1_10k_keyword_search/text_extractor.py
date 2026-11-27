# Here, we are building the HTML-to-clean-text extractor for Task 1.
# SEC 10-K filings can be up to 20 MB each, so we use fast pre-compiled regexes
# instead of slow pure-Python DOM parsers, while being careful to avoid catastrophic backtracking.

import html as html_lib
from pathlib import Path
import re

# Here, we pre-compile separate patterns for <script> and <style> blocks.
# Notice we keep them separate instead of using a backreference like <(script|style)...>.*?</\1>,
# because backreferences across multi-megabyte HTML files can slow regex matching down dramatically.

_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_STYLE_RE = re.compile(r"<style\b[^>]*>.*?</style>", re.IGNORECASE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_MULTISPACE_RE = re.compile(r"\s+")


def extract_clean_text(raw_html: str) -> str:
    """
    Here, we are taking a raw 10-K HTML string and turning it into clean, normalized lowercase text:
      1. We strip <script>, <style>, and HTML comments (only running those regexes if present).
      2. We replace every HTML tag with a space so adjacent inline tags like <b>highly</b><span>competitive</span>
         never get glued together into one broken word.
      3. We decode HTML entities like &nbsp; and &#160;.
      4. We replace non-breaking / zero-width spaces and collapse all newlines/tabs into single spaces.
    """

    if not raw_html:
        return ""

    text = raw_html

    # We check quickly with substring search before running block-removal regexes to save time on clean files.

    lower_probe = text.lower()
    if "<script" in lower_probe:
        text = _SCRIPT_RE.sub(" ", text)
    if "<style" in lower_probe:
        text = _STYLE_RE.sub(" ", text)
    if "<!--" in text:
        text = _COMMENT_RE.sub(" ", text)

    # We replace HTML tags with a space and unescape HTML entities like &nbsp; and &amp;.

    text = _TAG_RE.sub(" ", text)
    text = html_lib.unescape(text)

    # We normalize special whitespace characters (non-breaking space, zero-width space) and collapse spacing.

    text = text.replace("\xa0", " ").replace("\u200b", " ")
    text = _MULTISPACE_RE.sub(" ", text).strip().lower()

    return text


def read_and_clean_file(file_path: Path) -> str:
    """
    Here, we are reading a single 10-K HTML file from disk (ignoring rare encoding glitches)
    and returning its cleaned lowercase text.
    """

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_html = f.read()

    return extract_clean_text(raw_html)
