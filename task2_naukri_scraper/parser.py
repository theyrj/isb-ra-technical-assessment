# Here, we are building the HTML/JSON parser and data-normalization utilities for Task 2.
# We keep parsing completely separate from browser fetching so we can unit-test every
# extraction rule offline without hitting live rate limits.

from datetime import datetime, timedelta
import re
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup

_DAYS_AGO_RE = re.compile(r"(\d+)\+?\s*day", re.IGNORECASE)
_WEEKS_AGO_RE = re.compile(r"(\d+)\+?\s*week", re.IGNORECASE)
_MONTHS_AGO_RE = re.compile(r"(\d+)\+?\s*month.*\bago\b", re.IGNORECASE)
_HOURS_AGO_RE = re.compile(r"(\d+)\s*hour", re.IGNORECASE)
_STARTS_RE = re.compile(r"^starts\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_WALKIN_DATE_RE = re.compile(r"^\d{1,2}\s+[A-Za-z]{3}(?:\s*-\s*\d{1,2}\s+[A-Za-z]{3})?$")


def clean_field(value: Optional[str], default: str = "") -> str:
    """
    Here, we are cleaning a scraped string by collapsing newlines/tabs into single spaces
    and returning a clean fallback default if the field was missing on the job card.
    """

    if value is None:
        return default
    cleaned = _WHITESPACE_RE.sub(" ", str(value)).strip()
    return cleaned if cleaned else default


def safe_slug(text: str) -> str:
    """
    Here, we are turning a category name like 'Accounting Jobs' into a safe filename slug
    like 'accounting_jobs' so each of the 45 links gets its own clean intermediate CSV.
    """

    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "category"


def is_blocked_response(status_code: Optional[int], body_text: str) -> bool:
    """
    Here, we check if a server response or rendered page is an anti-bot / CAPTCHA gate.
    If detected, our scraper halts cleanly and preserves already-scraped checkpoints.
    """

    if status_code in (403, 406, 429):
        return True

    lowered = (body_text or "").lower()

    # Here, we remove <script> and <style> blocks before scanning for block markers.
    # Without this step, CSS rules such as ".grecaptcha-badge" would make every healthy
    # Naukri page look like a CAPTCHA wall (a false positive we caught during live testing).

    lowered = re.sub(r"<script\b.*?</script>", " ", lowered, flags=re.DOTALL)
    lowered = re.sub(r"<style\b.*?</style>", " ", lowered, flags=re.DOTALL)

    # Here, we only treat unambiguous, visible anti-bot messages as a block.
    # Generic words like "captcha" or "cloudflare" are too common in page assets to trust alone.

    strong_markers = (
        "verify you are human",
        "are you a robot",
        "unusual traffic",
        "access denied",
        "request blocked",
        "captcha required",
    )
    return any(marker in lowered for marker in strong_markers)


def normalize_posting_date(raw_date: str, scrape_date: str) -> str:
    """
    Here, we convert relative Naukri labels like '5 DAYS AGO' or 'Just Now' into an
    approximate ISO date (YYYY-MM-DD) for intermediate analytics, while preserving the
    original label in the main 'posting_date' column.
    """

    raw = clean_field(raw_date)
    if not raw:
        return ""

    try:
        base_dt = datetime.strptime(scrape_date, "%Y-%m-%d")
    except ValueError:
        base_dt = datetime.now()

    lowered = raw.lower()
    if _STARTS_RE.match(lowered):
        return "Upcoming Start Date (Not Disclosed)"

    if "just now" in lowered or "today" in lowered or "few hours" in lowered or _HOURS_AGO_RE.search(lowered):
        return base_dt.strftime("%Y-%m-%d")

    days_match = _DAYS_AGO_RE.search(lowered)
    if days_match:
        days = int(days_match.group(1))
        return (base_dt - timedelta(days=days)).strftime("%Y-%m-%d")

    weeks_match = _WEEKS_AGO_RE.search(lowered)
    if weeks_match:
        weeks = int(weeks_match.group(1))
        return (base_dt - timedelta(days=7 * weeks)).strftime("%Y-%m-%d")

    months_match = _MONTHS_AGO_RE.search(lowered)
    if months_match:
        months = int(months_match.group(1))
        return (base_dt - timedelta(days=30 * months)).strftime("%Y-%m-%d")

    return raw


def _extract_text_first(card, selectors: List[str], default: str = "") -> str:
    """
    Here, we try a prioritized list of CSS selectors on a job card and return the first
    non-empty text match. Using fallback selectors makes the parser resilient to minor UI updates.
    """

    for sel in selectors:
        el = card.select_one(sel)
        if el:
            txt = clean_field(el.get_text(" ", strip=True))
            if txt:
                return txt
    return default


def parse_html_cards(
    html: str,
    function_area: str,
    scrape_date: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Here, we are parsing rendered Naukri search-results HTML into normalized 10-column job dicts.
    We support both Naukri's modern Next.js card markup (srp-jobtuple-wrapper / cust-job-tuple)
    and classic markup (article.jobTuple), matching every field seen in the assessment screenshot.
    """

    if not html:
        return []

    if scrape_date is None:
        scrape_date = datetime.now().strftime("%Y-%m-%d")

    soup = BeautifulSoup(html, "html.parser")

    # We try outer wrappers first and fall back only if absent, preventing double-counting nested divs.

    cards = soup.select("div.srp-jobtuple-wrapper")
    if not cards:
        cards = soup.select("div.cust-job-tuple")
    if not cards:
        cards = soup.select("article.jobTuple")
    rows: List[Dict[str, str]] = []

    for card in cards:
        job_title = _extract_text_first(card, ["a.title", "a[class*='title']", "h2 a"])
        company = _extract_text_first(card, ["a.comp-name", "a.subTitle", "span.comp-name"])

        # We intentionally avoid wildcard span[class*='exp'] because Naukri walk-in cards
        # use class 'ni-job-tuple-icon-srp-date exp' on walkDateWdth, which puts dates into experience.

        experience = _extract_text_first(card, ["span.expwdth", "li.experience span"], default="Not specified")
        if _WALKIN_DATE_RE.match(experience):
            experience = "Not specified"
        salary = _extract_text_first(card, ["span.sal-wrap span", "li.salary span", "span[class*='sal']"], default="Not disclosed")
        location = _extract_text_first(card, ["span.locWdth", "li.location span", "span[class*='loc']"], default="Not specified")
        description = _extract_text_first(card, ["span.job-desc", "div.job-description", "div[class*='job-desc']"])
        raw_posting_date = _extract_text_first(card, ["span.job-post-day", "div.type span", "span[class*='post-day']"])
        posting_date = normalize_posting_date(raw_posting_date, scrape_date)

        # We collect all skill/category tags and join them cleanly with ' | ' so commas inside tags never break CSV columns.

        tag_elements = card.select("ul.tags-gt li, ul.tags li, li.tag-li")
        tags_list = [clean_field(t.get_text(" ", strip=True)) for t in tag_elements]
        tags = " | ".join([t for t in tags_list if t])

        # We skip empty wrapper divs that don't actually contain a job title.

        if not job_title:
            continue

        rows.append({
            "job_title": job_title,
            "company": company,
            "experience": experience,
            "salary": salary,
            "location": location,
            "description": description,
            "tags_associated": tags,
            "function_area": clean_field(function_area),
            "posting_date": posting_date,
            "scraping_date": scrape_date,
        })

    return rows


def parse_api_json(
    payload: Dict[str, Any],
    function_area: str,
    scrape_date: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Here, we are parsing Naukri's XHR JSON payload ('jobDetails' list) into the exact same
    10-column schema. If the browser intercepts the network JSON directly, this is even cleaner
    and less brittle than CSS scraping.
    """

    if not isinstance(payload, dict):
        return []

    if scrape_date is None:
        scrape_date = datetime.now().strftime("%Y-%m-%d")

    jobs = payload.get("jobDetails") or []
    rows: List[Dict[str, str]] = []

    for job in jobs:
        if not isinstance(job, dict):
            continue

        # In Naukri's API JSON, experience, salary, and location live inside a 'placeholders' list.

        placeholder_map = {
            p.get("type"): p.get("label", "")
            for p in (job.get("placeholders") or [])
            if isinstance(p, dict)
        }

        job_title = clean_field(job.get("title"))
        if not job_title:
            continue

        # Raw jobDescription in JSON often contains HTML snippets, so we strip tags safely.

        raw_desc = job.get("jobDescription") or ""
        desc_text = clean_field(BeautifulSoup(str(raw_desc), "html.parser").get_text(" ", strip=True))

        # tagsAndSkills can come as a comma-separated string or list.

        raw_tags = job.get("tagsAndSkills") or ""
        if isinstance(raw_tags, list):
            tags = " | ".join([clean_field(t) for t in raw_tags if clean_field(t)])
        else:
            tags = " | ".join([clean_field(t) for t in str(raw_tags).split(",") if clean_field(t)])

        rows.append({
            "job_title": job_title,
            "company": clean_field(job.get("companyName")),
            "experience": clean_field(placeholder_map.get("experience"), default="Not specified"),
            "salary": clean_field(placeholder_map.get("salary"), default="Not disclosed"),
            "location": clean_field(placeholder_map.get("location"), default="Not specified"),
            "description": desc_text,
            "tags_associated": tags,
            "function_area": clean_field(function_area),
            "posting_date": normalize_posting_date(clean_field(job.get("footerPlaceholderLabel")), scrape_date),
            "scraping_date": scrape_date,
        })

    return rows
