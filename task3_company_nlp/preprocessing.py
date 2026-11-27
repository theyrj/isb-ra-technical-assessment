# Here, we are building all the data loading and text cleaning functions that both Task 3.1 and 3.2 will share.
# We keep preprocessing in its own module so the classification and clustering scripts stay clean.

import re
from typing import Tuple

import pandas as pd

from config import COMPANY_CSV, INDUSTRY_XLSX

# Here, we are pre-compiling our regex patterns for text cleaning.
# Pre-compiling makes them faster since Python doesn't have to re-parse the pattern every time.

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s]+")
_MULTISPACE_RE = re.compile(r"\s+")

# Here, we are fixing a known typo we found in the Industry Segments Excel file.
# The keyword "energyelectricity" under "Renewable energy" is actually two words
# stuck together without a space, so we split it.

_KNOWN_TAG_FIXES = {
    "energyelectricity": "energy electricity",
}


def clean_text(text: str) -> str:
    """
    Here, we are taking any raw text string and cleaning it step by step:
    1. We convert everything to lowercase so "Software" and "software" are treated the same.
    2. We remove URLs and email addresses since they don't help with classification.
    3. We fix known typos from the Excel keyword file.
    4. We strip out all punctuation and special characters, keeping only letters, numbers, and spaces.
    5. We collapse multiple spaces into one and trim the edges.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # We are removing URLs because they add noise without meaningful keywords.

    text = _URL_RE.sub(" ", text)

    # We are removing email addresses for the same reason.

    text = _EMAIL_RE.sub(" ", text)

    # We are fixing any known typos from the industry keywords file.

    for bad, good in _KNOWN_TAG_FIXES.items():
        text = text.replace(bad, good)

    # We are removing all punctuation and special characters.

    text = _NON_ALPHA_RE.sub(" ", text)

    # We are collapsing multiple spaces into a single space and trimming whitespace from both ends.

    text = _MULTISPACE_RE.sub(" ", text).strip()

    return text


def load_companies() -> pd.DataFrame:
    """
    Here, we are loading the Company Descriptions CSV file (19,965 rows).

    One important thing we noticed: 728 companies have a missing (null) long description.
    But every company has a short description. So we combine both descriptions together.

    We also repeat the short description twice in the combined text. We do this because
    the short description is a very crisp summary of what the company does, and it
    deserves extra weight so the TF-IDF vectorizer pays more attention to those core keywords.

    This way, even companies with no long description still have meaningful text to work with.
    """

    df = pd.read_csv(COMPANY_CSV)

    short_desc = df["company_short_description"].fillna("").astype(str).str.strip()
    long_desc = df["company_description"].fillna("").astype(str).str.strip()

    # We are combining: short_desc + short_desc + long_desc.
    # The short description appears twice to give its core keywords extra weight.
    # For the 728 companies with no long description, this still gives us meaningful text.

    combined_raw = (short_desc + " " + short_desc + " " + long_desc).str.strip()

    # We are applying our clean_text function to every combined description.

    df["clean_text"] = combined_raw.apply(clean_text)

    # We are adding a flag column so we can later check how well companies with
    # only short descriptions were classified compared to those with full descriptions.

    df["has_long_description"] = long_desc != ""

    return df


def load_industry_segments() -> pd.DataFrame:
    """
    Here, we are loading the 27 industry segments and their top-10 keyword tags
    from the Excel file.

    For each industry, we build a "profile string" that contains the industry name
    (repeated twice for strong signal) plus all 10 cleaned keyword tags.

    We repeat the industry name because it carries important meaning — for example,
    "Food and beverage" as a name directly tells us what the industry is about,
    and we want that signal to be strong alongside the 10 generic keywords.
    """

    df = pd.read_excel(INDUSTRY_XLSX)

    # We are stripping any extra whitespace from column names, just to be safe.

    df.columns = [c.strip() for c in df.columns]

    def _build_profile(row: pd.Series) -> str:
        """We are building a single text profile for one industry by combining its name and tags."""

        name = clean_text(str(row["Industry segment"]))
        tags = clean_text(str(row["Tags"]))

        # We repeat the segment name twice so it has stronger weight in TF-IDF alongside the 10 tags.

        return f"{name} {name} {tags}".strip()

    # We are applying the profile builder to every row (all 27 industries).

    df["clean_profile"] = df.apply(_build_profile, axis=1)

    return df


def prepare_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Here, we are loading and preprocessing both datasets in one call.
    This is a convenience function so other scripts can just call prepare_datasets()
    and get both DataFrames ready to use.
    """

    return load_companies(), load_industry_segments()
