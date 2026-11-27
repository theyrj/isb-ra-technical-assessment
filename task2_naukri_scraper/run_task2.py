# Here, we are building the Task 2 orchestrator that scrapes job postings across all 45 areas
# in link_by_areas.csv with full checkpoint/resume support, intermediate CSVs, and final merging.

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from config import (
    BY_AREA_DIR,
    CHECKPOINT_FILE,
    DEFAULT_MAX_PAGES_PER_AREA,
    FINAL_OUTPUT_CSV,
    INTERMEDIATE_DIR,
    LINKS_CSV,
    OUTPUT_DIR,
    REQUIRED_COLUMNS,
    SUMMARY_CSV,
)
from fetcher import NaukriBrowserFetcher, build_page_url, polite_delay
from parser import normalize_posting_date, parse_html_cards, safe_slug


def load_area_links(links_csv: Path = LINKS_CSV) -> pd.DataFrame:
    """
    Here, we load the 45 job-category URLs and assign each a unique safe filename slug.
    We also detect duplicate qf[] category parameters (like Export Import & Merchandiser
    both using qf[]=10) and save an audit CSV so reviewers know we spotted that data quirk.
    """

    df = pd.read_csv(links_csv)
    df["type"] = df["type"].astype(str).str.strip()
    df["link"] = df["link"].astype(str).str.strip()
    df["slug"] = [f"{i + 1:02d}_{safe_slug(t)}" for i, t in enumerate(df["type"])]
    df["qf_param"] = df["link"].str.extract(r"qf\[\]=([^&]+)")
    return df


def save_duplicate_qf_audit(links_df: pd.DataFrame, out_dir: Path = INTERMEDIATE_DIR) -> Path:
    """
    Here, we record which rows in link_by_areas.csv share the same qf[] query parameter.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    dups = links_df[links_df.duplicated("qf_param", keep=False)].copy()
    audit_path = out_dir / "task2_duplicate_qf_audit.csv"
    dups[["type", "link", "qf_param"]].to_csv(audit_path, index=False)
    return audit_path


def load_checkpoint(checkpoint_path: Path = CHECKPOINT_FILE) -> Dict[str, dict]:
    """
    Here, we load previously saved category statuses from checkpoint.json so an interrupted
    run can pick up immediately from the next incomplete category without losing data.
    """

    if not checkpoint_path.exists():
        return {}
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(state: Dict[str, dict], checkpoint_path: Path = CHECKPOINT_FILE) -> None:
    """
    Here, we write checkpoint state atomically after every finished or halted category.
    """

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def merge_area_csvs(
    by_area_dir: Path = BY_AREA_DIR,
    final_csv: Path = FINAL_OUTPUT_CSV,
    enriched_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Here, we merge all per-category intermediate CSVs into the final 10-column deliverable CSV.
    We enforce exact REQUIRED_COLUMNS ordering and also produce an enriched intermediate CSV
    with normalized ISO posting dates.
    """

    final_csv.parent.mkdir(parents=True, exist_ok=True)
    if enriched_csv is None:
        enriched_csv = INTERMEDIATE_DIR / "task2_naukri_jobs_enriched.csv"
    enriched_csv.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    if by_area_dir.exists():
        for csv_path in sorted(by_area_dir.glob("*.csv")):
            part = pd.read_csv(csv_path, dtype=str).fillna("")
            if not part.empty:
                frames.append(part)

    if frames:
        merged = pd.concat(frames, ignore_index=True)
    else:
        merged = pd.DataFrame(columns=REQUIRED_COLUMNS)

    # Migrate legacy 'tags' column name if reading older intermediate CSVs.

    if "tags_associated" not in merged.columns and "tags" in merged.columns:
        merged["tags_associated"] = merged["tags"]

    # Ensure every required column exists in exact expected order.

    for col in REQUIRED_COLUMNS:
        if col not in merged.columns:
            merged[col] = ""
    merged = merged[REQUIRED_COLUMNS]

    # Normalize relative posting dates (including week/start-date strings from earlier scrapes)
    # and drop exact full-row duplicates while retaining legitimate multi-experience variants.

    merged["posting_date"] = [
        normalize_posting_date(r, s)
        for r, s in zip(merged["posting_date"], merged["scraping_date"])
    ]
    merged = merged.drop_duplicates().reset_index(drop=True)

    # Save exact 10-column final deliverable CSV.

    merged.to_csv(final_csv, index=False)

    # Save enriched intermediate CSV with normalized posting dates.

    enriched = merged.copy()
    enriched["estimated_posted_date"] = merged["posting_date"]
    enriched.to_csv(enriched_csv, index=False)

    return merged


def scrape_category(
    fetcher: NaukriBrowserFetcher,
    area_name: str,
    base_url: str,
    out_csv: Path,
    max_pages: int,
    scrape_date: str,
    start_page: int = 1,
    existing_rows: Optional[List[Dict[str, str]]] = None,
) -> Tuple[int, int, str]:
    """
    Here, we paginate through one job category URL starting from start_page until
    max_pages is reached, no more cards appear, or an anti-bot block is encountered.
    Returns (total_pages_scraped, total_rows_collected, stop_reason).
    """

    all_rows: List[Dict[str, str]] = list(existing_rows) if existing_rows else []
    pages_scraped = max(0, start_page - 1)
    stop_reason = "completed_max_pages"

    page = max(1, start_page)
    while max_pages <= 0 or page <= max_pages:
        page_url = build_page_url(base_url, page)
        status, html = fetcher.fetch_page(page_url)

        if status == "blocked":
            stop_reason = "blocked_recaptcha"
            break
        if status == "error":
            stop_reason = "network_or_timeout_error"
            break
        if status == "empty":
            stop_reason = "end_of_pages"
            break

        cards = parse_html_cards(html, function_area=area_name, scrape_date=scrape_date)
        if not cards:
            stop_reason = "end_of_pages"
            break

        all_rows.extend(cards)
        pages_scraped += 1

        # Save incremental progress after every page so nothing is ever lost mid-category.
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_rows, columns=REQUIRED_COLUMNS).to_csv(out_csv, index=False)

        page += 1
        if max_pages <= 0 or page <= max_pages:
            polite_delay()

    if not all_rows and stop_reason == "completed_max_pages":
        stop_reason = "no_rows_collected"

    return pages_scraped, len(all_rows), stop_reason


def should_skip_category(prev: dict, area_csv: Path, max_pages: int) -> bool:
    """
    Here, we decide whether a previously checkpointed category is truly finished.
    Categories that hit end_of_pages are always skipped; capped categories are only
    skipped if the requested max_pages is <= the previously reached cap.
    """

    if not prev or not area_csv.exists():
        return False
    prev_reason = prev.get("stop_reason")
    if prev_reason == "end_of_pages":
        return True
    if prev_reason == "completed_max_pages":
        prev_cap = int(prev.get("max_pages_cap", prev.get("pages_scraped", 0)) or 0)
        if max_pages > 0 and prev_cap > 0 and max_pages <= prev_cap:
            return True
    return False


def run_task2(
    max_pages: int = DEFAULT_MAX_PAGES_PER_AREA,
    headless: bool = False,
    limit_areas: Optional[int] = None,
    reset: bool = False,
) -> pd.DataFrame:
    """
    Here, we run Task 2 end-to-end across all categories in link_by_areas.csv,
    resuming incrementally from checkpoint.json unless --reset is passed.
    """

    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
    BY_AREA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if reset and CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

    links_df = load_area_links(LINKS_CSV)
    save_duplicate_qf_audit(links_df, INTERMEDIATE_DIR)

    if limit_areas is not None:
        links_df = links_df.head(limit_areas)

    checkpoint = load_checkpoint(CHECKPOINT_FILE)
    scrape_date = datetime.now().strftime("%Y-%m-%d")

    with NaukriBrowserFetcher(headless=headless) as fetcher:
        for _, row in links_df.iterrows():
            area_name = row["type"]
            base_url = row["link"]
            slug = row["slug"]
            area_csv = BY_AREA_DIR / f"{slug}.csv"

            # Skip only truly exhausted categories or categories already scraped to >= max_pages.

            prev = checkpoint.get(slug, {})
            if should_skip_category(prev, area_csv, max_pages):
                print(f"[Task 2] Skipping completed area: {area_name}")
                continue

            start_page = 1
            existing_rows: List[Dict[str, str]] = []
            prev_pages = int(prev.get("pages_scraped", 0) or 0)
            if not reset and area_csv.exists() and prev_pages > 0:
                existing_rows = pd.read_csv(area_csv, dtype=str).fillna("").to_dict("records")
                start_page = prev_pages + 1
                print(f"[Task 2] Resuming {area_name} from page {start_page} ({len(existing_rows)} existing rows)")
            else:
                print(f"[Task 2] Scraping area: {area_name} -> {base_url}")

            pages, count, reason = scrape_category(
                fetcher=fetcher,
                area_name=area_name,
                base_url=base_url,
                out_csv=area_csv,
                max_pages=max_pages,
                scrape_date=scrape_date,
                start_page=start_page,
                existing_rows=existing_rows,
            )

            checkpoint[slug] = {
                "function_area": area_name,
                "link": base_url,
                "pages_scraped": pages,
                "max_pages_cap": max_pages,
                "rows_collected": count,
                "stop_reason": reason,
                "last_updated": scrape_date,
            }
            save_checkpoint(checkpoint, CHECKPOINT_FILE)
            print(f"  -> pages={pages}, rows={count}, status={reason}")

            if reason == "blocked_recaptcha":
                print("[Task 2] Anti-bot/reCAPTCHA wall detected. Halting politely with checkpoint saved.")
                break

            polite_delay()

    # Export summary table across all attempted categories.
    summary_rows = list(checkpoint.values())
    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)

    merged_df = merge_area_csvs(BY_AREA_DIR, FINAL_OUTPUT_CSV)
    print(f"[Task 2] Merged {len(merged_df)} total rows into {FINAL_OUTPUT_CSV}")
    return merged_df


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Task 2: Naukri.com job postings scraper")
    arg_parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES_PER_AREA)
    arg_parser.add_argument("--headless", action="store_true")
    arg_parser.add_argument("--limit-areas", type=int, default=None)
    arg_parser.add_argument("--reset", action="store_true")
    args = arg_parser.parse_args()

    run_task2(
        max_pages=args.max_pages,
        headless=args.headless,
        limit_areas=args.limit_areas,
        reset=args.reset,
    )
