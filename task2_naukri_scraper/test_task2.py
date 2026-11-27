# Here, we are writing unit tests ("yes-answer" fixtures matching the assessment screenshot)
# and process-level pipeline tests (checkpointing, merging, duplicate qf[] audit, and schema checks)
# so we can verify every component of Task 2 offline with 100% precision.

import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from config import INTERMEDIATE_DIR, LINKS_CSV, OUTPUT_DIR, REQUIRED_COLUMNS
from fetcher import build_page_url
from parser import is_blocked_response, normalize_posting_date, parse_api_json, parse_html_cards, safe_slug
from run_task2 import (
    load_area_links,
    load_checkpoint,
    merge_area_csvs,
    save_checkpoint,
    save_duplicate_qf_audit,
    scrape_category,
    should_skip_category,
)


# Here, we recreate an exact HTML fixture matching the StepUpFind card shown in TechnicalAssessment.docx.

SAMPLE_DOCX_CARD_HTML = """
<div class="srp-jobtuple-wrapper">
  <div class="cust-job-tuple">
    <div class="row1"><a class="title" href="#">Telesales Role - Education Software</a></div>
    <div class="row2"><span class="comp-dtls-wrap"><a class="comp-name">StepUpFind</a></span></div>
    <div class="row3">
      <span class="expwdth">0-5 Yrs</span>
      <span class="sal-wrap"><span>Not disclosed</span></span>
      <span class="locWdth">Mumbai, Kolkata</span>
    </div>
    <div class="row4"><span class="job-desc">Should be command on English And Local Language</span></div>
    <div class="row5">
      <ul class="tags-gt">
        <li class="tag-li">Tele Sales</li>
        <li class="tag-li">Telesales</li>
        <li class="tag-li">Telecalling</li>
        <li class="tag-li">Calling</li>
      </ul>
    </div>
    <div class="row6"><span class="job-post-day">5 DAYS AGO</span></div>
  </div>
</div>
"""


class TestTask2UnitCases(unittest.TestCase):
    """Here, we test parsing, date normalization, URL pagination, and block detection."""

    def test_01_parse_exact_docx_screenshot_card(self):
        # We verify all 10 required fields extract cleanly from the exact StepUpFind card layout.
        rows = parse_html_cards(
            SAMPLE_DOCX_CARD_HTML,
            function_area="Sales Jobs",
            scrape_date="2026-11-27",
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["job_title"], "Telesales Role - Education Software")
        self.assertEqual(row["company"], "StepUpFind")
        self.assertEqual(row["experience"], "0-5 Yrs")
        self.assertEqual(row["salary"], "Not disclosed")
        self.assertEqual(row["location"], "Mumbai, Kolkata")
        self.assertEqual(row["description"], "Should be command on English And Local Language")
        self.assertEqual(row["tags_associated"], "Tele Sales | Telesales | Telecalling | Calling")
        self.assertEqual(row["function_area"], "Sales Jobs")
        self.assertEqual(row["posting_date"], "2026-11-22")
        self.assertEqual(row["scraping_date"], "2026-11-27")

    def test_02_missing_optional_fields_fallback(self):
        # We verify missing salary and tags do not crash and fall back cleanly.
        html = """
        <article class="jobTuple">
          <a class="title">Senior Accountant</a>
          <a class="subTitle">Acme FinCorp</a>
          <li class="experience"><span>3-6 Yrs</span></li>
          <li class="location"><span>Bengaluru</span></li>
          <div class="job-description">Handle GST &amp; statutory audit.</div>
          <div class="type"><span>Just Now</span></div>
        </article>
        """
        rows = parse_html_cards(html, function_area="Accounting Jobs", scrape_date="2026-11-27")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["salary"], "Not disclosed")
        self.assertEqual(rows[0]["tags_associated"], "")
        self.assertEqual(rows[0]["description"], "Handle GST & statutory audit.")
        self.assertEqual(rows[0]["posting_date"], "2026-11-27")

    def test_02b_walkin_date_not_captured_as_experience(self):
        # We verify Naukri walk-in date spans (class '... exp') never overwrite experience.
        html = """
        <div class="srp-jobtuple-wrapper">
          <div class="cust-job-tuple">
            <a class="title">Walk IN - Semi qualified CA</a>
            <a class="comp-name">Deloitte US-India Offices</a>
            <span class="walkDateWdth ni-job-tuple-icon-srp-date exp">28 Nov</span>
            <span class="locWdth">Gurugram</span>
          </div>
        </div>
        """
        rows = parse_html_cards(html, function_area="Accounting Jobs", scrape_date="2026-11-27")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["experience"], "Not specified")

    def test_03_parse_naukri_api_json_payload(self):
        # We verify our JSON mode handles Naukri's XHR jobDetails schema identically.
        payload = {
            "jobDetails": [
                {
                    "title": "Data Analyst",
                    "companyName": "InsightLabs",
                    "placeholders": [
                        {"type": "experience", "label": "2-4 Yrs"},
                        {"type": "salary", "label": "8-12 Lacs PA"},
                        {"type": "location", "label": "Hyderabad"},
                    ],
                    "jobDescription": "<p>Build <b>SQL</b> &amp; Python dashboards.</p>",
                    "tagsAndSkills": "SQL, Python, Tableau",
                    "footerPlaceholderLabel": "2 Days Ago",
                }
            ]
        }
        rows = parse_api_json(payload, function_area="Analytics Jobs", scrape_date="2026-11-27")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["job_title"], "Data Analyst")
        self.assertEqual(rows[0]["company"], "InsightLabs")
        self.assertEqual(rows[0]["salary"], "8-12 Lacs PA")
        self.assertEqual(rows[0]["description"], "Build SQL & Python dashboards.")
        self.assertEqual(rows[0]["tags_associated"], "SQL | Python | Tableau")
        self.assertEqual(rows[0]["posting_date"], "2026-11-25")

    def test_04_relative_posting_date_normalization(self):
        # We verify relative day, week, and start-date strings convert accurately.
        self.assertEqual(normalize_posting_date("5 DAYS AGO", "2026-11-27"), "2026-11-22")
        self.assertEqual(normalize_posting_date("Just Now", "2026-11-27"), "2026-11-27")
        self.assertEqual(normalize_posting_date("30+ Days Ago", "2026-11-27"), "2026-10-28")
        self.assertEqual(normalize_posting_date("1 week ago", "2026-11-27"), "2026-11-20")
        self.assertEqual(normalize_posting_date("3+ weeks ago", "2026-11-27"), "2026-11-06")
        self.assertEqual(normalize_posting_date("Starts in 1-3 months", "2026-11-27"), "Upcoming Start Date (Not Disclosed)")
        self.assertEqual(normalize_posting_date("Starts : 1st Dec' 26", "2026-11-27"), "Upcoming Start Date (Not Disclosed)")

    def test_05_pagination_url_builder(self):
        # We verify page 1 stays unchanged and page 2+ inserts '-N' before query params.
        base = "https://www.naukri.com/accounting-jobs?xt=catsrch&qf[]=1"
        self.assertEqual(build_page_url(base, 1), base)
        self.assertEqual(
            build_page_url(base, 2),
            "https://www.naukri.com/accounting-jobs-2?xt=catsrch&qf[]=1",
        )

    def test_06_block_detection_on_recaptcha_406(self):
        # We verify our scraper detects anti-bot walls cleanly rather than failing silently.
        self.assertTrue(is_blocked_response(406, '{"message":"recaptcha required"}'))
        self.assertTrue(is_blocked_response(200, "<html>Please verify you are human</html>"))
        self.assertFalse(is_blocked_response(200, SAMPLE_DOCX_CARD_HTML))


class TestTask2ProcessPipeline(unittest.TestCase):
    """Here, we verify input contract, checkpoint persistence, and final CSV schema integrity."""

    def test_process_01_input_links_and_duplicate_qf_audit(self):
        # We verify link_by_areas.csv has 45 unique slugs and flags duplicate qf[] IDs (10 and 81).
        df = load_area_links(LINKS_CSV)
        self.assertEqual(len(df), 45)
        self.assertEqual(df["slug"].nunique(), 45)
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = save_duplicate_qf_audit(df, Path(tmp))
            dups = pd.read_csv(audit_path)
            self.assertEqual(set(dups["qf_param"].astype(str)), {"10", "81"})
            self.assertEqual(len(dups), 4)

    def test_process_02_checkpoint_and_merge_schema(self):
        # We verify per-area CSVs + checkpoints merge cleanly into the exact 10-column schema.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            by_area = tmp_dir / "by_area"
            by_area.mkdir()
            ckpt = tmp_dir / "checkpoint.json"
            final_csv = tmp_dir / "output" / "task2_naukri_jobs.csv"
            enriched_csv = tmp_dir / "intermediate" / "task2_enriched.csv"

            rows_area1 = parse_html_cards(SAMPLE_DOCX_CARD_HTML, "Sales Jobs", "2026-11-27")
            pd.DataFrame(rows_area1, columns=REQUIRED_COLUMNS).to_csv(
                by_area / f"01_{safe_slug('Sales Jobs')}.csv", index=False
            )
            save_checkpoint({"01_sales_jobs": {"stop_reason": "end_of_pages", "rows_collected": 1}}, ckpt)

            loaded_ckpt = load_checkpoint(ckpt)
            self.assertEqual(loaded_ckpt["01_sales_jobs"]["stop_reason"], "end_of_pages")

            merged = merge_area_csvs(by_area, final_csv, enriched_csv)
            self.assertEqual(list(merged.columns), REQUIRED_COLUMNS)
            self.assertEqual(len(merged), 1)
            self.assertTrue(final_csv.exists())
            self.assertTrue(enriched_csv.exists())

    def test_process_03_resume_respects_higher_cap_and_appends(self):
        # We verify capped categories are skipped only when new_max_pages <= old_cap,
        # and resuming from start_page appends pages without overwriting earlier rows.
        with tempfile.TemporaryDirectory() as tmp:
            area_csv = Path(tmp) / "01_accounting.csv"
            p1_rows = parse_html_cards(SAMPLE_DOCX_CARD_HTML, "Accounting Jobs", "2026-11-27")
            pd.DataFrame(p1_rows * 2, columns=REQUIRED_COLUMNS).to_csv(area_csv, index=False)

            prev_ckpt = {"stop_reason": "completed_max_pages", "pages_scraped": 2, "max_pages_cap": 2}
            self.assertTrue(should_skip_category(prev_ckpt, area_csv, max_pages=2))
            self.assertFalse(should_skip_category(prev_ckpt, area_csv, max_pages=5))
            self.assertFalse(should_skip_category(prev_ckpt, area_csv, max_pages=0))

            class _FakeFetcher:
                def __init__(self):
                    self.visited = []

                def fetch_page(self, url):
                    self.visited.append(url)
                    return "ok", SAMPLE_DOCX_CARD_HTML.replace("StepUpFind", f"CompPage{len(self.visited)}")

            fake = _FakeFetcher()
            with patch("run_task2.polite_delay", return_value=None):
                existing = pd.read_csv(area_csv, dtype=str).fillna("").to_dict("records")
                pages, count, reason = scrape_category(
                    fetcher=fake,
                    area_name="Accounting Jobs",
                    base_url="https://www.naukri.com/accounting-jobs?xt=catsrch&qf[]=1",
                    out_csv=area_csv,
                    max_pages=5,
                    scrape_date="2026-11-27",
                    start_page=3,
                    existing_rows=existing,
                )

            self.assertEqual(pages, 5)
            self.assertEqual(count, 5)
            self.assertEqual(reason, "completed_max_pages")
            self.assertEqual(len(fake.visited), 3)
            self.assertTrue(all(f"-{p}?" in u for p, u in zip([3, 4, 5], fake.visited)))

    def test_process_04_dedup_removes_exact_dupes_and_preserves_variants(self):
        # We verify full-row dedup drops exact duplicates while keeping distinct experience variants.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            by_area = tmp_dir / "by_area"
            by_area.mkdir()
            final_csv = tmp_dir / "output" / "final.csv"
            enriched_csv = tmp_dir / "intermediate" / "enriched.csv"

            r1 = parse_html_cards(SAMPLE_DOCX_CARD_HTML, "IT Jobs", "2026-11-27")[0]
            r2 = dict(r1)  # exact duplicate
            r3 = dict(r1, experience="5-10 Yrs")  # legitimate experience variant
            pd.DataFrame([r1, r2, r3], columns=REQUIRED_COLUMNS).to_csv(by_area / "01_it.csv", index=False)

            merged = merge_area_csvs(by_area, final_csv, enriched_csv)
            self.assertEqual(len(merged), 2)
            self.assertEqual(set(merged["experience"]), {"0-5 Yrs", "5-10 Yrs"})

    def test_process_05_live_output_quality_audit(self):
        # We audit the generated live deliverable CSV for schema, duplicates, dates, and walk-in leaks.
        out_path = OUTPUT_DIR / "task2_naukri_jobs.csv"
        if not out_path.exists():
            self.skipTest("Live output CSV not yet generated.")

        df = pd.read_csv(out_path, dtype=str).fillna("")
        self.assertEqual(list(df.columns), REQUIRED_COLUMNS)
        self.assertEqual(int(df.duplicated().sum()), 0)
        self.assertEqual(df["function_area"].nunique(), 45)
        self.assertEqual(int((df["job_title"].str.strip() == "").sum()), 0)

        walkin_leaks = df["experience"].str.match(r"^\d{1,2}\s+[A-Z][a-z]{2}")
        self.assertEqual(int(walkin_leaks.sum()), 0)

        allowed_start = "Upcoming Start Date (Not Disclosed)"
        iso_ok = df["posting_date"].str.match(r"^\d{4}-\d{2}-\d{2}$")
        valid_date = iso_ok | (df["posting_date"] == allowed_start)
        self.assertTrue(bool(valid_date.all()), f"Unexpected posting_date values: {df.loc[~valid_date, 'posting_date'].unique()[:5]}")

        enriched_path = INTERMEDIATE_DIR / "task2_naukri_jobs_enriched.csv"
        if enriched_path.exists():
            enr = pd.read_csv(enriched_path, dtype=str).fillna("")
            self.assertFalse(bool(enr["estimated_posted_date"].str.contains("week", case=False).any()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
