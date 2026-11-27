# Here, we are defining all paths, required output columns, and polite scraping settings for Task 2.
# Keeping configuration centralized ensures every module stays clean and easy to tune or explain.

from pathlib import Path

# Here, we use relative paths anchored to this file so the scraper runs cleanly on any machine.

TASK2_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK2_DIR.parent / "RA_Technical Assessment"
LINKS_CSV = DATA_DIR / "link_by_areas.csv"
INTERMEDIATE_DIR = TASK2_DIR / "intermediate"
BY_AREA_DIR = INTERMEDIATE_DIR / "by_area"
CHECKPOINT_FILE = INTERMEDIATE_DIR / "checkpoint.json"
SUMMARY_CSV = INTERMEDIATE_DIR / "task2_scrape_summary.csv"
OUTPUT_DIR = TASK2_DIR / "output"
FINAL_OUTPUT_CSV = OUTPUT_DIR / "task2_naukri_jobs.csv"

# Here, we define the exact 10 output columns requested in TechnicalAssessment.docx.

REQUIRED_COLUMNS = [
    "job_title",
    "company",
    "experience",
    "salary",
    "location",
    "description",
    "tags_associated",
    "function_area",
    "posting_date",
    "scraping_date",
]

# Here, we define polite rate-limiting defaults so we never hammer the target server.

MIN_DELAY_SECONDS = 2.5
MAX_DELAY_SECONDS = 5.0
PAGE_LOAD_TIMEOUT_SECONDS = 20
DEFAULT_MAX_PAGES_PER_AREA = 10

# Here, we list keywords/phrases that tell us the site returned an anti-bot or CAPTCHA wall.
# When any of these appear, we stop politely and save progress instead of trying to bypass them.

BLOCK_INDICATORS = (
    "recaptcha required",
    "g-recaptcha",
    "verify you are human",
    "access denied",
    "cloudflare",
    "captcha",
)
