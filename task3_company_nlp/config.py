# Here, we are defining all the configuration constants and file paths that every module in Task 3 will use.
# We keep them in one place so if paths change, we only update this single file.

from pathlib import Path

# Here, we use relative paths anchored to this file so Task 3 runs cleanly on any machine.

TASK3_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK3_DIR.parent / "RA_Technical Assessment"
COMPANY_CSV = DATA_DIR / "Company Descriptions.csv"
INDUSTRY_XLSX = DATA_DIR / "Industry Segments - Top 10 Keywords.xlsx"
INTERMEDIATE_DIR = TASK3_DIR / "intermediate"
OUTPUT_DIR = TASK3_DIR / "output"

# Here, we are creating a custom stopword list of corporate boilerplate words.
# We noticed that words like "company", "provides", "founded", "headquartered" etc.
# appear across almost every description regardless of industry, so they add noise
# without helping us distinguish one industry from another.
# We will combine these with sklearn's built-in English stopwords later.

CORPORATE_BOILERPLATE_WORDS = {
    "company", "companies", "inc", "incorporated", "llc", "ltd", "limited",
    "corp", "corporation", "co", "founded", "headquartered", "located",
    "based", "operates", "operating", "subsidiary", "acquired", "offers",
    "offer", "offering", "provides", "provide", "providing", "provider",
    "develops", "develop", "developing", "focused", "focuses", "focus",
    "specializes", "leading", "world", "global", "united", "states",
    "california", "new", "york", "san", "francisco", "london", "usa",
    "year", "years", "million", "customers", "clients", "users", "people",
    "help", "helps", "helping", "make", "making", "enables", "enable",
    "enabling", "allows", "allow", "used", "using", "use", "way", "well",
    "also", "including", "various", "range", "wide", "across", "within",
}

# We are using a fixed random seed so that every time we run this code, we get the exact same results.
# This makes our work reproducible.

RANDOM_STATE = 42
