# ISB RA Technical Assessment — Submission Package

Modular, reproducible Python pipelines for all three tasks in `TechnicalAssessment.docx`, ordered by evaluation priority (**Task 3 > Task 2 > Task 1**). Every script uses relative paths anchored to the repository root, preserves raw inputs unmodified, fixes `RANDOM_STATE = 42` for reproducibility, and outputs exact assessment-specified CSV schemas alongside intermediate audit trails.

---

## Deliverables & Verified Results Summary

| Priority | Task | Final Deliverable (`output/`) | Rows × Cols | Verification & Key Metrics |
| :--- | :--- | :--- | :---: | :--- |
| **1 (Highest)** | **Task 3.1** — Industry Classification | [task3_1_classification.csv](task3_company_nlp/output/task3_1_classification.csv) | `19,965 × 2` | All **27** segments assigned (`0` nulls); **`43/64` (`67.19%`)** human-labeled stratified validation accuracy; `char_wb` subword fallback + `needs_review` flags for `23` zero-word rows. |
| **1 (Highest)** | **Task 3.2** — Unsupervised Clustering | [task3_2_clustering.csv](task3_company_nlp/output/task3_2_clustering.csv) | `19,965 × 2` | Strictly label-free (`0` industry leakage); **`k = 22`** chosen via Silhouette + Elbow Knee composite (`0`–`21` + `-1` noise for `23` zero-token rows); **7/7 tests pass**. |
| **2** | **Task 2** — Naukri.com Scraper | [task2_naukri_jobs.csv](task2_naukri_scraper/output/task2_naukri_jobs.csv) | `3,661 × 10` | All **45** category URLs (`34` at 5-page cap, `11` reached `end_of_pages`); `0` exact duplicates; relative day/week/start dates normalized; **12/12 tests pass**. |
| **3** | **Task 1** — SEC 10-K Keyword Search | [task1_10k_competition_counts.csv](task1_10k_keyword_search/output/task1_10k_competition_counts.csv) | `240 × 4` | All **240** filings (2010–2017, 684 MB); **1,023** high-competition + **95** tech-competition = **1,118** verified snippets; **19/19 tests pass**. |
| **All** | Cross-Task Output Contract | [test_outputs.py](test_outputs.py) | `4 / 4` CSVs | Exact column-schema compliance with `TechnicalAssessment.docx`, `0` placeholder null strings; **2/2 tests pass**. |

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph T3["Task 3: Company NLP (Highest Priority)"]
        D3["Company Descriptions.csv<br/>19,965 rows"] --> P3["preprocessing.py"]
        K3["Industry Segments Excel<br/>27 segments × 10 tags"] --> C31["task3_1_classification.py<br/>TF-IDF + Synonyms + Rocchio"]
        P3 --> C31 --> O31["output/task3_1_classification.csv"]
        P3 --> C32["task3_2_clustering.py<br/>SVD 150D + Spherical K-Means"]
        C32 --> O32["output/task3_2_clustering.csv"]
    end

    subgraph T2["Task 2: Naukri.com Scraper"]
        D2["link_by_areas.csv<br/>45 categories"] --> F2["fetcher.py + run_task2.py<br/>Visible Chrome + Checkpoint Resume"]
        F2 --> P2["parser.py<br/>DOM/JSON + Date & Walk-in Guards"]
        P2 --> O2["output/task2_naukri_jobs.csv"]
    end

    subgraph T1["Task 1: 10-K Keyword Search"]
        D1["10K HTML Filings<br/>240 files (2010-2017)"] --> X1["text_extractor.py + matcher.py<br/>Multiprocessing Regex Engine"]
        X1 --> O1["output/task1_10k_competition_counts.csv"]
    end
```

---

## Repository Structure

```text
isb/
├── README.md                                  # Formal submission summary & runbook
├── requirements.txt                           # Python dependencies
├── test_outputs.py                            # Cross-task deliverable schema & integrity checks
├── RA_Technical Assessment/                   # Source datasets (unmodified)
├── task1_10k_keyword_search/                  # Task 1 code, intermediate audits, output & README
├── task2_naukri_scraper/                      # Task 2 scraper, per-area checkpoints, output & README
└── task3_company_nlp/                         # Task 3 classifier, clustering, plots, output & README
```

---

## Methodological Notes & Known Data Limitations

* **Task 3.1 (Zero-Shot Classification):** Augments the 10-keyword segment definitions with balanced general-domain synonyms and conservative Rocchio feedback (`rocchio_weight=0.25`, `min_margin=0.005`), avoiding any company-specific rules. Borderline predictions and `23` name-only zero-word rows (`char_ngram_fallback`) are transparently flagged in [task3_1_classification_detailed.csv](task3_company_nlp/intermediate/task3_1_classification_detailed.csv). Note `113` duplicate `company_name` strings come directly from the source dataset.
* **Task 3.2 (Optimal $k=22$ Selection):** Balances Elbow Knee distance (`40%`) and Silhouette separation (`60%`) across $k \in [6, 40]$. Cluster `15` (`2,450` rows, `12.27%`) represents broad horizontal SaaS/business platforms, and `cluster_label = -1` isolates `23` zero-token rows so empty vectors do not distort centroids.
* **Task 2 (Search-Card Scope):** Runs visible Chrome with polite delays and never bypasses CAPTCHAs. Matching the assessment screenshot (`media/image3.png`), search cards provide ~90-character snippets and omit salary (`Not disclosed`) on `68.5%` of cards; `33` cross-category overlaps reflect duplicate `qf[]` IDs (`10`, `81`) in `link_by_areas.csv`.
* **Task 1 (10-K Stub Filing):** `2010/4962.html` is a ~17 KB raw stub filing, accounting for its zero match count alongside 24 other filings with no competition disclosures.

---

## How to Run & Verify

```bash
# 1. Verify all 4 final deliverables directly (schema + integrity)
python3 test_outputs.py

# 2. Task 3 (Classification + Clustering) — pipeline & tests
cd task3_company_nlp && python3 run_task3.py && python3 test_task3.py

# 3. Task 2 (Naukri Scraper) — offline unit, resume, dedup & live-output tests
cd ../task2_naukri_scraper && python3 test_task2.py
# (Optional live resume scrape in visible Chrome: python3 run_task2.py --max-pages 5)

# 4. Task 1 (SEC 10-K Search) — pipeline & tests
cd ../task1_10k_keyword_search && python3 run_task1.py && python3 test_task1.py
```
