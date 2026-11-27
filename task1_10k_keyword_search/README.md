# Task 1 — 10-K Keyword & Synonym Search

Counts occurrences of **"high competition"** (and synonyms) and **"technology competition"** (and synonyms/variants) across **240** SEC Form 10-K HTML filings (`2010`–`2017`, 30 companies/year, **684 MB total**).

---

## Architecture & Processing Flow

```mermaid
flowchart TD
    A["10K Dataset<br/>240 HTML files (2010-2017)<br/>684 MB total"] --> B["discover_10k_files()<br/>Sort largest-first for load balance"]
    B --> C["ProcessPoolExecutor<br/>(Parallel workers across CPU cores)"]

    subgraph Worker["Per-File Worker Pipeline"]
        D["text_extractor.py<br/>Strip script/style/comments &lt;tags&gt;<br/>html.unescape() + whitespace norm"] --> E["matcher.py<br/>Single-pass compiled regex<br/>(HIGH_COMP_REGEX &amp; TECH_COMP_REGEX)"]
        E --> F["Extract Counts + Context Snippets<br/>+ Near-Miss Telemetry"]
    end

    C --> Worker
    Worker --> G["Sort deterministically by (year, filename)"]
    G --> H{"_verify_snippet_invariant()<br/>count == len(snippets)?"}
    H -->|Pass| I["Save Outputs &amp; Audits"]
    H -->|Fail| J["Raise AssertionError"]

    I --> K["output/task1_10k_competition_counts.csv<br/>(240 rows: year, filename, high, tech)"]
    I --> L["intermediate/task1_matched_snippets.csv<br/>intermediate/task1_phrase_summary.csv<br/>intermediate/task1_yearly_summary.csv<br/>intermediate/task1_near_misses_audit.csv"]
```

---

## Loop Engineering Workflow (How We Refined Accuracy)

```mermaid
flowchart LR
    R1["1. Run Pipeline<br/>on all 240 filings"] --> R2["2. Inspect Audits<br/>matched_snippets.csv &amp;<br/>near_misses_audit.csv"]
    R2 --> R3["3. Spot Gaps &amp; Traps<br/>e.g. 'Avago Technologies' (exclude)<br/>'technological and pricing competition' (add)"]
    R3 --> R4["4. Update config.py +<br/>Lock Regression Test in test_task1.py"]
    R4 --> R1
```

### Key Findings from Loop Engineering on Real 10-K Data
1. **Literal `"high competition"` appears 0 times** across all 240 filings; SEC filings consistently use `highly competitive`, `increased competition`, `competitive pressures`, `intense competition`, `significant competition`, `increasing competition`, and `intensely competitive`.
2. **Real 10-K tech competition phrases discovered:** `competition in technological innovation`, `competitive technologies`, `competing technologies`, `technological advances by existing competitors`, `competition is based primarily on technological performance`, `technology introductions by competitors`, and `technological and pricing competition`.
3. **False positives excluded:** `technological competencies`, `competition and technological [change]`, `increasingly competitive prices` (caught in `2010–2016/4904.html`), generic `competitive prices` / `our competitors`, and competitor proper names (`Avago Technologies`, `Ainsworth Game Technology`, `Agilent Technologies`).
4. **Short filing note (`2010/4962.html`):** This file is only `16,986` bytes (`2,311` clean characters) — a short stub filing in the raw dataset, so its `0` count reflects the filing itself rather than a parser miss.

---

## Module Overview

| File | Responsibility |
| :--- | :--- |
| [config.py](config.py) | Paths and pre-compiled single-alternation synonym regexes |
| [text_extractor.py](text_extractor.py) | Fast non-backtracking HTML sanitization, entity unescaping, whitespace normalization |
| [matcher.py](matcher.py) | Non-overlapping match counting, context snippet extraction, near-miss probe |
| [run_task1.py](run_task1.py) | Largest-first multiprocessing runner, invariant verification, CSV exports |
| [test_task1.py](test_task1.py) | 13 unit tests ("yes-answer" + false-positive guards) + 6 process & live-output integrity tests |

---

## How to Run & Verify

```bash
cd task1_10k_keyword_search

# 1. Run full pipeline across all 240 filings (~13 seconds)
python3 run_task1.py

# 2. Run all unit & process verification tests
python3 test_task1.py
```

---

## Outputs

* **Final deliverable:** [task1_10k_competition_counts.csv](output/task1_10k_competition_counts.csv) (`year, filename, high_competition_count, tech_competition_count`)
* **Intermediates:**
  * [task1_matched_snippets.csv](intermediate/task1_matched_snippets.csv) — Every matched phrase + surrounding context
  * [task1_phrase_summary.csv](intermediate/task1_phrase_summary.csv) — Total count per matched synonym phrase
  * [task1_yearly_summary.csv](intermediate/task1_yearly_summary.csv) — Year-by-year totals & averages (2010–2017)
  * [task1_near_misses_audit.csv](intermediate/task1_near_misses_audit.csv) — Unmatched nearby phrases for loop auditing
