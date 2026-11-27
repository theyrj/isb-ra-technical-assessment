# Here, we are building the main Task 1 runner that processes all 240 10-K filings.
# We support both parallel execution (for speed on 684 MB of HTML) and sequential execution
# (so our process tests can verify both paths give identical results).

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import pandas as pd

from config import INTERMEDIATE_DIR, OUTPUT_DIR, TENK_DIR
from matcher import count_and_extract, find_near_misses
from text_extractor import read_and_clean_file


def discover_10k_files(tenk_dir: Path = TENK_DIR) -> List[Tuple[str, str, Path, int]]:
    """
    Here, we are scanning the 10K directory to collect all (year, filename, path, size_bytes).
    We sort largest files first when dispatching to worker processes so huge 20 MB filings
    start early and don't leave one core lagging behind at the end.
    """

    records: List[Tuple[str, str, Path, int]] = []
    for year_dir in sorted(tenk_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        year = year_dir.name
        for file_path in sorted(year_dir.glob("*.html")):
            records.append((year, file_path.name, file_path, file_path.stat().st_size))

    # Largest-first ordering improves multiprocessing load balance across 240 uneven files.

    records.sort(key=lambda item: item[3], reverse=True)
    return records


def _process_single_file(item: Tuple[str, str, Path, int]) -> Dict:
    """
    Here, we are processing one 10-K file: extracting clean text, counting both categories,
    and collecting near-miss telemetry for our loop-engineering audit.
    """

    year, filename, file_path, _ = item
    clean_text = read_and_clean_file(file_path)
    high_count, tech_count, snippets = count_and_extract(clean_text, year, filename)
    adj_misses, tech_misses = find_near_misses(clean_text)

    return {
        "year": year,
        "filename": filename,
        "high_competition_count": high_count,
        "tech_competition_count": tech_count,
        "snippets": snippets,
        "adj_misses": adj_misses,
        "tech_misses": tech_misses,
        "char_len": len(clean_text),
    }


def process_files(
    records: List[Tuple[str, str, Path, int]],
    parallel: bool = True,
    max_workers: int = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Counter, Counter]:
    """
    Here, we are running _process_single_file across a list of 10-K file records,
    either across multiple CPU processes or sequentially in one process.
    We always sort the final DataFrame by (year, filename) ascending so output order is deterministic.
    """

    if max_workers is None:
        max_workers = min(8, os.cpu_count() or 4)

    if parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_process_single_file, records, chunksize=4))
    else:
        results = [_process_single_file(item) for item in records]

    count_rows = []
    all_snippets = []
    adj_miss_counter: Counter = Counter()
    tech_miss_counter: Counter = Counter()

    for res in results:
        count_rows.append({
            "year": res["year"],
            "filename": res["filename"],
            "high_competition_count": res["high_competition_count"],
            "tech_competition_count": res["tech_competition_count"],
        })
        all_snippets.extend(res["snippets"])
        adj_miss_counter.update(res["adj_misses"])
        tech_miss_counter.update(res["tech_misses"])

    counts_df = (
        pd.DataFrame(count_rows)
        .sort_values(["year", "filename"])
        .reset_index(drop=True)
    )
    snippets_df = (
        pd.DataFrame(
            all_snippets,
            columns=["year", "filename", "category", "matched_phrase", "context_snippet"],
        )
        .sort_values(["year", "filename", "category"])
        .reset_index(drop=True)
    )

    return counts_df, snippets_df, adj_miss_counter, tech_miss_counter


def run_task1(parallel: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Here, we are running the entire Task 1 pipeline end-to-end and saving:
      - Final output CSV (year, filename, high_competition_count, tech_competition_count)
      - Matched snippets CSV (for full transparency and precision auditing)
      - Phrase frequency summary, yearly summary, and near-miss audit CSVs
    """

    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    records = discover_10k_files(TENK_DIR)
    print(f"[Task 1] Discovered {len(records)} 10-K files. Running (parallel={parallel})...")

    counts_df, snippets_df, adj_misses, tech_misses = process_files(records, parallel=parallel)

    # Here, we verify our snippet reconciliation invariant before saving: every reported count
    # must match the exact number of extracted snippet rows for that file and category.

    _verify_snippet_invariant(counts_df, snippets_df)

    # Save required final deliverable CSV.

    output_path = OUTPUT_DIR / "task1_10k_competition_counts.csv"
    counts_df.to_csv(output_path, index=False)

    # Save auditable intermediate CSVs for reviewers and loop-engineering inspection.

    snippets_path = INTERMEDIATE_DIR / "task1_matched_snippets.csv"
    snippets_df.to_csv(snippets_path, index=False)

    phrase_summary = (
        snippets_df.assign(matched_phrase_lower=snippets_df["matched_phrase"].str.lower())
        .groupby(["category", "matched_phrase_lower"])
        .size()
        .reset_index(name="total_occurrences")
        .sort_values(["category", "total_occurrences"], ascending=[True, False])
    )
    phrase_summary.to_csv(INTERMEDIATE_DIR / "task1_phrase_summary.csv", index=False)

    yearly_summary = (
        counts_df.groupby("year", as_index=False)
        .agg(
            files_count=("filename", "count"),
            total_high_competition=("high_competition_count", "sum"),
            total_tech_competition=("tech_competition_count", "sum"),
            avg_high_per_filing=("high_competition_count", "mean"),
            avg_tech_per_filing=("tech_competition_count", "mean"),
        )
    )
    yearly_summary["avg_high_per_filing"] = yearly_summary["avg_high_per_filing"].round(2)
    yearly_summary["avg_tech_per_filing"] = yearly_summary["avg_tech_per_filing"].round(2)
    yearly_summary.to_csv(INTERMEDIATE_DIR / "task1_yearly_summary.csv", index=False)

    near_miss_rows = (
        [{"type": "adj_competition", "phrase": k, "count": v} for k, v in adj_misses.most_common(60)]
        + [{"type": "tech_compet_nearby", "phrase": k, "count": v} for k, v in tech_misses.most_common(60)]
    )
    pd.DataFrame(near_miss_rows).to_csv(INTERMEDIATE_DIR / "task1_near_misses_audit.csv", index=False)

    elapsed = time.time() - t0
    print(f"[Task 1] Completed in {elapsed:.2f}s")
    print(f"[Task 1] Saved final counts ({len(counts_df)} rows) to {output_path}")
    print(f"[Task 1] Saved {len(snippets_df)} matched snippets to {snippets_path}")
    return counts_df, snippets_df


def _verify_snippet_invariant(counts_df: pd.DataFrame, snippets_df: pd.DataFrame) -> None:
    """
    Here, we check that for every single file, the number of matched snippets equals
    the reported count in the final CSV. If they ever disagree, we fail immediately.
    """

    if snippets_df.empty:
        assert (counts_df["high_competition_count"] == 0).all()
        assert (counts_df["tech_competition_count"] == 0).all()
        return

    grouped = (
        snippets_df.groupby(["year", "filename", "category"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("high_competition", "tech_competition"):
        if col not in grouped.columns:
            grouped[col] = 0

    merged = counts_df.merge(grouped, on=["year", "filename"], how="left").fillna(0)
    assert (merged["high_competition_count"] == merged["high_competition"].astype(int)).all(), (
        "High competition count mismatch with snippet audit!"
    )
    assert (merged["tech_competition_count"] == merged["tech_competition"].astype(int)).all(), (
        "Tech competition count mismatch with snippet audit!"
    )


if __name__ == "__main__":
    run_task1(parallel=True)
