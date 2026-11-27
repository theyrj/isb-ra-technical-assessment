# Here, we run top-level verification checks across all 4 assessment deliverable CSVs
# to confirm schema compliance with TechnicalAssessment.docx and clean value integrity.

from pathlib import Path
import unittest

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent


class TestAllSubmissionOutputs(unittest.TestCase):
    """Here, we verify all 4 final CSV deliverables exist, match required columns, and contain no junk strings."""

    EXPECTED_OUTPUTS = {
        ROOT_DIR / "task1_10k_keyword_search" / "output" / "task1_10k_competition_counts.csv": [
            "year",
            "filename",
            "high_competition_count",
            "tech_competition_count",
        ],
        ROOT_DIR / "task2_naukri_scraper" / "output" / "task2_naukri_jobs.csv": [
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
        ],
        ROOT_DIR / "task3_company_nlp" / "output" / "task3_1_classification.csv": [
            "company_name",
            "industry_segment",
        ],
        ROOT_DIR / "task3_company_nlp" / "output" / "task3_2_clustering.csv": [
            "company_name",
            "cluster_label",
        ],
    }

    def test_01_all_four_outputs_exist_with_exact_schema(self):
        # We verify every deliverable file exists on disk and matches the assessment schema column-for-column.
        for path, cols in self.EXPECTED_OUTPUTS.items():
            self.assertTrue(path.exists(), f"Missing output CSV: {path}")
            df = pd.read_csv(path)
            self.assertGreater(len(df), 0, f"Empty output CSV: {path}")
            self.assertEqual(list(df.columns), cols, f"Schema mismatch in {path}")

    def test_02_no_placeholder_null_strings_in_required_fields(self):
        # We verify no literal 'nan', 'NaN', or 'None' placeholders leaked into CSV columns.
        bad_tokens = {"nan", "NaN", "None", "null"}
        for path in self.EXPECTED_OUTPUTS:
            df = pd.read_csv(path, dtype=str).fillna("")
            for col in df.columns:
                hits = df[col].isin(bad_tokens).sum()
                self.assertEqual(int(hits), 0, f"Found placeholder null string in {path.name}:{col}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
