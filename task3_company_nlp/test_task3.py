# Here, we are writing unit and process tests for Task 3 (Classification & Clustering)
# to verify input preservation, label validity, zero label leakage, subword fallback behavior,
# and cluster justification artifacts.

import inspect
import unittest

import pandas as pd

from config import COMPANY_CSV, INDUSTRY_XLSX, INTERMEDIATE_DIR, OUTPUT_DIR
from preprocessing import clean_text, load_companies, load_industry_segments
import task3_2_clustering


class TestTask3UnitAndIntegrity(unittest.TestCase):
    """Here, we verify Task 3 preprocessing, classification invariants, and clustering isolation."""

    def test_01_clean_text_fixes_known_typo_and_urls(self):
        # We verify URL stripping and the "energyelectricity" Excel typo fix.
        cleaned = clean_text("Visit https://example.com for energyelectricity & CleanTech!")
        self.assertEqual(cleaned, "visit for energy electricity cleantech")

    def test_02_preprocessing_handles_729_empty_long_descriptions(self):
        # We verify every one of the 19,965 companies has non-empty cleaned text.
        df = load_companies()
        self.assertEqual(len(df), 19965)
        self.assertEqual((df["clean_text"].str.strip() == "").sum(), 0)
        self.assertEqual((~df["has_long_description"]).sum(), 729)

    def test_03_task3_1_schema_order_and_valid_labels(self):
        # We verify exact 19,965 rows in exact input order and zero hallucinated industry labels.
        orig = pd.read_csv(COMPANY_CSV)
        ind = pd.read_excel(INDUSTRY_XLSX)
        out = pd.read_csv(OUTPUT_DIR / "task3_1_classification.csv")

        self.assertEqual(list(out.columns), ["company_name", "industry_segment"])
        self.assertEqual(len(out), len(orig))
        self.assertTrue((out["company_name"] == orig["company_name"]).all())
        self.assertEqual(out.isnull().sum().sum(), 0)

        allowed = set(ind["Industry segment"].str.strip())
        assigned = set(out["industry_segment"].unique())
        self.assertEqual(assigned - allowed, set())
        self.assertEqual(len(assigned), 27)

    def test_04_task3_1_no_wholesale_collapse_and_score_integrity(self):
        # We verify subword fallback prevents zero-word collapse, separates match methods cleanly,
        # keeps all confidence scores in (0, 1], and flags fallback rows for review.
        det = pd.read_csv(INTERMEDIATE_DIR / "task3_1_classification_detailed.csv")
        fallback_rows = det[det["used_subword_fallback"]]
        self.assertGreater(len(fallback_rows), 0)
        self.assertGreater(fallback_rows["industry_segment"].nunique(), 3)

        self.assertTrue((det["confidence_score"] > 0.0).all())
        self.assertTrue((det["confidence_score"] <= 1.0).all())
        self.assertEqual(set(det["match_method"].unique()) - {"tfidf_rocchio", "char_ngram_fallback"}, set())
        self.assertTrue(det.loc[det["used_subword_fallback"], "needs_review"].all())

    def test_04b_validation_sample_and_accuracy_threshold(self):
        # We verify our stratified validation sample covers >= 20 industries and meets honest zero-shot baseline >= 0.65.
        val_path = INTERMEDIATE_DIR / "task3_1_validation_sample.csv"
        self.assertTrue(val_path.exists(), f"Missing validation sample: {val_path}")
        val = pd.read_csv(val_path, dtype=str).fillna("")
        self.assertGreaterEqual(val["predicted_industry"].nunique(), 20)

        labeled = val[val["human_label"].str.strip() != ""]
        if len(labeled) > 0:
            acc = (labeled["predicted_industry"].str.strip() == labeled["human_label"].str.strip()).mean()
            self.assertGreaterEqual(float(acc), 0.65, f"Validation accuracy {acc:.2%} fell below 0.65")

    def test_05_task3_2_zero_label_leakage(self):
        # We verify task3_2_clustering.py never imports or references the industry Excel file.
        src = inspect.getsource(task3_2_clustering)
        self.assertNotIn("INDUSTRY_XLSX", src)
        self.assertNotIn("load_industry_segments", src)
        self.assertNotIn("task3_1", src)

    def test_06_task3_2_schema_and_justification_artifacts(self):
        # We verify clustering CSV integrity, noise (-1) isolation, cluster count, and justification artifacts.
        orig = pd.read_csv(COMPANY_CSV)
        out = pd.read_csv(OUTPUT_DIR / "task3_2_clustering.csv")
        self.assertEqual(list(out.columns), ["company_name", "cluster_label"])
        self.assertEqual(len(out), len(orig))
        self.assertTrue((out["company_name"] == orig["company_name"]).all())
        self.assertEqual(out.isnull().sum().sum(), 0)

        unique_labels = set(out["cluster_label"].unique())
        self.assertIn(-1, unique_labels)
        real_clusters = {lbl for lbl in unique_labels if lbl >= 0}
        self.assertGreaterEqual(len(real_clusters), 10)

        metrics_path = INTERMEDIATE_DIR / "task3_2_k_selection_metrics.csv"
        profiles_path = INTERMEDIATE_DIR / "task3_2_cluster_profiles.csv"
        k_plot = INTERMEDIATE_DIR / "task3_2_optimal_k_justification.png"
        v_plot = INTERMEDIATE_DIR / "task3_2_cluster_visualization.png"

        for p in (metrics_path, profiles_path, k_plot, v_plot):
            self.assertTrue(p.exists(), f"Missing artifact: {p}")

        metrics = pd.read_csv(metrics_path)
        self.assertGreaterEqual(len(metrics), 10)
        self.assertIn("silhouette_score", metrics.columns)
        self.assertIn("inertia", metrics.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
