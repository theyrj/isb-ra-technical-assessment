# Here, we are writing comprehensive unit tests ("yes-answer" cases + false-positive guards)
# AND process-level pipeline tests to prove Task 1 is accurate, deterministic, and bug-free.

import unittest

import pandas as pd

from config import OUTPUT_DIR, TENK_DIR
from matcher import count_and_extract
from run_task1 import discover_10k_files, process_files, _verify_snippet_invariant
from text_extractor import extract_clean_text, read_and_clean_file


class TestTask1UnitCases(unittest.TestCase):
    """Here, we test individual text snippets designed to verify exact expected counts."""

    def _run_snippet(self, raw_html: str):
        clean = extract_clean_text(raw_html)
        high_cnt, tech_cnt, _ = count_and_extract(clean, "2013", "dummy.html")
        return high_cnt, tech_cnt

    # ---- Positive ("Yes Answer") Test Cases ----

    def test_01_exact_and_synonym_high_competition(self):
        # We verify both literal "high competition" and common synonym "intense competition" count.
        h, t = self._run_snippet("We face high competition and intense competition in our core markets.")
        self.assertEqual((h, t), (2, 0))

    def test_02_broken_html_nbsp_and_newline(self):
        # We verify split HTML tags, &nbsp; entities, and newlines do not break matching.
        h, t = self._run_snippet(
            "The industry is <b>highly</b>&nbsp;<span>competitive</span> with stiff\ncompetition."
        )
        self.assertEqual((h, t), (2, 0))

    def test_03_common_10k_high_competition_phrasing(self):
        # We verify high-frequency 10-K phrases like "significant competition" and "competitive pressures".
        h, t = self._run_snippet(
            "There is significant competition and increasing competitive pressures across regions."
        )
        self.assertEqual((h, t), (2, 0))

    def test_04_tech_competition_variants(self):
        # We verify "technological competition" and "competing technologies" both count.
        h, t = self._run_snippet(
            "Technological competition and competing technologies threaten our gross margins."
        )
        self.assertEqual((h, t), (0, 2))

    def test_05_real_10k_tech_phrasing(self):
        # We verify exact real phrases seen in 2013/2488.html ("competitive process technologies").
        h, t = self._run_snippet(
            "We face technological competitors using competitive process technologies."
        )
        self.assertEqual((h, t), (0, 2))

    def test_06_hyphenated_and_in_technological_phrasing(self):
        # We verify "competition in technological innovation" (from 2010/1800.html) and hyphenated variants.
        h, t = self._run_snippet(
            "Subject to competition in technological innovation and technology-driven competition."
        )
        self.assertEqual((h, t), (0, 2))

    def test_06b_loop_iteration2_tech_variants(self):
        # We verify the extra variants discovered during our Iteration 1 near-miss audit.
        h, t = self._run_snippet(
            "We face technological and pricing competition and protect technology competitiveness."
        )
        self.assertEqual((h, t), (0, 2))

    # ---- Negative (False-Positive Guard) Test Cases ----

    def test_07_ignore_generic_competitive_and_competitors(self):
        # We make sure generic phrases like "competitive prices" and "our competitors" return 0.
        h, t = self._run_snippet("We offer competitive prices and face our competitors in bidding.")
        self.assertEqual((h, t), (0, 0))

    def test_08_ignore_technological_competencies(self):
        # We make sure "competencies" is never confused with "competition".
        h, t = self._run_snippet("Our technological competencies help us grow rapidly.")
        self.assertEqual((h, t), (0, 0))

    def test_09_ignore_separate_list_items(self):
        # We make sure "competition and technological change" (two separate risk items) returns 0.
        h, t = self._run_snippet("Key risks include competition and technological change.")
        self.assertEqual((h, t), (0, 0))

    def test_10_ignore_company_names_with_technology(self):
        # We make sure proper-noun competitor names containing "Technology"/"Technologies" return 0.
        h, t = self._run_snippet(
            "Our competitors include Avago Technologies and Ainsworth Game Technology."
        )
        self.assertEqual((h, t), (0, 0))

    def test_11_strip_script_and_style_blocks(self):
        # We make sure hidden text inside <script> or <style> tags is stripped before matching.
        h, t = self._run_snippet(
            "<script>var x='high competition';</script>"
            "<style>.high{content:'technological competition';}</style>"
            "<p>Normal financial text.</p>"
        )
        self.assertEqual((h, t), (0, 0))

    def test_12_ignore_competitive_pricing_and_advantages(self):
        # We make sure phrases like "increasingly competitive prices" (seen in 4904.html) do not count as high competition.
        h, t = self._run_snippet(
            "We offer electricity at increasingly competitive prices and hold a very competitive position."
        )
        self.assertEqual((h, t), (0, 0))


class TestTask1ProcessPipeline(unittest.TestCase):
    """Here, we test the end-to-end process invariants across the real 240-file 10-K dataset."""

    def test_process_01_input_discovery_contract(self):
        # We verify all 240 filings (30 per year across 2010-2017) are discovered.
        records = discover_10k_files(TENK_DIR)
        self.assertEqual(len(records), 240)
        years = [r[0] for r in records]
        for expected_year in [str(y) for y in range(2010, 2018)]:
            self.assertEqual(years.count(expected_year), 30)

    def test_process_02_html_extraction_sanity_on_real_files(self):
        # We verify extracted text on sample real filings has no leftover HTML/script tags or &nbsp;.
        for rel in ("2010/1800.html", "2013/2488.html", "2016/5272.html"):
            clean = read_and_clean_file(TENK_DIR / rel)
            self.assertGreater(len(clean), 10000)
            self.assertNotIn("<script", clean)
            self.assertNotIn("<style", clean)
            self.assertNotIn("&nbsp;", clean)

    def test_process_03_parallel_vs_sequential_equivalence(self):
        # We run 8 files (including the largest 20 MB file) both sequentially and in parallel
        # and verify both execution modes produce bit-for-bit identical results.
        records = discover_10k_files(TENK_DIR)[:8]
        df_seq, snip_seq, _, _ = process_files(records, parallel=False)
        df_par, snip_par, _, _ = process_files(records, parallel=True, max_workers=4)
        pd.testing.assert_frame_equal(df_seq, df_par)
        pd.testing.assert_frame_equal(snip_seq, snip_par)
        _verify_snippet_invariant(df_par, snip_par)

    def test_process_04_real_file_golden_regression(self):
        # We pin real filings we inspected so loop-engineering updates never break real-world matches.
        clean_2488 = read_and_clean_file(TENK_DIR / "2013/2488.html")
        h_2488, t_2488, _ = count_and_extract(clean_2488, "2013", "2488.html")
        self.assertGreater(h_2488, 0)
        self.assertGreater(t_2488, 0)

        clean_1800 = read_and_clean_file(TENK_DIR / "2010/1800.html")
        _, t_1800, _ = count_and_extract(clean_1800, "2010", "1800.html")
        self.assertGreaterEqual(t_1800, 3)

    def test_process_05_final_output_schema_and_integrity(self):
        # We verify the final CSV on disk matches the exact required columns, 240 rows, and valid counts.
        out_path = OUTPUT_DIR / "task1_10k_competition_counts.csv"
        self.assertTrue(out_path.exists(), f"Missing final CSV at {out_path}")
        df = pd.read_csv(out_path)
        self.assertEqual(
            list(df.columns),
            ["year", "filename", "high_competition_count", "tech_competition_count"],
        )
        self.assertEqual(len(df), 240)
        self.assertEqual(df.isnull().sum().sum(), 0)
        self.assertTrue((df["high_competition_count"] >= 0).all())
        self.assertTrue((df["tech_competition_count"] >= 0).all())

    def test_process_06_no_missing_files_and_counts_match_snippets(self):
        # We verify 0 missing files vs 10K directory and exact match between counts and matched snippets.
        out_path = OUTPUT_DIR / "task1_10k_competition_counts.csv"
        snip_path = OUTPUT_DIR.parent / "intermediate" / "task1_matched_snippets.csv"
        df = pd.read_csv(out_path)
        snips = pd.read_csv(snip_path)

        records = discover_10k_files(TENK_DIR)
        expected_keys = {(int(r[0]), r[1]) for r in records}
        actual_keys = set(zip(df["year"].astype(int), df["filename"]))
        self.assertEqual(expected_keys - actual_keys, set())
        self.assertEqual(actual_keys - expected_keys, set())

        self.assertEqual(int(df["high_competition_count"].sum()), int((snips["category"] == "high_competition").sum()))
        self.assertEqual(int(df["tech_competition_count"].sum()), int((snips["category"] == "tech_competition").sum()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
