# Here, we are implementing Task 3.1: Classifying ~20,000 companies into 27 industry segments.
# We are using a two-stage approach: TF-IDF cosine similarity followed by Rocchio centroid refinement.

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from config import CORPORATE_BOILERPLATE_WORDS, INTERMEDIATE_DIR, OUTPUT_DIR, RANDOM_STATE
from preprocessing import clean_text, prepare_datasets


# Here, we define clean domain-synonym expansions for the 27 industry segment labels.
# Because the Excel sheet gives only 10 raw tags per segment (missing common plurals and
# domain synonyms like "fintech/payments", "saas/coding", "journalism"), augmenting the
# label profiles (never individual company names) anchors Stage 1 across all 27 sectors.

INDUSTRY_LABEL_SYNONYMS = {
    "Aerospace and defense": "aviation drones satellite spacecraft radar missile avionics aerospace",
    "Agriculture and forestry": "farming agribusiness livestock soil greenhouse forestry precision agriculture",
    "Biopharmaceuticals": "biotech pharmaceuticals clinical trials antibodies biologics oncology genomics vaccine",
    "Business support services": "consulting outsourcing staffing recruiting hr payroll compliance legal law firms advisory b2b services",
    "Communications and networking": "telecommunications telecom 5g broadband fiber wifi routing unified communications carrier",
    "Construction and civil engineering": "construction architecture civil engineering contracting structural concrete real estate",
    "Consumer information services": "consumer marketplace classifieds community reviews directory discovery recommendation mobile games",
    "Electronics and computer hardware": "electronics hardware sensors microprocessors pcb instrumentation consumer electronics",
    "Financial institutions and services": "fintech banking payments billing lending credit loans wealth accounting",
    "Food and beverage": "culinary snacks bakery dairy nutrition chocolate catering food safety food inspection",
    "Healthcare services": "clinic hospital telemedicine nursing diagnostics dental wellness primary care",
    "Household and office goods": "furniture appliances homeware kitchenware office supplies decor mattress",
    "Machinery and industrial goods": "manufacturing industrial automation heavy machinery factory robotics turbines pumps",
    "Materials and chemicals": "chemicals polymers composites nanomaterials specialty materials plastics metallurgy",
    "Media and content": "journalism newsroom publishing broadcasting streaming entertainment music podcast editorial",
    "Medical devices and equipment": "diagnostic instruments surgical implants prosthetics catheters medical hardware",
    "Medical software and information services": "ehr emr health informatics clinical software medical education e learning public health epidemiology",
    "Non-renewable energy": "oil gas petroleum fossil fuels drilling refining natural gas coal exploration upstream",
    "Personal goods": "skincare cosmetics beauty apparel fashion footwear jewelry eyewear grooming",
    "Renewable energy": "solar wind renewable energy biofuels geothermal hydrogen battery storage",
    "Retailers": "ecommerce storefront omnichannel shopping merchants retail marketplace",
    "Semiconductors": "semiconductors silicon chips wafer fabrication soc fpga asic photonics",
    "Software": "software saas cloud enterprise api developer developers coding programming cybersecurity security monitoring access management software development machine learning artificial intelligence analytics business intelligence containers microservices",
    "Travel and leisure": "tourism hospitality hotels flights booking vacation recreation ticketing",
    "Utilities": "electric utility water distribution power grid municipal energy utility",
    "Vehicles and parts": "automotive electric vehicles self driving cars mobility fleet ev charging powertrain",
    "Wholesale trade and shipping": "wholesale freight logistics supply chain warehousing fulfillment courier cargo",
}


def _build_stop_words():
    """
    Here, we are merging sklearn's built-in English stop words with our custom
    corporate boilerplate words to create one combined stop word list.
    """

    return list(ENGLISH_STOP_WORDS.union(CORPORATE_BOILERPLATE_WORDS))


def classify_companies(
    companies: pd.DataFrame,
    industries: pd.DataFrame,
    seed_per_class: int = 40,
    rocchio_weight: float = 0.25,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Here, we are assigning each company to exactly one of the 27 industry segments.

    Our approach works in two stages:

    Stage 1 — Initial Keyword Matching:
      We fit a TF-IDF vectorizer on all company descriptions and then compute cosine
      similarity between each company and each of the 27 industry keyword profiles.
      This gives us a rough first-pass assignment.

    Stage 2 — Rocchio Pseudo-Relevance Feedback:
      We take the highest-confidence companies from Stage 1 as "seed" examples for
      each industry. We average their TF-IDF vectors to build an empirical centroid
      that captures real-world synonyms the original 10 keywords missed (for example,
      "oncology" maps to Biopharmaceuticals even though "oncology" wasn't in the
      original keyword list). We then blend these empirical centroids with the original
      keyword profiles using the Rocchio formula and do a final similarity assignment.

    Parameters:
      - seed_per_class: how many top seed companies we pick per industry (default 60)
      - rocchio_weight: how much weight we give to empirical centroids vs original keywords
        (0.55 means 55% empirical + 45% keywords)
    """

    # We are building the combined stop word list.

    stop_words = _build_stop_words()

    # We are creating our TF-IDF vectorizer.
    # We use ngram_range=(1,2) to capture both single words and two-word phrases like "machine learning".
    # min_df=3 means a term must appear in at least 3 documents to be included.
    # max_df=0.45 means a term appearing in more than 45% of documents is too common and gets ignored.
    # sublinear_tf=True applies log(1 + tf) instead of raw term frequency, which prevents
    # very long documents from dominating just because they repeat words more.

    vectorizer = TfidfVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.45,
        sublinear_tf=True,
    )

    # We are fitting the vectorizer on all company descriptions and transforming them into TF-IDF vectors.
    # We also transform the 27 industry keyword profiles using the same vocabulary.

    # We augment each industry's profile (name + top-10 tags) with general domain synonyms
    # so plural forms and domain terms ("payments", "saas", "journalism") match reliably.

    augmented_profiles = [
        f"{prof} {clean_text(INDUSTRY_LABEL_SYNONYMS.get(name, ''))}".strip()
        for name, prof in zip(industries["Industry segment"], industries["clean_profile"])
    ]

    x_companies = vectorizer.fit_transform(companies["clean_text"])
    x_keywords = vectorizer.transform(augmented_profiles)

    # ---- STAGE 1: Initial cosine similarity between companies and industry keyword profiles ----

    # We are computing the dot product between company vectors and keyword vectors.
    # Since TF-IDF vectors are already L2-normalized by default in sklearn, the dot product
    # gives us cosine similarity directly.

    sim_stage1 = (x_companies @ x_keywords.T).toarray()

    # We are finding the top-1 and top-2 industry for each company and calculating the
    # "margin" — the gap between the best and second-best similarity score.
    # A high margin means the company clearly belongs to one industry.
    # A low margin means it could go either way.

    sorted_idx = np.argsort(sim_stage1, axis=1)
    top1_idx = sorted_idx[:, -1]
    top2_idx = sorted_idx[:, -2]
    margins = sim_stage1[np.arange(len(companies)), top1_idx] - sim_stage1[np.arange(len(companies)), top2_idx]
    top1_scores = sim_stage1[np.arange(len(companies)), top1_idx]

    # ---- STAGE 2: Building empirical centroids from high-confidence seed companies ----

    # For each of the 27 industries, we are selecting the most confidently-matched companies
    # from Stage 1 as "seed" examples. We then average their TF-IDF vectors to form an
    # empirical centroid that represents what companies in that industry actually look like
    # in the real data — capturing synonyms and domain terms the original 10 keywords missed.

    n_industries = len(industries)
    centroids = []

    for ind_idx in range(n_industries):

        # We require both a strong Stage-1 score (> 0.04) and a positive margin (>= 0.005)
        # so ambiguous Stage-1 guesses do not pollute the empirical class centroids.

        mask = (top1_idx == ind_idx) & (top1_scores > 0.04) & (margins >= 0.005)
        candidate_rows = np.where(mask)[0]

        if len(candidate_rows) < 10:
            candidate_rows = np.where((top1_idx == ind_idx) & (top1_scores > 0.025))[0]

        if len(candidate_rows) == 0:
            # If no companies matched this industry well enough, we fall back to
            # the original keyword vector as the centroid.

            centroids.append(x_keywords[ind_idx].toarray().ravel())
            continue

        # We are ranking candidates by (margin + 0.5 * score) to pick clean, unambiguous
        # representatives — companies with both a high score and a large gap over the
        # second-best industry. We take the top seed_per_class (40) of these.

        rank_metric = margins[candidate_rows] + 0.5 * top1_scores[candidate_rows]
        chosen = candidate_rows[np.argsort(rank_metric)[-seed_per_class:]]

        # We are averaging the TF-IDF vectors of these seed companies to form the empirical centroid.

        emp_centroid = np.asarray(x_companies[chosen].mean(axis=0)).ravel()
        centroids.append(emp_centroid)

    # We are L2-normalizing all centroids so they are on the same scale for blending.

    x_empirical = normalize(np.vstack(centroids))
    x_kw_dense = normalize(x_keywords.toarray())

    # ---- ROCCHIO BLENDING ----

    # Here, we are blending the original keyword profiles with the empirical centroids
    # using the Rocchio formula:
    #   refined = (1 - weight) * keywords + weight * empirical
    # With weight = 0.55, we give slightly more importance to the empirical centroids
    # (which capture real corpus vocabulary) while still anchoring on the original keywords.

    x_refined_profiles = normalize(
        (1.0 - rocchio_weight) * x_kw_dense + rocchio_weight * x_empirical
    )

    # ---- FINAL ASSIGNMENT ----

    # We are computing the final cosine similarity between all companies and the refined profiles,
    # and assigning each company to the industry with the highest similarity.

    sim_final = x_companies @ x_refined_profiles.T
    final_sorted = np.argsort(sim_final, axis=1)
    best_idx = final_sorted[:, -1]
    second_idx = final_sorted[:, -2]

    industry_names = industries["Industry segment"].values
    best_scores = sim_final[np.arange(len(companies)), best_idx]
    second_scores = sim_final[np.arange(len(companies)), second_idx]

    # ---- ZERO-SIGNAL FALLBACK (FIXES ARBITRARY TIE-BREAKING) ----
    #
    # For companies whose short description is basically just their name (and long description is empty),
    # word-level TF-IDF yields 0.0 similarity across all 27 industries. Without a fallback, np.argsort
    # breaks ties by always picking index 26 ("Wholesale trade and shipping").
    # Here, we use a character n-gram (3-5 chars) subword similarity fallback on company_name + text
    # so clues like "eTopware" ("ware"), "Repromedix" ("med"), or "Smarthome" ("home") match sensibly.

    match_methods = np.full(len(companies), "tfidf_rocchio", dtype=object)

    zero_mask = best_scores <= 1e-6
    if zero_mask.any():
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        combined_for_char = (
            companies["company_name"].fillna("").astype(str).str.lower() + " " + companies["clean_text"]
        )
        char_vec.fit(list(combined_for_char[zero_mask]) + augmented_profiles)
        x_char_zero = char_vec.transform(combined_for_char[zero_mask])
        x_char_ind = char_vec.transform(augmented_profiles)
        char_sim = (x_char_zero @ x_char_ind.T).toarray()

        neutral_fallback_idx = int(np.where(industry_names == "Business support services")[0][0])
        zero_indices = np.where(zero_mask)[0]
        for pos, row_idx in enumerate(zero_indices):
            row_scores = char_sim[pos]
            if row_scores.max() > 1e-6:
                order = np.argsort(row_scores)
                best_idx[row_idx] = order[-1]
                second_idx[row_idx] = order[-2]
                best_scores[row_idx] = float(row_scores[order[-1]])
                second_scores[row_idx] = float(row_scores[order[-2]])
                match_methods[row_idx] = "char_ngram_fallback"
            else:
                best_idx[row_idx] = neutral_fallback_idx
                second_idx[row_idx] = neutral_fallback_idx
                best_scores[row_idx] = 0.0001
                second_scores[row_idx] = 0.0
                match_methods[row_idx] = "char_ngram_fallback"

    # ---- BUILDING OUTPUT DATAFRAMES ----

    # This is the final required output with just company_name and industry_segment.

    output_df = pd.DataFrame({
        "company_name": companies["company_name"].values,
        "industry_segment": industry_names[best_idx],
    })

    # This is a detailed intermediate CSV that we save for auditability.
    # It tracks match_method separately so TF-IDF scores and char-ngram fallback scores
    # are never conflated, and flags low-signal fallback rows with needs_review=True.

    final_margins = best_scores - second_scores
    needs_review = zero_mask | (final_margins < 0.003)

    detailed_df = pd.DataFrame({
        "company_name": companies["company_name"].values,
        "industry_segment": industry_names[best_idx],
        "confidence_score": np.round(best_scores, 4),
        "second_best_industry": industry_names[second_idx],
        "second_best_score": np.round(second_scores, 4),
        "margin": np.round(final_margins, 4),
        "match_method": match_methods,
        "used_subword_fallback": zero_mask,
        "needs_review": needs_review,
        "has_long_description": companies["has_long_description"].values,
        "company_short_description": companies["company_short_description"].values,
    })

    # Here, we are creating a distribution summary showing how many companies ended up
    # in each industry. We use this to verify our model isn't dumping everything into
    # one or two generic buckets like "Software" or "Business support services".

    dist_df = (
        output_df["industry_segment"]
        .value_counts()
        .reindex(industry_names, fill_value=0)
        .rename_axis("industry_segment")
        .reset_index(name="company_count")
    )
    dist_df["percentage"] = np.round(100.0 * dist_df["company_count"] / len(output_df), 2)
    dist_df = dist_df.sort_values("company_count", ascending=False).reset_index(drop=True)

    return output_df, detailed_df, dist_df


def save_validation_sample(
    companies: pd.DataFrame,
    detailed_df: pd.DataFrame,
    sample_path,
    per_industry: int = 2,
    extra_random: int = 10,
) -> pd.DataFrame:
    """
    Here, we build a deterministic stratified validation sample (2 per industry + 10 random = 64 rows)
    so we can verify human-labeled precision without leaking labels back into the classifier.
    If human_label entries already exist for matching company_index values, we preserve them.
    """

    existing_labels = {}
    if sample_path.exists():
        old_df = pd.read_csv(sample_path, dtype=str).fillna("")
        if "company_index" in old_df.columns and "human_label" in old_df.columns:
            for _, r in old_df.iterrows():
                if r["human_label"].strip():
                    existing_labels[int(r["company_index"])] = r["human_label"].strip()

    rng = np.random.default_rng(RANDOM_STATE)
    chosen_indices = []
    for _, grp in detailed_df.groupby("industry_segment", sort=True):
        pool = grp.index.to_numpy()
        take = min(per_industry, len(pool))
        picked = rng.choice(pool, size=take, replace=False)
        chosen_indices.extend(picked.tolist())

    remaining = np.setdiff1d(detailed_df.index.to_numpy(), np.array(chosen_indices))
    if len(remaining) > 0 and extra_random > 0:
        extra = rng.choice(remaining, size=min(extra_random, len(remaining)), replace=False)
        chosen_indices.extend(extra.tolist())

    rows = []
    for idx in chosen_indices:
        long_desc = str(companies.loc[idx, "company_description"] or "").strip()
        rows.append({
            "company_index": int(idx),
            "company_name": str(detailed_df.loc[idx, "company_name"]),
            "company_short_description": str(companies.loc[idx, "company_short_description"] or "").strip(),
            "long_description_snippet": long_desc[:220],
            "predicted_industry": str(detailed_df.loc[idx, "industry_segment"]),
            "confidence_score": float(detailed_df.loc[idx, "confidence_score"]),
            "margin": float(detailed_df.loc[idx, "margin"]),
            "match_method": str(detailed_df.loc[idx, "match_method"]),
            "human_label": existing_labels.get(int(idx), ""),
        })

    sample_df = pd.DataFrame(rows)
    sample_df.to_csv(sample_path, index=False)
    return sample_df


def run_task3_1() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Here, we are running Task 3.1 end-to-end.
    We load the data, classify companies, and save all outputs to disk.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    # We are loading and preprocessing both datasets.

    companies, industries = prepare_datasets()

    # We are running the classification.

    output_df, detailed_df, dist_df = classify_companies(companies, industries)

    # We are saving all three output files plus our stratified validation sample.

    output_path = OUTPUT_DIR / "task3_1_classification.csv"
    detailed_path = INTERMEDIATE_DIR / "task3_1_classification_detailed.csv"
    dist_path = INTERMEDIATE_DIR / "task3_1_industry_distribution.csv"
    val_path = INTERMEDIATE_DIR / "task3_1_validation_sample.csv"

    output_df.to_csv(output_path, index=False)
    detailed_df.to_csv(detailed_path, index=False)
    dist_df.to_csv(dist_path, index=False)
    save_validation_sample(companies, detailed_df, val_path)

    print(f"[Task 3.1] Saved {len(output_df)} rows to {output_path}")
    print(f"[Task 3.1] Saved detailed scores to {detailed_path}")
    print(f"[Task 3.1] Saved distribution summary to {dist_path}")
    print(f"[Task 3.1] Saved validation sample to {val_path}")

    return output_df, detailed_df, dist_df


if __name__ == "__main__":
    run_task3_1()
