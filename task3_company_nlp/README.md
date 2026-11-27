# Task 3 — Company Classification & Unsupervised Clustering (Highest Priority)

Classifies **19,965** companies into **27** industry segments (`Task 3.1`) and discovers organic topic clusters using **descriptions only** with quantitative $k$ selection (`Task 3.2`).

---

## Architecture & Processing Flow

```mermaid
flowchart TD
    A["Company Descriptions.csv<br/>19,965 rows (729 empty long desc)"] --> B["preprocessing.py<br/>Combine 2x short + long desc<br/>Fix 'energyelectricity' typo"]

    B --> C["Task 3.1: Classification<br/>(Uses 27 Industry Segments Excel)"]
    B --> D["Task 3.2: Clustering<br/>(Strictly NO Industry Labels)"]

    subgraph T31["Task 3.1 Pipeline"]
        C1["Stage 1: TF-IDF (1-2 grams) +<br/>27-Label Domain Synonym Anchors"] --> C2["Stage 2: High-Margin Rocchio Centroids<br/>(rw=0.25, min_margin=0.005)"]
        C2 --> C3["Subword char_wb (3-5) Fallback<br/>+ Stratified 64-Row Audit"]
    end

    subgraph T32["Task 3.2 Pipeline"]
        D1["TF-IDF (15k features) -> TruncatedSVD (150D)<br/>-> L2 Normalization (Spherical K-Means)"] --> D2["Isolate 0-token name-only rows (-1)<br/>Sweep k in [6..40]"]
        D2 --> D3["Select Optimal k via<br/>Elbow Knee + Silhouette Composite"]
    end

    C --> T31 --> E["output/task3_1_classification.csv<br/>intermediate/task3_1_classification_detailed.csv<br/>intermediate/task3_1_industry_distribution.csv"]
    D --> T32 --> F["output/task3_2_clustering.csv<br/>intermediate/task3_2_k_selection_metrics.csv<br/>intermediate/task3_2_cluster_profiles.csv<br/>intermediate/task3_2_optimal_k_justification.png"]
```

---

## Justification of Optimal Number of Clusters ($k = 22$)

In high-dimensional text clustering (150-D L2-normalized LSA vectors), **inertia decreases and silhouette scores rise monotonically** as $k$ increases up toward $k=50+$. Choosing $k$ solely by maximizing Silhouette would always pick the maximum $k$ in whatever grid you test.

Instead, after isolating the **23** name-only records that have zero TF-IDF tokens (`cluster_label = -1`), we select $k$ using a **composite criterion (`0.60 × normalized Silhouette + 0.40 × Elbow Knee Distance`)** evaluated over $k \in [6, 40]$:
* **$k = 20$** sits close to the geometric elbow, while Silhouette climbs noticeably from `0.0489` ($k=20$) to **`0.0507` at $k=22$**.
* **$k = 22$** hits the peak composite balance between the elbow knee and Silhouette separation before diminishing returns set in across $k = 25–40$.
* Inspecting `intermediate/task3_2_cluster_profiles.csv` confirms 21 sharp thematic verticals (AI/ML, Fintech, Semiconductors, Cybersecurity, Biopharma, Medical Devices, Solar/CleanTech, EdTech, Gaming, E-commerce, Food & Beverage, etc.), while **Cluster 15** (`2,450` companies, `12.3%`) captures a **broad horizontal / mixed SaaS & general business-platform group** rather than a single narrow vertical (we also tested stripping generic words like `platform`/`service` in clustering, which worsened both Silhouette `0.05075 -> 0.05067` and max cluster size `12.3% -> 13.0%`). Meanwhile, `cluster_label = -1` cleanly isolates the **23** zero-token name-only rows so empty vectors never distort K-Means centroids.

---

## Task 3.1 Quality Controls & Limitations

* **Label Profile Synonym Expansion:** Because the Excel sheet provides only 10 raw tags per segment, `task3_1_classification.py` augments the 27 category profiles with general industry synonyms (without ever hardcoding company names) and weights Rocchio empirical feedback conservatively (`rocchio_weight = 0.25`, `min_margin = 0.005`).
* **Separate Scoring & Fallback Flagging:** In `intermediate/task3_1_classification_detailed.csv`, `match_method` separates `tfidf_rocchio` from `char_ngram_fallback` (for the zero-word-signal name-only rows) and flags fallback/borderline predictions with `needs_review = True`.
* **Validation Sample:** A stratified 64-row sample (`2` per industry + `10` random) in `intermediate/task3_1_validation_sample.csv` achieved **`43 / 64` (`67.19%`)** human-labeled spot-check accuracy across the 27 overlapping segments without supervised training data.

---

## Module Overview

| File | Responsibility |
| :--- | :--- |
| [config.py](config.py) | Portable relative paths, random seed (`42`), corporate boilerplate stopwords |
| [preprocessing.py](preprocessing.py) | Text cleaning, short+long description fusion, Excel tag typo fix |
| [task3_1_classification.py](task3_1_classification.py) | Two-stage TF-IDF + Rocchio classifier + subword fallback |
| [task3_2_clustering.py](task3_2_clustering.py) | Label-free SVD + Spherical K-Means + multi-metric $k$ selection & plots |
| [run_task3.py](run_task3.py) | Master runner for both subtasks |
| [test_task3.py](test_task3.py) | Unit and process integrity tests |

---

## How to Run & Verify

```bash
cd task3_company_nlp

# 1. Run both Task 3.1 and Task 3.2 pipelines
python3 run_task3.py

# 2. Run unit & process verification suite
python3 test_task3.py
```
