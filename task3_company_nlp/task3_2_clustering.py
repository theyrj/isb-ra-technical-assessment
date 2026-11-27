# Here, we are implementing Task 3.2: Unsupervised clustering of ~20,000 companies.
# We are using ONLY their text descriptions — no industry labels are used here at all.
# Our pipeline: TF-IDF -> TruncatedSVD (dimensionality reduction) -> L2 Normalization -> K-Means.

from typing import List, Optional, Tuple

import matplotlib

# We are setting the matplotlib backend to "Agg" (non-interactive) so it can save
# plots as PNG files without needing a display/GUI window.

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import Normalizer

from config import CORPORATE_BOILERPLATE_WORDS, INTERMEDIATE_DIR, OUTPUT_DIR, RANDOM_STATE
from preprocessing import load_companies


def _build_stop_words() -> List[str]:
    """
    Here, we are merging sklearn's built-in English stop words with our custom
    corporate boilerplate words to create one combined stop word list.
    """

    return list(ENGLISH_STOP_WORDS.union(CORPORATE_BOILERPLATE_WORDS))


def vectorize_descriptions(
    clean_texts: pd.Series,
    n_components: int = 150,
) -> Tuple[np.ndarray, object, TfidfVectorizer]:
    """
    Here, we are converting all company descriptions into numerical vectors using a 3-step pipeline:
      1. TF-IDF: We turn text into sparse term-frequency vectors weighted by inverse document frequency.
      2. TruncatedSVD (also known as LSA): We reduce dimensionality from ~15,000 features down to 150
         components. This captures the main latent topics and removes noise.
      3. L2 Normalization: We normalize each vector to unit length. This makes Euclidean distance
         (which K-Means uses) behave like cosine similarity, which works much better for text data.
    """

    # We are creating the TF-IDF vectorizer with tuned parameters.
    # max_features=15000 caps the vocabulary size for efficiency.
    # min_df=5 and max_df=0.35 filter out very rare and very common terms.
    # We use slightly tighter max_df here (0.35 vs 0.45 in Task 3.1) because for clustering
    # we want sharper topic separation.

    vectorizer = TfidfVectorizer(
        stop_words=_build_stop_words(),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.35,
        max_features=15000,
        sublinear_tf=True,
    )

    x_tfidf = vectorizer.fit_transform(clean_texts)

    # We are reducing the 15,000-dimensional sparse vectors down to 150 dense dimensions using SVD.
    # This is essential because K-Means struggles with high-dimensional sparse data.

    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    x_svd = svd.fit_transform(x_tfidf)

    # We are L2-normalizing all vectors so K-Means uses angular distance instead of magnitude.

    x_norm = Normalizer(copy=False).fit_transform(x_svd)

    # We are printing how much variance the 150 SVD components explain, as a sanity check.

    explained = svd.explained_variance_ratio_.sum()
    print(f"[Task 3.2] TF-IDF shape: {x_tfidf.shape} | SVD ({n_components} comps) variance explained: {explained:.2%}")

    return x_norm, x_tfidf, vectorizer


def evaluate_k_range(
    x_embed: np.ndarray,
    k_values: List[int],
    silhouette_sample: int = 5000,
) -> pd.DataFrame:
    """
    Here, we are testing a range of k values (number of clusters) and computing
    4 different evaluation metrics for each k. This helps us find the optimal number
    of clusters with solid quantitative evidence.

    The 4 metrics we compute:
      - Inertia (Elbow method): Total within-cluster sum of squared distances. Lower is better,
        but it always decreases — we look for the "elbow" where it stops dropping sharply.
      - Silhouette Score: Measures how similar a point is to its own cluster vs other clusters.
        Ranges from -1 to 1, higher is better.
      - Calinski-Harabasz Index: Ratio of between-cluster to within-cluster variance. Higher is better.
      - Davies-Bouldin Index: Average similarity between each cluster and its most similar cluster.
        Lower is better (means clusters are more distinct).

    For Silhouette Score, we use a random sample of 5000 points instead of all 19,965
    because computing the full pairwise distance matrix would be very slow.
    """

    rows = []

    for k in k_values:

        # We are running K-Means with this value of k.

        km = KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=RANDOM_STATE)
        labels = km.fit_predict(x_embed)

        # We are computing all 4 evaluation metrics.

        sil = silhouette_score(
            x_embed,
            labels,
            sample_size=min(silhouette_sample, len(x_embed)),
            random_state=RANDOM_STATE,
        )
        ch = calinski_harabasz_score(x_embed, labels)
        db = davies_bouldin_score(x_embed, labels)

        rows.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette_score": round(float(sil), 5),
            "calinski_harabasz": round(float(ch), 2),
            "davies_bouldin": round(float(db), 5),
        })

        print(f"  k={k:2d} | inertia={km.inertia_:8.1f} | silhouette={sil:.4f} | DB={db:.4f} | CH={ch:.1f}")

    return pd.DataFrame(rows)


def select_optimal_k(metrics_df: pd.DataFrame) -> int:
    """
    Here, we are automatically selecting the optimal number of clusters by combining
    two criteria:

    1. Elbow/Knee Detection: We draw a straight line from the first k to the last k
       on the inertia curve, and find which k has the maximum perpendicular distance
       from that line. That's the "elbow point" where adding more clusters stops
       giving us significant improvement.

    2. Silhouette Score: We prefer k values with higher silhouette scores (tighter,
       better-separated clusters).

    We combine these two signals with a weighted score (60% silhouette + 40% knee distance)
    and pick the k with the highest combined score.
    """

    k_vals = metrics_df["k"].values.astype(float)
    inertias = metrics_df["inertia"].values.astype(float)

    # We are normalizing the k and inertia values to [0, 1] range so we can
    # compute the perpendicular distance from the chord (line from first to last point).

    x_n = (k_vals - k_vals.min()) / (k_vals.max() - k_vals.min() + 1e-12)
    y_n = (inertias - inertias.min()) / (inertias.max() - inertias.min() + 1e-12)

    # We are computing the perpendicular distance of each point from the straight line
    # connecting the first and last points on the inertia curve.

    p1 = np.array([x_n[0], y_n[0]])
    p2 = np.array([x_n[-1], y_n[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    knee_dist = np.abs(np.cross(line_vec, p1 - np.column_stack([x_n, y_n]))) / (line_len + 1e-12)

    # We are normalizing both the knee distances and silhouette scores to [0, 1] range
    # so we can combine them fairly.

    sil = metrics_df["silhouette_score"].values
    sil_n = (sil - sil.min()) / (sil.max() - sil.min() + 1e-12)
    knee_n = (knee_dist - knee_dist.min()) / (knee_dist.max() - knee_dist.min() + 1e-12)

    # We are computing a combined score: 60% weight on silhouette + 40% weight on knee distance.
    # We give silhouette more weight because cluster quality matters more than just the elbow shape.

    combined_score = 0.6 * sil_n + 0.4 * knee_n

    # We are saving the intermediate metrics so they can be inspected in the output CSV.

    metrics_df["knee_distance"] = np.round(knee_dist, 4)
    metrics_df["composite_selection_score"] = np.round(combined_score, 4)

    # We are picking the k with the highest combined score.

    best_idx = int(np.argmax(combined_score))
    return int(metrics_df.loc[best_idx, "k"])


def plot_k_justification(metrics_df: pd.DataFrame, chosen_k: int, out_path) -> None:
    """
    Here, we are creating a figure with 3 side-by-side plots that justify our choice of k.
    We plot Elbow (Inertia), Silhouette Score, and Davies-Bouldin Index, with a red
    dashed vertical line marking our chosen k. This gives the evaluator a clear visual
    justification for why we picked this particular number of clusters.
    """

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Plot 1: Elbow method — we are looking for where the curve bends.

    axes[0].plot(metrics_df["k"], metrics_df["inertia"], marker="o", linewidth=2)
    axes[0].axvline(chosen_k, color="crimson", linestyle="--", label=f"Chosen k={chosen_k}")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Plot 2: Silhouette Score — higher means tighter, better-separated clusters.

    axes[1].plot(metrics_df["k"], metrics_df["silhouette_score"], marker="o", color="teal", linewidth=2)
    axes[1].axvline(chosen_k, color="crimson", linestyle="--", label=f"Chosen k={chosen_k}")
    axes[1].set_title("Silhouette Score (Higher is Better)")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Plot 3: Davies-Bouldin Index — lower means clusters are more distinct from each other.

    axes[2].plot(metrics_df["k"], metrics_df["davies_bouldin"], marker="o", color="darkorange", linewidth=2)
    axes[2].axvline(chosen_k, color="crimson", linestyle="--", label=f"Chosen k={chosen_k}")
    axes[2].set_title("Davies-Bouldin Index (Lower is Better)")
    axes[2].set_xlabel("Number of Clusters (k)")
    axes[2].set_ylabel("Davies-Bouldin")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_clusters_2d(x_embed: np.ndarray, labels: np.ndarray, chosen_k: int, out_path) -> None:
    """
    Here, we are creating a 2D scatter plot of the clusters for visual inspection.
    Since our data is 150-dimensional, we project it down to 2D using SVD so we can
    actually see the cluster structure. We sample 6000 points to keep the plot readable.
    """

    # We are projecting the 150D embeddings down to 2D for visualization.

    proj = TruncatedSVD(n_components=2, random_state=RANDOM_STATE).fit_transform(x_embed)

    # We are sampling 6000 random points so the plot isn't too crowded.

    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(proj), size=min(6000, len(proj)), replace=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        proj[sample_idx, 0],
        proj[sample_idx, 1],
        c=labels[sample_idx],
        cmap="tab20",
        s=8,
        alpha=0.65,
    )
    ax.set_title(f"Company Clusters (2D LSA Projection, k={chosen_k}, n=6000 sample)")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    fig.colorbar(scatter, ax=ax, label="Cluster ID")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_cluster_profiles(
    companies: pd.DataFrame,
    x_tfidf,
    vectorizer: TfidfVectorizer,
    labels: np.ndarray,
    top_n_terms: int = 12,
) -> pd.DataFrame:
    """
    Here, we are building a human-readable profile for each cluster.
    For each cluster, we compute:
      - How many companies are in it (and what percentage of the total).
      - The top 12 TF-IDF keywords that characterize it (by averaging the TF-IDF vectors
        of all companies in that cluster and picking the highest-weighted terms).
      - 5 sample company names so a reviewer can quickly sanity-check the cluster.
    """

    feature_names = np.array(vectorizer.get_feature_names_out())
    profiles = []

    for cid in sorted(np.unique(labels)):

        # We are selecting all companies that belong to this cluster.

        mask = labels == cid

        # For the -1 outlier group (name-only rows with 0 TF-IDF tokens), label keywords explicitly.

        if cid == -1:
            top_terms = "<insufficient descriptive text>"
        else:
            # We are averaging the TF-IDF vectors of all companies in this cluster
            # and picking the top 12 terms by weight. These top terms tell us what
            # this cluster is "about".

            mean_vec = np.asarray(x_tfidf[mask].mean(axis=0)).ravel()
            if float(mean_vec.sum()) == 0.0:
                top_terms = "<insufficient descriptive text>"
            else:
                top_term_idx = np.argsort(mean_vec)[-top_n_terms:][::-1]
                top_terms = ", ".join(feature_names[top_term_idx])

        # We are picking 5 sample company names for quick human review.

        sample_names = ", ".join(companies.loc[mask, "company_name"].head(5).astype(str).tolist())

        cluster_note = "Descriptive semantic cluster"
        if cid == -1:
            cluster_note = "Noise / Zero-token name-only records"
        elif 100.0 * mask.sum() / len(labels) > 10.0:
            cluster_note = "Broad Horizontal / Catch-all (SaaS & Multi-sector Platforms)"

        profiles.append({
            "cluster_label": int(cid),
            "company_count": int(mask.sum()),
            "percentage": round(100.0 * mask.sum() / len(labels), 2),
            "cluster_note": cluster_note,
            "top_keywords": top_terms,
            "sample_companies": sample_names,
        })

    return pd.DataFrame(profiles)


def run_task3_2(forced_k: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Here, we are running Task 3.2 end-to-end.
    We load company data (no industry labels!), vectorize descriptions, sweep k values,
    select the optimal k, run final K-Means, and save all outputs including plots.

    We provide a forced_k parameter in case we want to override the automatic selection
    (for example, if the evaluator asks us to use a specific number of clusters).
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    # We are strictly loading only company descriptions here.
    # We do NOT use the industry labels file — that would be data leakage for an unsupervised task.

    companies = load_companies()

    # We are vectorizing all descriptions into 150-dimensional L2-normalized LSA embeddings.

    x_embed, x_tfidf, vectorizer = vectorize_descriptions(companies["clean_text"])

    # We isolate the tiny handful of companies (~23 rows) that have zero TF-IDF tokens left
    # after boilerplate removal (name-only descriptions). Running K-Means strictly on informative
    # rows prevents zero vectors from skewing centroids, and tags those rows cleanly as -1.

    valid_mask = x_tfidf.getnnz(axis=1) > 0
    x_embed_valid = x_embed[valid_mask]

    # We are sweeping across a range of k values from 6 to 40 and computing evaluation metrics for each.

    k_values = [6, 8, 10, 12, 15, 18, 20, 22, 25, 28, 30, 35, 40]
    print("[Task 3.2] Sweeping k to find optimal number of clusters...")
    metrics_df = evaluate_k_range(x_embed_valid, k_values)

    # We are selecting the optimal k using our composite score (or using a forced override if provided).

    chosen_k = forced_k if forced_k is not None else select_optimal_k(metrics_df)
    print(f"[Task 3.2] Selected optimal k = {chosen_k}")

    # We are running the final K-Means with the chosen k on informative descriptions.
    # We use n_init=20 (more random restarts than the sweep) and max_iter=400
    # to ensure the final clustering is as stable and converged as possible.

    final_km = KMeans(n_clusters=chosen_k, n_init=20, max_iter=400, random_state=RANDOM_STATE)
    labels_valid = final_km.fit_predict(x_embed_valid)

    labels = np.full(len(companies), -1, dtype=int)
    labels[valid_mask] = labels_valid

    # We are building the final output DataFrame with company_name and cluster_label.

    output_df = pd.DataFrame({
        "company_name": companies["company_name"].values,
        "cluster_label": labels,
    })

    # We are building human-readable cluster profiles with top keywords and sample companies.

    profiles_df = build_cluster_profiles(companies, x_tfidf, vectorizer, labels)

    # We are saving all outputs and intermediate files.

    output_path = OUTPUT_DIR / "task3_2_clustering.csv"
    metrics_path = INTERMEDIATE_DIR / "task3_2_k_selection_metrics.csv"
    profiles_path = INTERMEDIATE_DIR / "task3_2_cluster_profiles.csv"
    k_plot_path = INTERMEDIATE_DIR / "task3_2_optimal_k_justification.png"
    vis_plot_path = INTERMEDIATE_DIR / "task3_2_cluster_visualization.png"

    output_df.to_csv(output_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    profiles_df.to_csv(profiles_path, index=False)

    # We are generating the justification plots (Elbow, Silhouette, Davies-Bouldin)
    # and the 2D cluster visualization scatter plot.

    plot_k_justification(metrics_df, chosen_k, k_plot_path)
    plot_clusters_2d(x_embed_valid, labels_valid, chosen_k, vis_plot_path)

    print(f"[Task 3.2] Saved {len(output_df)} rows to {output_path}")
    print(f"[Task 3.2] Saved k metrics to {metrics_path}")
    print(f"[Task 3.2] Saved cluster profiles to {profiles_path}")

    return output_df, metrics_df, profiles_df


if __name__ == "__main__":
    run_task3_2()
