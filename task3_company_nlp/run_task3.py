# Here, we are creating the main entry point that runs both Task 3.1 and Task 3.2 in sequence.
# We can run this single file to execute the entire Task 3 pipeline end-to-end.

from task3_1_classification import run_task3_1
from task3_2_clustering import run_task3_2


def main() -> None:

    # ---- Running Task 3.1: Company Industry Classification ----

    print("=" * 60)
    print("Running Task 3.1: Company Industry Classification")
    print("=" * 60)

    _, detailed_df, dist_df = run_task3_1()

    # We are printing the top 10 industry distribution to quickly verify the results look reasonable.

    print("\nTop 10 Assigned Industries:")
    print(dist_df.head(10).to_string(index=False))

    # We are printing the first 10 company predictions so we can spot-check them.

    print("\nSample Predictions (First 10 Companies):")
    print(detailed_df[["company_name", "industry_segment", "confidence_score", "margin"]].head(10).to_string(index=False))

    # ---- Running Task 3.2: Company Description Clustering ----

    print("\n" + "=" * 60)
    print("Running Task 3.2: Company Description Clustering")
    print("=" * 60)

    _, metrics_df, profiles_df = run_task3_2()

    # We are printing cluster profiles so we can verify each cluster has a coherent theme.

    print("\nCluster Profiles:")
    print(profiles_df[["cluster_label", "company_count", "percentage", "top_keywords"]].to_string(index=False))


if __name__ == "__main__":
    main()
