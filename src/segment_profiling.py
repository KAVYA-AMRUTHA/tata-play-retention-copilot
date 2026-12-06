
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans

from src.config import OUTPUT_DIR, RANDOM_STATE

from src.segmentation import (
    CLUSTER_FEATURES,
    prepare_clustering_data
)


FINAL_K = 4


def main():

    print("=" * 70)
    print("PART C - SEGMENT PROFILING AND ASSIGNMENT")
    print("=" * 70)

    subscribers, X, X_scaled, scaler = (
        prepare_clustering_data()
    )

    # Fit final K-Means model

    kmeans = KMeans(
        n_clusters=FINAL_K,
        n_init=10,
        random_state=RANDOM_STATE
    )

    labels = kmeans.fit_predict(X_scaled)

    subscribers["segment_id"] = labels

    print("\nFINAL CLUSTER CONFIGURATION")
    print("---------------------------")

    print("Selected K:", FINAL_K)
    print("Total subscribers:", len(subscribers))
    print("Inertia:", round(kmeans.inertia_, 4))

    # Profile clusters using original feature values

    profiles = subscribers.groupby(
        "segment_id"
    ).agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=(
            "hours_watched_per_week", "mean"
        ),
        mean_monthly_recharge=(
            "monthly_recharge_inr", "mean"
        ),
        churn_rate=("churned", "mean")
    )

    profiles["churn_rate_pct"] = (
        profiles["churn_rate"] * 100
    )

    print("\nRAW SEGMENT PROFILES")
    print("---------------------")

    print(profiles.round(4).to_string())

    # Identify mandatory business segments

    premium_id = int(
        profiles["mean_monthly_recharge"].idxmax()
    )

    at_risk_id = int(
        profiles["churn_rate"].idxmax()
    )

    assert premium_id != at_risk_id

    remaining_ids = [
        int(i)
        for i in profiles.index
        if i not in [premium_id, at_risk_id]
    ]

    budget_id = int(
        profiles.loc[remaining_ids]
        ["mean_monthly_recharge"]
        .idxmin()
    )

    regular_id = next(
        i for i in remaining_ids
        if i != budget_id
    )

    segment_names = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        budget_id: "Budget",
        regular_id: "Regular"
    }

    segment_actions = {
        "Premium":
            "Provide loyalty benefits and premium offers.",

        "At-Risk":
            "Contact proactively and resolve service concerns.",

        "Budget":
            "Recommend affordable plans and suitable recharge options.",

        "Regular":
            "Provide personalised engagement and relevant content offers."
    }

    subscribers["segment_name"] = (
        subscribers["segment_id"].map(segment_names)
    )

    profiles["segment_name"] = (
        profiles.index.map(segment_names)
    )

    profiles["recommended_action"] = (
        profiles["segment_name"].map(segment_actions)
    )

    print("\nNAMED SEGMENT PROFILES")
    print("-----------------------")

    profile_columns = [
        "segment_name",
        "size",
        "mean_tenure",
        "mean_weekly_hours",
        "mean_monthly_recharge",
        "churn_rate_pct"
    ]

    print(
        profiles[profile_columns]
        .round(3)
        .to_string()
    )

    print("\nRECOMMENDED BUSINESS ACTIONS")
    print("-----------------------------")

    for segment_id, row in profiles.iterrows():

        print(
            f"Segment {segment_id} - "
            f"{row['segment_name']}: "
            f"{row['recommended_action']}"
        )

    print("\nPremium segment ID:", premium_id)
    print("At-Risk segment ID:", at_risk_id)

    print(
        "\nCluster numbers are arbitrary labels, "
        "not rankings."
    )

    print(
        "Churn labels were used only for profiling, "
        "not for clustering."
    )

    # Display scaled centroids

    centroids = kmeans.cluster_centers_

    centroid_df = pd.DataFrame(
        centroids,
        columns=CLUSTER_FEATURES
    )

    centroid_df.insert(
        0,
        "segment_name",
        centroid_df.index.map(segment_names)
    )

    print("\nSCALED CLUSTER CENTROIDS")
    print("-------------------------")

    print(
        centroid_df.round(6).to_string()
    )

    # Display centroids in original units

    original_centroids = pd.DataFrame(
        scaler.inverse_transform(centroids),
        columns=CLUSTER_FEATURES
    )

    original_centroids.insert(
        0,
        "segment_name",
        original_centroids.index.map(segment_names)
    )

    print("\nCENTROIDS IN ORIGINAL UNITS")
    print("----------------------------")

    print(
        original_centroids.round(4).to_string()
    )

    # Manual assignment of new subscriber

    new_subscriber = pd.DataFrame([{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520
    }])

    print("\nNEW SUBSCRIBER")
    print("--------------")

    print(
        new_subscriber.to_string(index=False)
    )

    # Manually apply StandardScaler formula

    manual_scaled = (
        new_subscriber.to_numpy()[0]
        - scaler.mean_
    ) / scaler.scale_

    sklearn_scaled = scaler.transform(
        new_subscriber
    )[0]

    assert np.allclose(
        manual_scaled,
        sklearn_scaled
    )

    print("\nMANUAL STANDARDISATION")
    print("-----------------------")

    for i, feature in enumerate(CLUSTER_FEATURES):

        value = new_subscriber.iloc[0, i]

        print(
            f"{feature}: "
            f"({value} - {scaler.mean_[i]:.6f}) "
            f"/ {scaler.scale_[i]:.6f} "
            f"= {manual_scaled[i]:.6f}"
        )

    # Calculate Euclidean distance manually

    distance_results = []

    print("\nMANUAL EUCLIDEAN DISTANCES")
    print("---------------------------")

    for segment_id, centroid in enumerate(centroids):

        differences = manual_scaled - centroid

        squared_differences = differences ** 2

        squared_sum = squared_differences.sum()

        distance = np.sqrt(squared_sum)

        distance_results.append({
            "segment_id": segment_id,
            "segment_name": segment_names[segment_id],
            "distance": distance
        })

        print(
            f"\nSegment {segment_id} "
            f"({segment_names[segment_id]})"
        )

        print(
            "Squared differences:",
            np.round(squared_differences, 6)
        )

        print(
            "Sum of squared differences:",
            round(squared_sum, 6)
        )

        print(
            "Euclidean distance:",
            round(distance, 6)
        )

    distances_df = pd.DataFrame(
        distance_results
    ).sort_values("distance")

    print("\nDISTANCE RANKING")
    print("----------------")

    print(
        distances_df.round(6)
        .to_string(index=False)
    )

    manual_assignment = int(
        distances_df.iloc[0]["segment_id"]
    )

    predicted_assignment = int(
        kmeans.predict(
            sklearn_scaled.reshape(1, -1)
        )[0]
    )

    print("\nASSIGNMENT VERIFICATION")
    print("------------------------")

    print("Manual segment ID:", manual_assignment)

    print(
        "K-Means predicted segment ID:",
        predicted_assignment
    )

    print(
        "Assigned segment:",
        segment_names[manual_assignment]
    )

    print(
        "Nearest distance:",
        round(distances_df.iloc[0]["distance"], 6)
    )

    print(
        "Second nearest distance:",
        round(distances_df.iloc[1]["distance"], 6)
    )

    assert manual_assignment == predicted_assignment

    print("Manual assignment matches prediction: PASS")

    # Generate required segments.csv

    segments = subscribers[[
        "subscriber_id",
        "segment_id",
        "segment_name"
    ]].copy()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = OUTPUT_DIR / "segments.csv"

    segments.to_csv(
        output_path,
        index=False
    )

    print("\nSEGMENTS CSV GENERATED")
    print("-----------------------")

    print("Path:", output_path)
    print("Shape:", segments.shape)
    print("Columns:", segments.columns.tolist())

    print("\nFIRST 10 SEGMENT ASSIGNMENTS")
    print("-----------------------------")

    print(
        segments.head(10).to_string(index=False)
    )

    print("\nSEGMENT DISTRIBUTION")
    print("---------------------")

    print(
        segments["segment_name"].value_counts()
    )

    # Verify saved file

    saved_segments = pd.read_csv(output_path)

    assert saved_segments.shape == (2400, 3)

    assert saved_segments.columns.tolist() == [
        "subscriber_id",
        "segment_id",
        "segment_name"
    ]

    assert saved_segments["subscriber_id"].is_unique

    assert saved_segments.isna().sum().sum() == 0

    assert saved_segments["segment_id"].nunique() == 4

    assert saved_segments["segment_name"].nunique() == 4

    assert profiles["size"].sum() == 2400

    assert "Premium" in segment_names.values()

    assert "At-Risk" in segment_names.values()

    assert "churned" not in CLUSTER_FEATURES

    print("\nFINAL VALIDATION")
    print("----------------")

    print("2400 subscriber assignments: PASS")
    print("Four customer segments: PASS")
    print("Premium segment identified: PASS")
    print("At-Risk segment identified: PASS")
    print("Manual Euclidean assignment: PASS")
    print("K-Means prediction agreement: PASS")
    print("Required CSV columns: PASS")
    print("Unique subscriber IDs: PASS")
    print("Missing values: 0")
    print("Churn target excluded from clustering: PASS")

    print(
        "\nALL SEGMENT PROFILING CHECKS PASSED"
    )


if __name__ == "__main__":
    main()
