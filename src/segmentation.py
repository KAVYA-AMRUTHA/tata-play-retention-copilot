
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from src.config import CLEAN_DIR, RANDOM_STATE


CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]


def prepare_clustering_data():

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    X = subscribers[CLUSTER_FEATURES].copy()

    assert len(subscribers) == 2400
    assert subscribers["subscriber_id"].is_unique
    assert X.isna().sum().sum() == 0

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return subscribers, X, X_scaled, scaler


def run_kmeans_experiments(X_scaled):

    results = []

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(
                X_scaled, labels
            )
        })

    return pd.DataFrame(results)


def main():

    print("=" * 70)
    print("PART C - K-MEANS CUSTOMER SEGMENTATION")
    print("=" * 70)

    subscribers, X, X_scaled, scaler = (
        prepare_clustering_data()
    )

    print("\nTotal subscribers:", len(subscribers))
    print("Input shape:", X.shape)
    print("Scaled shape:", X_scaled.shape)

    print("\nCLUSTERING FEATURES")
    print("-------------------")

    for feature in CLUSTER_FEATURES:
        print(feature)

    print("\nORIGINAL FEATURE SUMMARY")
    print("------------------------")
    print(X.describe().round(3))

    print("\nSTANDARD SCALER STATISTICS")
    print("--------------------------")

    scaler_stats = pd.DataFrame({
        "Feature": CLUSTER_FEATURES,
        "Mean": scaler.mean_,
        "Scale": scaler.scale_
    })

    print(
        scaler_stats.round(6)
        .to_string(index=False)
    )

    print("\nSTANDARDISATION CHECK")
    print("---------------------")

    print(
        "Scaled means:",
        np.round(X_scaled.mean(axis=0), 6)
    )

    print(
        "Scaled standard deviations:",
        np.round(X_scaled.std(axis=0), 6)
    )

    assert np.allclose(
        X_scaled.mean(axis=0), 0, atol=1e-8
    )

    assert np.allclose(
        X_scaled.std(axis=0), 1, atol=1e-8
    )

    print("\nK-MEANS CONFIGURATION")
    print("---------------------")
    print("K values: 2 to 8")
    print("n_init: 10")
    print("Random state:", RANDOM_STATE)

    results = run_kmeans_experiments(X_scaled)

    print("\nK-MEANS EXPERIMENT RESULTS")
    print("--------------------------")

    print(
        results.round({
            "Inertia": 2,
            "Silhouette": 4
        }).to_string(index=False)
    )

    elbow = results.copy()

    elbow["Inertia Reduction"] = (
        -elbow["Inertia"].diff()
    )

    elbow["Reduction (%)"] = (
        -elbow["Inertia"].pct_change() * 100
    )

    print("\nELBOW ANALYSIS")
    print("--------------")
    print(elbow.round(3).to_string(index=False))

    best = results.loc[
        results["Silhouette"].idxmax()
    ]

    print("\nBEST SILHOUETTE SCORE")
    print("---------------------")
    print("K:", int(best["K"]))
    print("Silhouette:", round(best["Silhouette"], 4))

    print("\nELIGIBLE FINAL CLUSTER COUNTS")
    print("-----------------------------")

    print(
        results[results["K"].isin([3, 4, 5])]
        .round(4)
        .to_string(index=False)
    )

    assert len(results) == 7
    assert np.isfinite(X_scaled).all()
    assert "churned" not in CLUSTER_FEATURES

    print("\nFINAL VALIDATION")
    print("----------------")
    print("2400 subscribers: PASS")
    print("Three clustering features: PASS")
    print("Standardisation: PASS")
    print("Seven K-Means experiments: PASS")
    print("Churn target excluded: PASS")
    print("Missing values: 0")

    print("\nK-MEANS EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
