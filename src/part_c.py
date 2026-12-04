"""Part C: Segmentation and Revenue at Risk - K-means clustering and revenue analysis."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load cleaned data for segmentation."""
    df = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    return df


def prepare_features(df):
    """Prepare features for K-means: tenure, viewing hours, monthly recharge."""
    df = df.copy()

    # Select and normalize features
    X = df[["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]].copy()

    # Handle missing values
    X = X.fillna({
        "tenure_months": X["tenure_months"].median(),
        "hours_watched_per_week": X["hours_watched_per_week"].median(),
        "monthly_recharge_inr": X["monthly_recharge_inr"].median(),
    })

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def find_optimal_k(X_scaled, max_k=10):
    """Find optimal K using silhouette score."""
    silhouette_scores = []
    K_range = range(2, max_k + 1)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        silhouette_avg = silhouette_score(X_scaled, labels)
        silhouette_scores.append(silhouette_avg)
        print(f"K={k}: Silhouette score = {silhouette_avg:.4f}")

    # Choose K with highest silhouette score
    optimal_k = K_range[np.argmax(silhouette_scores)]
    print(f"\nOptimal K: {optimal_k} (silhouette score: {max(silhouette_scores):.4f})")
    return optimal_k, silhouette_scores


def assign_clusters(df, X_scaled, optimal_k):
    """Assign subscribers to clusters."""
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df = df.copy()
    df["cluster"] = kmeans.fit_predict(X_scaled)
    return df, kmeans


def profile_clusters(df):
    """Profile each cluster with meaningful names and statistics."""
    profiles = []
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_data = df[df["cluster"] == cluster_id]
        profile = {
            "cluster_id": cluster_id,
            "size": len(cluster_data),
            "size_percent": len(cluster_data) / len(df) * 100,
            "avg_tenure": cluster_data["tenure_months"].mean(),
            "avg_monthly_recharge": cluster_data["monthly_recharge_inr"].mean(),
            "avg_hours_watched": cluster_data["hours_watched_per_week"].mean(),
            "churn_rate": cluster_data["churned"].mean() * 100,
            "avg_add_ons": cluster_data["add_on_count"].mean() if "add_on_count" in df.columns else 0,
        }
        profiles.append(profile)

    # Assign meaningful names based on characteristics
    for p in profiles:
        tenure = p["avg_tenure"]
        recharge = p["avg_monthly_recharge"]
        hours = p["avg_hours_watched"]
        churn = p["churn_rate"]

        # Name clusters based on tenure, value, and engagement
        if tenure < 6:
            if churn > 25:
                p["name"] = "New Churners"
            else:
                p["name"] = "New Subscribers"
        elif tenure < 12:
            if recharge > 500:
                if hours > 30:
                    p["name"] = "Engaged Mid-Term"
                else:
                    p["name"] = "Value Mid-Term"
            else:
                p["name"] = "At-Risk Mid-Term"
        else:  # tenure >= 12
            if recharge > 600:
                if hours > 40:
                    p["name"] = "Loyal Power Users"
                else:
                    p["name"] = "Loyal Light Users"
            elif churn > 15:
                p["name"] = "Churning Long-Term"
            else:
                p["name"] = "Stable Long-Term"

    return profiles


def revenue_at_risk(df, profiles):
    """Estimate revenue at risk using churn probability and expected recharge."""
    risk_df = df.copy()

    # Assign risk band based on cluster churn rate
    cluster_churn = df.groupby("cluster")["churned"].mean()

    risk_df["risk_band"] = "Low"
    for cluster_id, churn_rate in cluster_churn.items():
        if churn_rate > 0.25:
            risk_df.loc[df["cluster"] == cluster_id, "risk_band"] = "High"
        elif churn_rate > 0.10:
            risk_df.loc[df["cluster"] == cluster_id, "risk_band"] = "Medium"

    # Calculate expected revenue at risk
    # For each high/medium risk subscriber, expected at-risk revenue = monthly_recharge_inr * churn_probability
    risk_df["expected_monthly_revenue"] = risk_df["monthly_recharge_inr"]

    # Revenue at risk = sum of (monthly_revenue * churn_probability) for high/medium risk
    revenue_at_risk_high = risk_df[risk_df["risk_band"] == "High"]["expected_monthly_revenue"].sum()
    revenue_at_risk_medium = risk_df[risk_df["risk_band"] == "Medium"]["expected_monthly_revenue"].sum()
    revenue_at_risk_low = risk_df[risk_df["risk_band"] == "Low"]["expected_monthly_revenue"].sum()
    total_revenue = risk_df["expected_monthly_revenue"].sum()

    summary = {
        "total_monthly_revenue": total_revenue,
        "revenue_at_risk_high": revenue_at_risk_high,
        "revenue_at_risk_medium": revenue_at_risk_medium,
        "revenue_at_risk_low": revenue_at_risk_low,
        "total_revenue_at_risk": revenue_at_risk_high + revenue_at_risk_medium,
        "pct_revenue_at_risk": (revenue_at_risk_high + revenue_at_risk_medium) / total_revenue * 100 if total_revenue > 0 else 0,
    }

    return risk_df, summary


def part_c_run():
    """Execute complete Part C segmentation and revenue at risk pipeline."""
    print("=" * 60)
    print("PART C: Segmentation and Revenue at Risk")
    print("=" * 60)

    # Load data
    print("\n--- Loading Data ---")
    df = load_data()
    print(f"Loaded {len(df)} subscriber records")

    # Prepare features
    print("\n--- Feature Preparation ---")
    X_scaled, scaler = prepare_features(df)
    print(f"Features: tenure_months, hours_watched_per_week, monthly_recharge_inr")
    print(f"Data shape: {X_scaled.shape}")

    # Find optimal K
    print("\n--- Optimal K Selection ---")
    optimal_k, silhouette_scores = find_optimal_k(X_scaled, max_k=8)

    # Assign clusters
    print("\n--- Cluster Assignment ---")
    df, kmeans = assign_clusters(df, X_scaled, optimal_k)
    print(f"Assigned {len(df)} subscribers to {optimal_k} clusters")

    # Profile clusters
    print("\n--- Cluster Profiling ---")
    profiles = profile_clusters(df)
    for p in profiles:
        print(f"  {p['name']} (Cluster {p['cluster_id']}): "
              f"n={p['size']} ({p['size_percent']:.1f}%), "
              f"tenure={p['avg_tenure']:.1f}mo, "
              f"recharge=INR{p['avg_monthly_recharge']:.0f}/mo, "
              f"hours={p['avg_hours_watched']:.1f}/wk, "
              f"churn={p['churn_rate']:.1f}%")

    # Revenue at risk
    print("\n--- Revenue at Risk Estimation ---")
    risk_df, revenue_summary = revenue_at_risk(df, profiles)

    print(f"  Total monthly revenue: INR{revenue_summary['total_monthly_revenue']:,.0f}")
    print(f"  Revenue at risk (High): INR{revenue_summary['revenue_at_risk_high']:,.0f}")
    print(f"  Revenue at risk (Medium): INR{revenue_summary['revenue_at_risk_medium']:,.0f}")
    print(f"  Revenue at risk (Low): INR{revenue_summary['revenue_at_risk_low']:,.0f}")
    print(f"  Total at risk: INR{revenue_summary['total_revenue_at_risk']:,.0f}")
    print(f"  % of total revenue at risk: {revenue_summary['pct_revenue_at_risk']:.1f}%")

    # Save segments.csv
    print("\n--- Saving Segments ---")
    segments_df = df[["subscriber_id", "cluster", "risk_band"]].copy()
    segments_df.columns = ["subscriber_id", "segment", "retention_priority"]
    segments_path = os.path.join(OUTPUT_DIR, "segments.csv")
    segments_df.to_csv(segments_path, index=False)
    print(f"Saved {segments_path}")

    # Save retention_priority.csv
    print("\n--- Saving Retention Priority ---")
    priority_df = df[["subscriber_id", "risk_band", "churned"]].copy()
    priority_df.columns = ["subscriber_id", "retention_priority", "actual_churn"]
    priority_path = os.path.join(OUTPUT_DIR, "retention_priority.csv")
    priority_df.to_csv(priority_path, index=False)
    print(f"Saved {priority_path}")

    # Save scaler and kmeans model
    print("\n--- Saving Models ---")
    joblib.dump(kmeans, os.path.join(OUTPUT_DIR, "kmeans_model.joblib"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))

    print("\n" + "=" * 60)
    print("Part C complete.")
    print("=" * 60)


if __name__ == "__main__":
    part_c_run()