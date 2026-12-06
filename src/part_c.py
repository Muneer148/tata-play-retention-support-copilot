"""Part C: Segmentation and Revenue at Risk - K-means clustering and revenue analysis."""

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load cleaned data for segmentation."""
    df = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    return df


def load_part_b_outputs():
    """Load Part B model outputs."""
    churn_model = joblib.load(os.path.join(BASE_DIR, "outputs", "churn_model.joblib"))
    test_scores = pd.read_csv(os.path.join(BASE_DIR, "outputs", "test_scores.csv"))
    label_encoders = joblib.load(os.path.join(BASE_DIR, "outputs", "label_encoders.joblib"))
    return churn_model, test_scores, label_encoders


def _compute_recharge_features(subscribers, recharges):
    """
    Compute recharge-derived features at subscriber level (copied from Part B to avoid import dependency).
    Observation window: 2025-10-01 through 2026-03-31 inclusive.
    """
    # Validate required columns
    if "subscriber_id" not in subscribers.columns:
        raise ValueError("subscribers DataFrame must contain subscriber_id column")
    if "subscriber_id" not in recharges.columns:
        raise ValueError("recharges DataFrame must contain subscriber_id column")
    if "recharge_date" not in recharges.columns:
        raise ValueError("recharges DataFrame must contain recharge_date column")
    if "status" not in recharges.columns:
        raise ValueError("recharges DataFrame must contain status column")

    cutoff_date = pd.Timestamp("2026-03-31")
    window_start = pd.Timestamp("2025-10-01")

    result = subscribers[["subscriber_id"]].copy()

    recharges_clean = recharges.copy()
    recharges_clean["recharge_date"] = pd.to_datetime(recharges_clean["recharge_date"], errors="coerce")

    window_mask = (recharges_clean["recharge_date"] >= window_start) & \
                  (recharges_clean["recharge_date"] <= cutoff_date)
    window_recharges = recharges_clean.loc[window_mask].copy()

    window_recharges = window_recharges.copy()
    window_recharges["status_normalized"] = window_recharges["status"].astype("string").str.strip().str.casefold()

    success_mask = window_recharges["status_normalized"] == "success"
    success_count = window_recharges.loc[success_mask].groupby("subscriber_id").size()

    failed_mask = window_recharges["status_normalized"] == "failed"
    failed_count = window_recharges.loc[failed_mask].groupby("subscriber_id").size()

    success_recharges = window_recharges[window_recharges["status_normalized"] == "success"]
    latest_success_by_sub = {}
    if len(success_recharges) > 0:
        latest_success_by_sub = (success_recharges
            .groupby("subscriber_id")["recharge_date"]
            .max()
            .to_dict())

    recency_map = {}
    for sid in latest_success_by_sub:
        recency_map[sid] = (pd.Timestamp("2026-03-31") - latest_success_by_sub[sid]).days

    recency_days = subscribers["subscriber_id"].map(
        lambda sid: recency_map.get(sid, np.nan)
    )

    result["n_success_6m"] = subscribers["subscriber_id"].map(
        lambda sid: success_count.get(sid, 0)
    )
    result["n_failed_6m"] = subscribers["subscriber_id"].map(
        lambda sid: failed_count.get(sid, 0)
    )
    result["recency_days"] = recency_days

    return result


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


def find_optimal_k(X_scaled, max_k=8):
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


def train_next_recharge_model(df):
    """Train and evaluate a Ridge model for next-cycle recharge amount.

    The target is next_cycle_recharge_inr, which is only observed for
    subscribers who remained active. Current monthly recharge is an input
    feature, not the target. A held-out split is used for an honest metric;
    the final model is then refit on all eligible rows for scoring.
    """
    target = "next_cycle_recharge_inr"
    if target not in df.columns:
        raise ValueError(f"Required regression target '{target}' is missing")

    features = [
        "tenure_months", "hours_watched_per_week", "monthly_recharge_inr",
        "add_on_count", "hd_hours_per_week", "sports_hours_per_week",
        "channels_watched", "support_calls_90d"
    ]
    features = [feature for feature in features if feature in df.columns]
    if not features:
        raise ValueError("No usable features available for next-recharge model")

    eligible = df.loc[df[target].notna()].copy()
    if "churned" in eligible.columns:
        eligible = eligible.loc[eligible["churned"] == 0].copy()
    if len(eligible) < 10:
        raise ValueError("At least 10 eligible next-cycle recharge records are required")

    X = eligible[features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(eligible[target], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Evaluate on a held-out set using training-only imputation/scaling.
    evaluation_medians = X_train.median().fillna(0)
    X_train_eval = X_train.fillna(evaluation_medians)
    X_test_eval = X_test.fillna(evaluation_medians)
    evaluation_scaler = StandardScaler()
    X_train_scaled = evaluation_scaler.fit_transform(X_train_eval)
    X_test_scaled = evaluation_scaler.transform(X_test_eval)
    evaluation_model = Ridge(alpha=1.0)
    evaluation_model.fit(X_train_scaled, y_train)
    test_predictions = evaluation_model.predict(X_test_scaled)

    metrics = {
        "target": target,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae": float(mean_absolute_error(y_test, test_predictions)),
        "r2": float(r2_score(y_test, test_predictions)) if len(y_test) > 1 else None,
        "note": "Held-out metrics; final scoring model is refit on all eligible rows."
    }

    # Refit the scoring model on all eligible observations.
    imputation_values = X.median().fillna(0)
    X_all = X.fillna(imputation_values)
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)
    model = Ridge(alpha=1.0)
    model.fit(X_all_scaled, y)

    return model, scaler, features, imputation_values.to_dict(), metrics


def predict_next_recharge(df, ridge_model, scaler, features, imputation_values):
    """Predict potential next-cycle recharge amount for every subscriber."""
    df = df.copy()
    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(pd.Series(imputation_values))
    X_scaled = scaler.transform(X)
    # For churned subscribers this is a counterfactual estimate, not observed revenue.
    df["predicted_next_recharge_inr"] = np.maximum(ridge_model.predict(X_scaled), 0)
    return df


def revenue_at_risk(df, profiles):
    """Estimate revenue at risk using churn probability and predicted next recharge."""
    risk_df = df.copy()

    # Retention prioritization must use model probabilities, never observed
    # churn labels or cluster-level historical churn rates as a substitute.
    if "churn_probability" not in risk_df.columns:
        raise ValueError("Model churn probabilities are required before estimating revenue at risk")
    probabilities = pd.to_numeric(risk_df["churn_probability"], errors="coerce")
    if probabilities.isna().any() or not probabilities.between(0, 1).all():
        raise ValueError("Every subscriber must have a valid churn probability between 0 and 1")
    risk_df["churn_probability"] = probabilities

    # Use predicted next recharge
    if "predicted_next_recharge_inr" not in risk_df.columns:
        raise ValueError("predicted_next_recharge_inr not found. Train next recharge model first.")

    # Calculate revenue at risk
    risk_df["revenue_at_risk"] = risk_df["churn_probability"] * risk_df["predicted_next_recharge_inr"]

    # Assign risk bands
    risk_df["risk_band"] = "Low"
    risk_df.loc[risk_df["churn_probability"] > 0.25, "risk_band"] = "High"
    risk_df.loc[(risk_df["churn_probability"] > 0.10) & (risk_df["churn_probability"] <= 0.25), "risk_band"] = "Medium"

    return risk_df


def part_c_run():
    """Execute complete Part C segmentation and revenue at risk pipeline."""
    print("=" * 60)
    print("PART C: Segmentation and Revenue at Risk")
    print("=" * 60)

    # Load data
    print("\n--- Loading Data ---")
    df = load_data()
    print(f"Loaded {len(df)} subscriber records")

    # Compute recharge-derived features (same logic as Part B) for the full subscriber base
    print("\n--- Computing Recharge Features ---")
    import os
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clean_recharges_path = os.path.join(BASE_DIR, "data", "clean", "recharges.csv")
    if os.path.exists(clean_recharges_path):
        recharges_df = pd.read_csv(clean_recharges_path)
        recharge_features = _compute_recharge_features(df, recharges_df)
        original_count = len(df)
        df = df.merge(recharge_features, on="subscriber_id", validate="one_to_one")
        assert len(df) == original_count, f"Subscriber count changed: {len(df)} vs {original_count}"
        df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
        df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
        df["recency_days"] = df["recency_days"].astype(float)
        print(f"Added 3 recharge-derived features: n_success_6m, n_failed_6m, recency_days")
    else:
        print(f"Warning: Clean recharge data not found at {clean_recharges_path}. Using zeros for recharge features.")
        df["n_success_6m"] = 0
        df["n_failed_6m"] = 0
        df["recency_days"] = np.nan

    # Load Part B outputs (churn probabilities)
    print("\n--- Loading Part B Outputs ---")
    try:
        churn_model, test_scores, label_encoders = load_part_b_outputs()
        print(f"Loaded Part B outputs: {len(test_scores)} test scores")
        # Merge held-out test scores without allowing duplicate subscriber rows.
        if test_scores["subscriber_id"].duplicated().any():
            raise ValueError("Duplicate subscriber IDs in Part B test_scores.csv")
        df = df.merge(
            test_scores[["subscriber_id", "churn_probability"]],
            on="subscriber_id",
            how="left",
            validate="one_to_one"
        )
        # Predict probabilities for subscribers not present in the held-out test file.
        test_subs = set(test_scores["subscriber_id"])
        train_subs = df[~df["subscriber_id"].isin(test_subs)]
        if len(train_subs) > 0:
            # Generate churn probabilities for training subscribers using the trained model
            # Get the feature columns used during training from the fitted model.
            # The logistic regression model has a preprocessor step
            lr_model = churn_model
            # Prepare features for training subscribers using the same feature engineering
            # The model expects the same 16 features as Part B (12 numerical + 4 categorical)
            feature_cols = lr_model.named_steps["preprocessor"].feature_names_in_.tolist()
            X_train_subs = train_subs[feature_cols].copy()
            # Predict probabilities (positive class = 1) - pipeline handles preprocessing
            train_probs = lr_model.predict_proba(X_train_subs)[:, 1]
            # Assign back to the dataframe
            df.loc[train_subs.index, "churn_probability"] = train_probs
            print(f"Generated churn probabilities for {len(train_subs)} training subscribers")
    except Exception as e:
        print(f"Warning: Could not load Part B outputs or generate probabilities: {e}")
        test_scores = pd.DataFrame()

    if "churn_probability" not in df.columns:
        raise ValueError("Part B did not provide churn probabilities; cannot calculate retention risk")
    probabilities = pd.to_numeric(df["churn_probability"], errors="coerce")
    if probabilities.isna().any() or not probabilities.between(0, 1).all():
        raise ValueError("Part C could not produce a valid churn probability for every subscriber")
    df["churn_probability"] = probabilities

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

    # Train and evaluate next-cycle recharge prediction model
    print("\n--- Next Recharge Prediction Model ---")
    ridge_model, ridge_scaler, ridge_features, ridge_imputation_values, regression_metrics = train_next_recharge_model(df)
    df = predict_next_recharge(df, ridge_model, ridge_scaler, ridge_features, ridge_imputation_values)
    metrics_path = os.path.join(OUTPUT_DIR, "next_recharge_model_metrics.json")
    import json
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(regression_metrics, metrics_file, indent=2)
    print(f"Held-out MAE: INR {regression_metrics['mae']:.2f}; R2: {regression_metrics['r2']}")
    print(f"Trained Ridge regression model with features: {ridge_features}")

    # Revenue at risk
    print("\n--- Revenue at Risk Estimation ---")
    risk_df = revenue_at_risk(df, profiles)

    # Add segment names to risk_df
    cluster_to_segment = {p["cluster_id"]: p["name"] for p in profiles}
    risk_df["segment"] = risk_df["cluster"].map(cluster_to_segment)

    # Save segments.csv
    print("\n--- Saving Segments ---")
    segments_df = df[["subscriber_id", "cluster"]].copy()
    segments_df["segment"] = df["cluster"].map(cluster_to_segment)
    segments_df["retention_priority"] = risk_df["risk_band"]
    segments_path = os.path.join(OUTPUT_DIR, "segments.csv")
    segments_df.to_csv(segments_path, index=False)
    print(f"Saved {segments_path}")

    # Save retention_priority.csv
    print("\n--- Saving Retention Priority ---")
    priority_df = risk_df[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
                           "revenue_at_risk", "segment", "churned"]].copy()
    priority_path = os.path.join(OUTPUT_DIR, "retention_priority.csv")
    priority_df.to_csv(priority_path, index=False)
    print(f"Saved {priority_path}")

    # Save models
    print("\n--- Saving Models ---")
    joblib.dump(kmeans, os.path.join(OUTPUT_DIR, "kmeans_model.joblib"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.joblib"))
    joblib.dump(ridge_model, os.path.join(OUTPUT_DIR, "ridge_model.joblib"))
    joblib.dump(ridge_scaler, os.path.join(OUTPUT_DIR, "ridge_scaler.joblib"))
    joblib.dump(ridge_imputation_values, os.path.join(OUTPUT_DIR, "ridge_imputation_values.joblib"))

    print("\n" + "=" * 60)
    print("Part C complete.")
    print("=" * 60)


if __name__ == "__main__":
    part_c_run()