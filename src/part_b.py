"""Part B: Churn Prediction - Logistic Regression and Random Forest baselines."""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load cleaned subscriber data for churn prediction."""
    df = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    return df


def define_target(df):
    """Define the churn target. Churned=1, Active=0."""
    df = df.copy()
    df["churned"] = (df["churned"] == 1).astype(int)
    return df


def leakage_safe_feature_selection(df):
    """Select features available at 31 March 2026 cutoff, excluding leakage features."""
    forbidden = {"closure_request_logged", "next_cycle_recharge_inr", "churned"}
    all_cols = [c for c in df.columns if c not in forbidden]

    # Required 12 numerical features
    numerical = [
        "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
        "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
        "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"
    ]

    # Required 4 categorical features
    categorical = ["city", "plan_id", "payment_mode", "auto_renew"]

    # Check all required features exist
    missing_numerical = [f for f in numerical if f not in df.columns]
    missing_categorical = [f for f in categorical if f not in df.columns]
    if missing_numerical or missing_categorical:
        missing = missing_numerical + missing_categorical
        raise ValueError(f"Missing required features: {missing}")

    # Do NOT create binned features

    # Combine and return exactly 16 features
    all_required = numerical + categorical
    available = [f for f in all_required if f in df.columns]

    if len(available) != 16:
        raise ValueError(f"Expected exactly 16 features, got {len(available)}")

    return available


def _compute_recharge_features(subscribers, recharges):
    """Compute recharge-derived features at subscriber level.

    Uses clean recharge data from Part A output.
    Observation window: 2025-10-01 through 2026-03-31 inclusive.
    No future-valued features. Pending transactions excluded.

    Parameters
    ----------
    subscribers : DataFrame
        Must contain subscriber_id column
    recharges : DataFrame
        Must contain subscriber_id, recharge_date, status columns

    Returns
    -------
    DataFrame with columns subscriber_id, n_success_6m, n_failed_6m, recency_days
    - One row per input subscriber (preserved count)
    - n_success_6m: integer count of successful recharges in 6-month window (0 if none)
    - n_failed_6m: integer count of failed recharges in window (0 if none)
    - recency_days: days from 2026-03-31 to latest successful recharge;
      NaN if no successful recharge exists
    """
    import warnings
    # Don't suppress warnings - surface real pandas issues

    # Validate required columns in subscribers
    if "subscriber_id" not in subscribers.columns:
        raise ValueError("subscribers DataFrame must contain subscriber_id column")
    if subscribers["subscriber_id"].isna().any():
        raise ValueError("Null subscriber IDs in subscribers DataFrame")
    if subscribers["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate subscriber IDs in subscribers DataFrame")

    # Validate required columns in recharges (duplicates in recharges are EXPECTED)
    if "subscriber_id" not in recharges.columns:
        raise ValueError("recharges DataFrame must contain subscriber_id column")
    if "recharge_date" not in recharges.columns:
        raise ValueError("recharges DataFrame must contain recharge_date column")
    if "status" not in recharges.columns:
        raise ValueError("recharges DataFrame must contain status column")

    # Validate no null subscriber IDs in recharges
    if recharges["subscriber_id"].isna().any():
        raise ValueError("Null subscriber IDs in recharges DataFrame")
    # Note: duplicates in recharges are EXPECTED and handled below

    # Define cutoff and window
    cutoff_date = pd.Timestamp("2026-03-31")
    window_start = pd.Timestamp("2025-10-01")

    # Copy subscribers for result framework
    result = subscribers[["subscriber_id"]].copy()

    # Filter recharges to observation window (inclusive both endpoints)
    # Convert recharge_date to datetime, coercing invalid dates to NaT
    recharges_clean = recharges.copy()
    recharges_clean["recharge_date"] = pd.to_datetime(recharges_clean["recharge_date"], errors="coerce")

    # Filter to observation window (inclusive both endpoints)
    window_mask = (recharges_clean["recharge_date"] >= window_start) & \
                  (recharges_clean["recharge_date"] <= cutoff_date)
    window_recharges = recharges_clean.loc[window_mask].copy()

    # Normalize status with .astype("string").str.strip().str.casefold()
    window_recharges = window_recharges.copy()
    window_recharges["status_normalized"] = window_recharges["status"].astype("string").str.strip().str.casefold()

    # Aggregate success and failed transaction counts by subscriber_id using grouped Series
    success_mask = window_recharges["status_normalized"] == "success"
    success_count = window_recharges.loc[success_mask].groupby("subscriber_id").size()

    failed_mask = window_recharges["status_normalized"] == "failed"
    failed_count = window_recharges.loc[failed_mask].groupby("subscriber_id").size()

    # Calculate latest successful recharge per subscriber using grouped Series
    success_recharges = window_recharges[window_recharges["status_normalized"] == "success"]
    latest_success_by_sub = {}
    if len(success_recharges) > 0:
        latest_success_by_sub = (success_recharges
            .groupby("subscriber_id")["recharge_date"]
            .max()
            .to_dict())

    # Calculate recency: cutoff_date minus latest successful recharge date
    # Preserve NaN for subscribers without a successful recharge
    recency_map = {}
    for sid in latest_success_by_sub:
        recency_map[sid] = (pd.Timestamp("2026-03-31") - latest_success_by_sub[sid]).days

    recency_days = subscribers["subscriber_id"].map(
        lambda sid: recency_map.get(sid, np.nan)
    )

    # Fill n_success_6m via left join on subscriber_id using grouped Series
    result["n_success_6m"] = subscribers["subscriber_id"].map(
        lambda sid: success_count.get(sid, 0)
    )

    # Fill n_failed_6m via left join on subscriber_id
    result["n_failed_6m"] = subscribers["subscriber_id"].map(
        lambda sid: failed_count.get(sid, 0)
    )

    # Fill recency_days
    result["recency_days"] = recency_days

    return result


def train_models(df):
    """Train Logistic Regression and Random Forest models with proper validation."""
    df = define_target(df)

    # Feature selection
    feature_cols = leakage_safe_feature_selection(df)
    X = df[feature_cols].copy()
    y = df["churned"]

    # Identify categorical and numerical features
    categorical_features = ["city", "plan_id", "payment_mode", "auto_renew"]
    numerical_features = [c for c in feature_cols if c not in categorical_features]

    # Train/validation/test split: 60%/20%/20% = 1440/480/480
    # First split: 80% train+val, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # Second split: 75% train, 25% validation of the 80% = 60%/20%/20% overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    # Build preprocessing pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )

    # Logistic Regression with preprocessing
    lr_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", LogisticRegression(random_state=42, max_iter=1000)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_val_proba = lr_pipe.predict_proba(X_val)[:, 1]
    lr_test_proba = lr_pipe.predict_proba(X_test)[:, 1]

    # Random Forest with preprocessing and depth tuning using validation data
    rf_best_depth = 10
    rf_best_val_auc = 0
    for depth in [5, 8, 10, 12, 15, 20]:
        rf_pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("clf", RandomForestClassifier(random_state=42, n_estimators=100, max_depth=depth)),
        ])
        rf_pipe.fit(X_train, y_train)
        val_proba = rf_pipe.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_proba)
        if val_auc > rf_best_val_auc:
            rf_best_val_auc = val_auc
            rf_best_depth = depth

    rf_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", RandomForestClassifier(random_state=42, n_estimators=100, max_depth=rf_best_depth)),
    ])
    rf_pipe.fit(X_train, y_train)
    rf_val_proba = rf_pipe.predict_proba(X_val)[:, 1]
    rf_test_proba = rf_pipe.predict_proba(X_test)[:, 1]

    # Cross-validation on training data
    lr_cv_scores = cross_val_score(lr_pipe, X_train, y_train, cv=5, scoring="roc_auc")
    rf_cv_scores = cross_val_score(rf_pipe, X_train, y_train, cv=5, scoring="roc_auc")

    # Threshold selection on VALIDATION data only
    thresholds = np.linspace(0.1, 0.9, 9)
    lr_threshold_metrics = []
    rf_threshold_metrics = []

    for thr in thresholds:
        lr_val_thr = (lr_val_proba >= thr).astype(int)
        rf_val_thr = (rf_val_proba >= thr).astype(int)

        lr_p, lr_r, lr_f1, _ = precision_recall_fscore_support(y_val, lr_val_thr, average="binary", zero_division=0)
        rf_p, rf_r, rf_f1, _ = precision_recall_fscore_support(y_val, rf_val_thr, average="binary", zero_division=0)

        lr_threshold_metrics.append({
            "threshold": thr,
            "precision": lr_p, "recall": lr_r, "f1": lr_f1
        })
        rf_threshold_metrics.append({
            "threshold": thr,
            "precision": rf_p, "recall": rf_r, "f1": rf_f1
        })

    # Select threshold that maximizes F1 on validation data
    best_lr = max(lr_threshold_metrics, key=lambda x: x["f1"])
    best_rf = max(rf_threshold_metrics, key=lambda x: x["f1"])

    # Evaluate on TEST SET only (never used for threshold selection)
    lr_test_proba = lr_pipe.predict_proba(X_test)[:, 1]
    rf_test_proba = rf_pipe.predict_proba(X_test)[:, 1]

    lr_test_pred = (lr_test_proba >= best_lr["threshold"]).astype(int)
    rf_test_pred = (rf_test_proba >= best_rf["threshold"]).astype(int)

    lr_precision, lr_recall, lr_f1, _ = precision_recall_fscore_support(y_test, lr_test_pred, average="binary", zero_division=0)
    rf_precision, rf_recall, rf_f1, _ = precision_recall_fscore_support(y_test, rf_test_pred, average="binary", zero_division=0)

    lr_auc = roc_auc_score(y_test, lr_test_proba)
    rf_auc = roc_auc_score(y_test, rf_test_proba)

    # Confusion matrices
    lr_cm = confusion_matrix(y_test, lr_test_pred)
    rf_cm = confusion_matrix(y_test, rf_test_pred)

    # Feature importance (from Random Forest on training data)
    rf_pipe_fitted = rf_pipe.named_steps["clf"]
    # Get feature names after one-hot encoding
    cat_encoder = rf_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    all_feature_names = numerical_features + cat_feature_names

    feature_importances = pd.DataFrame({
        "feature": all_feature_names,
        "importance": rf_pipe_fitted.feature_importances_
    }).sort_values("importance", ascending=False)

    results = {
        "logistic_regression": {
            "model": lr_pipe,
            "features": feature_cols,
            "precision": float(lr_precision),
            "recall": float(lr_recall),
            "f1": float(lr_f1),
            "roc_auc": float(lr_auc),
            "confusion_matrix": lr_cm.tolist(),
            "best_threshold": float(best_lr["threshold"]),
            "best_threshold_precision": float(best_lr["precision"]),
            "best_threshold_recall": float(best_lr["recall"]),
        },
        "random_forest": {
            "model": rf_pipe,
            "features": feature_cols,
            "precision": float(rf_precision),
            "recall": float(rf_recall),
            "f1": float(rf_f1),
            "roc_auc": float(rf_auc),
            "confusion_matrix": rf_cm.tolist(),
            "best_threshold": float(best_rf["threshold"]),
            "best_threshold_precision": float(best_rf["precision"]),
            "best_threshold_recall": float(best_rf["recall"]),
        },
        "feature_importances": feature_importances.to_dict(orient="records"),
        "feature_cols": feature_cols,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "X_test_indices": X_test.index.tolist(),
        "y_test": y_test.tolist(),
        "X_test": X_test,
        "y_test_arr": y_test,
    }

    return results


def part_b_run():
    """Execute complete Part B churn prediction pipeline."""
    print("=" * 60)
    print("PART B: Churn Prediction")
    print("=" * 60)

    # Load data
    print("\n--- Loading Data ---")
    df = load_data()
    print(f"Loaded {len(df)} subscriber records")

    # B1: Load clean recharge data and compute derived features
    import os
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clean_recharges_path = os.path.join(BASE_DIR, "data", "clean", "recharges.csv")

    if not os.path.exists(clean_recharges_path):
        raise FileNotFoundError(
            f"Clean recharge data not found at {clean_recharges_path}. "
            "Run Part A first to generate clean data."
        )
    recharges_df = pd.read_csv(clean_recharges_path)

    # Compute recharge-derived features BEFORE feature selection
    recharge_features = _compute_recharge_features(df, recharges_df)

    # Merge features into subscribers DataFrame — one_to_one validation
    original_count = len(df)
    df = df.merge(recharge_features, on="subscriber_id", validate="one_to_one")

    # Verify row count and subscriber uniqueness
    assert len(df) == original_count, f"Subscriber count changed: {len(df)} vs {original_count}"

    # Ensure correct data types
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df["recency_days"] = df["recency_days"].astype(float)  # Keeps NaN for no qualifying recharge

    # Define target
    print("\n--- Target Definition ---")
    df = define_target(df)
    churn_rate = df["churned"].mean() * 100
    print(f"Churn rate: {churn_rate:.2f}%")

    # Feature selection using updated function
    print("\n--- Leakage-Safe Feature Selection ---")
    feature_cols = leakage_safe_feature_selection(df)
    print(f"Selected {len(feature_cols)} features (no leakage)")
    print(f"Features: {feature_cols}")

    # Train models
    print("\n--- Model Training ---")
    results = train_models(df)

    # Print results
    print("\n--- Model Evaluation ---")
    for name, res in results.items():
        if name in ["logistic_regression", "random_forest"]:
            print(f"\n{name.upper()}:")
            print(f"  Precision: {res['precision']:.4f}")
            print(f"  Recall: {res['recall']:.4f}")
            print(f"  F1: {res['f1']:.4f}")
            print(f"  ROC-AUC: {res['roc_auc']:.4f}")
            print(f"  Best threshold: {res['best_threshold']:.4f}")
            print(f"  Best threshold Prec: {res['best_threshold_precision']:.4f}, Rec: {res['best_threshold_recall']:.4f}")
            print(f"  Confusion matrix:\n{np.array(res['confusion_matrix'])}")

    # Feature importances
    print("\n--- Feature Importances (Random Forest) ---")
    fi_df = pd.DataFrame(results["feature_importances"])
    print(fi_df.head(10))

    # Save model and evaluation results
    print("\n--- Saving Model and Results ---")
    joblib.dump(results["logistic_regression"]["model"], os.path.join(OUTPUT_DIR, "churn_model.joblib"))
    # label_encoders are in the pipeline; save the preprocessor
    preprocessor = results["logistic_regression"]["model"].named_steps["preprocessor"]
    joblib.dump(preprocessor, os.path.join(OUTPUT_DIR, "label_encoders.joblib"))

    # Save test scores - subscriber-level with churn_probability
    # Using Logistic Regression probabilities for test set
    X_test = results["X_test"]
    y_test_arr = results["y_test_arr"]
    lr_proba_test = results["logistic_regression"]["model"].predict_proba(X_test)[:, 1]
    test_scores = pd.DataFrame({
        "subscriber_id": df.iloc[X_test.index]["subscriber_id"],
        "churn_probability": lr_proba_test,
        "churned": y_test_arr.values
    })
    scores_path = os.path.join(OUTPUT_DIR, "test_scores.csv")
    test_scores.to_csv(scores_path, index=False)
    print(f"Saved test_scores.csv with {len(test_scores)} subscriber-level rows")

    print("\n" + "=" * 60)
    print("Part B complete.")
    print("=" * 60)


if __name__ == "__main__":
    part_b_run()