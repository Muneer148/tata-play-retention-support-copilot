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
    forbidden = {"closure_request_logged", "next_cycle_recharge_inr"}
    all_cols = [c for c in df.columns if c not in forbidden and c != "churned"]

    # These features are available at observation cutoff (31 March 2026):
    # - plan_id (categorical)
    # - tenure_months
    # - age
    # - payment_mode
    # - auto_renew
    # - add_on_count
    # - hours_watched_per_week
    # - hd_hours_per_week
    # - sports_hours_per_week
    # - channels_watched
    # - support_calls_90d
    # - city

    # Remove features that wouldn't be available at cutoff
    # next_cycle_recharge_inr is future-valued (leakage) - already excluded
    # closure_request_logged is also leakage - already excluded

    # Create tenure bins and age bins for model input
    df = df.copy()
    df["tenure_binned"] = pd.cut(df["tenure_months"], bins=[0, 6, 12, 24, 48, 100], labels=[1, 2, 3, 4, 5])
    df["age_binned"] = pd.cut(df["age"], bins=[18, 25, 35, 45, 55, 70], labels=[1, 2, 3, 4, 5])

    selected_features = [
        "plan_id",
        "tenure_months",
        "age",
        "payment_mode",
        "auto_renew",
        "add_on_count",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "city",
        "tenure_binned",
        "age_binned",
    ]

    # Only keep features that exist in the dataframe
    available = [f for f in selected_features if f in df.columns]
    removed = set(selected_features) - set(available)
    if removed:
        print(f"Removed features not in dataset: {removed}")

    return [f for f in available if f not in forbidden]


def train_models(df):
    """Train Logistic Regression and Random Forest models."""
    df = define_target(df)

    # Feature selection
    feature_cols = leakage_safe_feature_selection(df)
    X = df[feature_cols].copy()
    y = df["churned"]

    # Encode categorical features
    le_plan = LabelEncoder()
    le_payment = LabelEncoder()
    le_auto = LabelEncoder()
    le_city = LabelEncoder()

    X["plan_encoded"] = le_plan.fit_transform(X["plan_id"].astype(str))
    X["payment_encoded"] = le_payment.fit_transform(X["payment_mode"].astype(str))
    X["auto_encoded"] = le_auto.fit_transform(X["auto_renew"].astype(str))
    X["city_encoded"] = le_city.fit_transform(X["city"].astype(str))

    # Select final feature columns
    final_features = [c for c in X.columns if c not in ["churned", "plan_id", "payment_mode", "auto_renew", "city"]]
    X = X[final_features]

    # Handle missing values
    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    # Train/test split (80/20 hold-out)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Logistic Regression
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42, max_iter=1000)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_pred = lr_pipe.predict(X_test)
    lr_proba = lr_pipe.predict_proba(X_test)[:, 1]

    # Random Forest
    rf_pipe = Pipeline([
        ("clf", RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)),
    ])
    rf_pipe.fit(X_train, y_train)
    rf_pred = rf_pipe.predict(X_test)
    rf_proba = rf_pipe.predict_proba(X_test)[:, 1]

    # Cross-validation
    lr_cv_scores = cross_val_score(lr_pipe, X, y, cv=5, scoring="roc_auc")
    rf_cv_scores = cross_val_score(rf_pipe, X, y, cv=5, scoring="roc_auc")

    # Evaluation metrics
    lr_precision, lr_recall, lr_f1, _ = precision_recall_fscore_support(y_test, lr_pred, average="binary")
    rf_precision, rf_recall, rf_f1, _ = precision_recall_fscore_support(y_test, rf_pred, average="binary")

    lr_auc = roc_auc_score(y_test, lr_proba)
    rf_auc = roc_auc_score(y_test, rf_proba)

    # Confusion matrices
    lr_cm = confusion_matrix(y_test, lr_pred)
    rf_cm = confusion_matrix(y_test, rf_pred)

    # Feature importance (from Random Forest)
    rf_pipe_fitted = rf_pipe.named_steps["clf"]
    feature_importances = pd.DataFrame({
        "feature": final_features,
        "importance": rf_pipe_fitted.feature_importances_
    }).sort_values("importance", ascending=False)

    # Threshold selection based on retention business costs
    # In retention, we typically want high recall (catch most at-risk subscribers)
    # but we also need precision to focus resources
    thresholds = np.linspace(0.1, 0.9, 9)
    lr_threshold_metrics = []
    rf_threshold_metrics = []

    for thr in thresholds:
        lr_y_thr = (lr_proba >= thr).astype(int)
        rf_y_thr = (rf_proba >= thr).astype(int)

        lr_p, lr_r, lr_f1, _ = precision_recall_fscore_support(y_test, lr_y_thr, average="binary")
        rf_p, rf_r, rf_f1, _ = precision_recall_fscore_support(y_test, rf_y_thr, average="binary")

        lr_threshold_metrics.append({
            "threshold": thr,
            "precision": lr_p, "recall": lr_r, "f1": lr_f1
        })
        rf_threshold_metrics.append({
            "threshold": thr,
            "precision": rf_p, "recall": rf_r, "f1": rf_f1
        })

    # Select threshold that maximizes F1 for each model
    best_lr = max(lr_threshold_metrics, key=lambda x: x["f1"])
    best_rf = max(rf_threshold_metrics, key=lambda x: x["f1"])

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
        "label_encoders": {
            "plan": le_plan,
            "payment": le_payment,
            "auto": le_auto,
            "city": le_city,
        },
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

    # Define target
    print("\n--- Target Definition ---")
    df = define_target(df)
    churn_rate = df["churned"].mean() * 100
    print(f"Churn rate: {churn_rate:.2f}%")

    # Feature selection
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
    joblib.dump(results["label_encoders"], os.path.join(OUTPUT_DIR, "label_encoders.joblib"))

    # Save test scores
    scores_df = pd.DataFrame({
        "model": ["logistic_regression", "random_forest"],
        "precision": [results["logistic_regression"]["precision"], results["random_forest"]["precision"]],
        "recall": [results["logistic_regression"]["recall"], results["random_forest"]["recall"]],
        "f1": [results["logistic_regression"]["f1"], results["random_forest"]["f1"]],
        "roc_auc": [results["logistic_regression"]["roc_auc"], results["random_forest"]["roc_auc"]],
        "best_threshold": [results["logistic_regression"]["best_threshold"], results["random_forest"]["best_threshold"]],
    })
    scores_df.to_csv(os.path.join(OUTPUT_DIR, "test_scores.csv"), index=False)
    print(f"Saved test_scores.csv")

    print("\n" + "=" * 60)
    print("Part B complete.")
    print("=" * 60)


if __name__ == "__main__":
    part_b_run()