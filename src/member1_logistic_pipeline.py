import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.build_survey_features import (
    attach_survey_features,
    build_household_survey_features,
)
from src.shared_base_pipeline import load_and_build_shared_splits


def _prepare_logistic_matrices(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list,
):
    # Log-transform right-skewed consumption/hour features before linear scaling.
    skew_candidates = [
        "lag_1",
        "lag_2",
        "rolling_mean_3",
        "rolling_std_3",
        "ac_total_weekly_hours",
        "appliance_total_weekly_hours",
    ]
    skew_cols = [c for c in skew_candidates if c in feature_cols]

    X_tr = df_train[feature_cols].astype(float).copy()
    X_va = df_val[feature_cols].astype(float).copy()
    X_te = df_test[feature_cols].astype(float).copy()

    for col in skew_cols:
        X_tr[col] = np.log1p(np.clip(X_tr[col], a_min=0.0, a_max=None))
        X_va[col] = np.log1p(np.clip(X_va[col], a_min=0.0, a_max=None))
        X_te[col] = np.log1p(np.clip(X_te[col], a_min=0.0, a_max=None))

    # Fit StandardScaler strictly on train to prevent val/test leakage.
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_va_scaled = scaler.transform(X_va)
    X_te_scaled = scaler.transform(X_te)

    y_tr = df_train["spike_target"].astype(int).to_numpy()
    y_va = df_val["spike_target"].astype(int).to_numpy()
    y_te = df_test["spike_target"].astype(int).to_numpy()

    return X_tr_scaled, y_tr, X_va_scaled, y_va, X_te_scaled, y_te, scaler


def _tune_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray):
    # Tune probability threshold on validation for F1 under class imbalance.
    best_th = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.10, 0.90, 81):
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th, float(best_f1)


def _evaluate_split(
    split_name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float
):
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "split": split_name,
        "threshold": round(threshold, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }
    print(f"\n--- {split_name} (threshold={threshold:.2f}) ---")
    for k, v in metrics.items():
        if k != "split":
            print(f"  {k}: {v}")
    print("  confusion_matrix:\n", confusion_matrix(y_true, y_pred))
    return metrics


def run_member1_logistic_pipeline(
    data_dir: str = "data",
    n_households: int = 250,
    use_survey_features: bool = True,
    random_state: int = 42,
):
    # 1. Load household-grouped base splits.
    df_train, df_val, df_test, feature_cols = load_and_build_shared_splits(
        data_dir=data_dir,
        n_households=n_households,
        random_state=random_state,
    )

    # 2. Optionally attach household survey features.
    if use_survey_features:
        survey_df = build_household_survey_features(data_dir=data_dir)
        df_train, feature_cols = attach_survey_features(df_train, survey_df, feature_cols)
        df_val, _ = attach_survey_features(df_val, survey_df, feature_cols)
        df_test, _ = attach_survey_features(df_test, survey_df, feature_cols)

    print(f"Active features ({len(feature_cols)}): {feature_cols}")
    print(
        f"Split sizes -> Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}"
    )

    # 3. Transform and scale matrices leak-free.
    X_tr, y_tr, X_va, y_va, X_te, y_te, scaler = _prepare_logistic_matrices(
        df_train, df_val, df_test, feature_cols
    )

    # 4. Balanced Logistic Regression baseline.
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    model.fit(X_tr, y_tr)

    # 5. Lock threshold on validation; evaluate test once.
    val_prob = model.predict_proba(X_va)[:, 1]
    best_th, best_val_f1 = _tune_threshold_f1(y_va, val_prob)
    print(
        f"\nTuned threshold on Validation for max F1: {best_th:.2f} (Val F1={best_val_f1:.4f})"
    )

    _evaluate_split("Validation", y_va, val_prob, best_th)
    test_prob = model.predict_proba(X_te)[:, 1]
    test_metrics = _evaluate_split("Test", y_te, test_prob, best_th)

    y_te_pred = (test_prob >= best_th).astype(int)
    print(
        "\nTest Classification Report:\n",
        classification_report(y_te, y_te_pred, digits=4, zero_division=0),
    )

    return model, scaler, feature_cols, test_metrics


if __name__ == "__main__":
    run_member1_logistic_pipeline(
        data_dir="data", n_households=250, use_survey_features=True
    )