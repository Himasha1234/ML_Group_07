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
    attach_monthly_consumption_features,
    attach_survey_features,
    build_household_survey_features,
    build_monthly_consumption_baseline,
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
        "fan_total_weekly_hours",
        "fan_night_hours",
        "monthly_consumption_mean",
        "monthly_consumption_max",
        "monthly_consumption_std",
        "monthly_consumption_range",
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

    # Guard against accidental NaN/Inf before fitting or scoring.
    for name, arr in [("train", X_tr_scaled), ("val", X_va_scaled), ("test", X_te_scaled)]:
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in scaled {name} matrix.")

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


def _metrics_dict(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _evaluate_split(
    split_name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float
):
    metrics = _metrics_dict(y_true, y_prob, threshold)
    print(f"\n--- {split_name} (threshold={threshold:.2f}) ---")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v}")
    print("  confusion_matrix:\n", np.array(metrics["confusion_matrix"]))
    return metrics


def build_member1_feature_splits(
    data_dir: str = "data",
    n_households: int = 250,
    use_survey_features: bool = True,
    use_monthly_baseline: bool = False,
    random_state: int = 42,
):
    df_train, df_val, df_test, feature_cols = load_and_build_shared_splits(
        data_dir=data_dir,
        n_households=n_households,
        random_state=random_state,
    )

    if use_survey_features:
        survey_df = build_household_survey_features(data_dir=data_dir)
        df_train, feature_cols = attach_survey_features(df_train, survey_df, feature_cols)
        df_val, _ = attach_survey_features(df_val, survey_df, feature_cols)
        df_test, _ = attach_survey_features(df_test, survey_df, feature_cols)

    if use_monthly_baseline:
        # Restrict monthly baseline strictly to training household IDs.
        train_ids = df_train["household_ID"].unique()
        monthly_df = build_monthly_consumption_baseline(
            data_dir=data_dir, allowed_household_ids=train_ids
        )
        df_train, feature_cols = attach_monthly_consumption_features(
            df_train, monthly_df, feature_cols
        )
        df_val, _ = attach_monthly_consumption_features(df_val, monthly_df, feature_cols)
        df_test, _ = attach_monthly_consumption_features(df_test, monthly_df, feature_cols)

    return df_train, df_val, df_test, feature_cols


def run_member1_logistic_pipeline(
    data_dir: str = "data",
    n_households: int = 250,
    use_survey_features: bool = True,
    use_monthly_baseline: bool = False,
    c_values=(0.1, 1.0, 10.0),
    random_state: int = 42,
):
    df_train, df_val, df_test, feature_cols = build_member1_feature_splits(
        data_dir=data_dir,
        n_households=n_households,
        use_survey_features=use_survey_features,
        use_monthly_baseline=use_monthly_baseline,
        random_state=random_state,
    )

    spike_rates = {
        "train": round(float(df_train["spike_target"].mean()), 4),
        "val": round(float(df_val["spike_target"].mean()), 4),
        "test": round(float(df_test["spike_target"].mean()), 4),
    }
    print(f"Active features ({len(feature_cols)}): {feature_cols}")
    print(
        f"Split sizes -> Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}"
    )
    print(f"Spike rates -> {spike_rates}")

    X_tr, y_tr, X_va, y_va, X_te, y_te, scaler = _prepare_logistic_matrices(
        df_train, df_val, df_test, feature_cols
    )

    # Select regularization C on validation PR-AUC (tie-breaker: val F1).
    best_c = 1.0
    best_score = (-1.0, -1.0)
    best_model = None
    for c_val in c_values:
        candidate = LogisticRegression(
            C=float(c_val),
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
        candidate.fit(X_tr, y_tr)
        val_prob_cand = candidate.predict_proba(X_va)[:, 1]
        th_cand, f1_cand = _tune_threshold_f1(y_va, val_prob_cand)
        pr_cand = float(average_precision_score(y_va, val_prob_cand))
        print(f"C={c_val} -> Val PR-AUC={pr_cand:.4f}, Val F1={f1_cand:.4f} @ th={th_cand:.2f}")
        if (pr_cand, f1_cand) > best_score:
            best_score = (pr_cand, f1_cand)
            best_c = float(c_val)
            best_model = candidate

    model = best_model
    val_prob = model.predict_proba(X_va)[:, 1]
    best_th, best_val_f1 = _tune_threshold_f1(y_va, val_prob)
    print(
        f"\nSelected C={best_c} | Tuned threshold on Validation for max F1: "
        f"{best_th:.2f} (Val F1={best_val_f1:.4f})"
    )

    val_default = _evaluate_split("Validation (default 0.50)", y_va, val_prob, 0.50)
    val_tuned = _evaluate_split("Validation (tuned)", y_va, val_prob, best_th)

    test_prob = model.predict_proba(X_te)[:, 1]
    test_default = _evaluate_split("Test (default 0.50)", y_te, test_prob, 0.50)
    test_tuned = _evaluate_split("Test (tuned)", y_te, test_prob, best_th)

    y_te_pred = (test_prob >= best_th).astype(int)
    print(
        "\nTest Classification Report (tuned):\n",
        classification_report(y_te, y_te_pred, digits=4, zero_division=0),
    )

    summary = {
        "model": "Member1_LogisticRegression",
        "C": best_c,
        "n_features": len(feature_cols),
        "features": feature_cols,
        "use_survey_features": use_survey_features,
        "use_monthly_baseline": use_monthly_baseline,
        "split_spike_rates": spike_rates,
        "val_default_0_5": val_default,
        "val_tuned": val_tuned,
        "test_default_0_5": test_default,
        "test_tuned": test_tuned,
    }
    return model, scaler, feature_cols, summary


if __name__ == "__main__":
    run_member1_logistic_pipeline(
        data_dir="data",
        n_households=250,
        use_survey_features=True,
        use_monthly_baseline=False,
    )