import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline

from src.build_survey_features import (
    attach_monthly_consumption_features,
    attach_survey_features,
    build_household_survey_features,
    build_monthly_consumption_baseline,
)
from src.shared_base_pipeline import load_and_build_shared_splits


def prepare_member2_datasets(
    data_dir: str = "data",
    n_households: int = 250,
    use_survey_features: bool = True,
    use_monthly_baseline: bool = True,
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
        train_ids = df_train["household_ID"].unique()
        monthly_df = build_monthly_consumption_baseline(
            data_dir=data_dir,
            allowed_household_ids=train_ids,
        )
        df_train, feature_cols = attach_monthly_consumption_features(
            df_train, monthly_df, feature_cols
        )
        df_val, _ = attach_monthly_consumption_features(df_val, monthly_df, feature_cols)
        df_test, _ = attach_monthly_consumption_features(df_test, monthly_df, feature_cols)

    X_train = df_train[feature_cols].apply(lambda s: s.astype(float))
    y_train = df_train["spike_target"].astype(int).to_numpy()

    X_val = df_val[feature_cols].apply(lambda s: s.astype(float))
    y_val = df_val["spike_target"].astype(int).to_numpy()

    X_test = df_test[feature_cols].apply(lambda s: s.astype(float))
    y_test = df_test["spike_target"].astype(int).to_numpy()

    split_spike_rates = {
        "train": round(float(np.mean(y_train)), 4),
        "val": round(float(np.mean(y_val)), 4),
        "test": round(float(np.mean(y_test)), 4),
    }

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        feature_cols,
        split_spike_rates,
    )


def tune_threshold_on_val(y_val: np.ndarray, val_probs: np.ndarray):
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.10, 0.90, 81):
        preds = (val_probs >= th).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th, float(best_f1)


def compute_sample_weights(y: np.ndarray) -> np.ndarray:
    pos = max((y == 1).sum(), 1)
    neg = max((y == 0).sum(), 1)
    w_pos = len(y) / (2.0 * pos)
    w_neg = len(y) / (2.0 * neg)
    return np.where(y == 1, w_pos, w_neg)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "confusion_matrix": cm.tolist(),
    }


def main():
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        feature_cols,
        split_spike_rates,
    ) = prepare_member2_datasets(
        data_dir="data",
        n_households=250,
        use_survey_features=True,
        use_monthly_baseline=True,
        random_state=42,
    )

    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    hgb_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    min_samples_leaf=20,
                    random_state=42,
                ),
            ),
        ]
    )

    rf_pipe.fit(X_train, y_train)
    rf_val_probs = rf_pipe.predict_proba(X_val)[:, 1]
    rf_th, rf_val_f1 = tune_threshold_on_val(y_val, rf_val_probs)

    sample_w = compute_sample_weights(y_train)
    hgb_pipe.fit(X_train, y_train, clf__sample_weight=sample_w)
    hgb_val_probs = hgb_pipe.predict_proba(X_val)[:, 1]
    hgb_th, hgb_val_f1 = tune_threshold_on_val(y_val, hgb_val_probs)

    rf_test_probs = rf_pipe.predict_proba(X_test)[:, 1]
    hgb_test_probs = hgb_pipe.predict_proba(X_test)[:, 1]

    rf_test_05 = evaluate_predictions(y_test, rf_test_probs, 0.50)
    rf_test_tuned = evaluate_predictions(y_test, rf_test_probs, rf_th)
    hgb_test_05 = evaluate_predictions(y_test, hgb_test_probs, 0.50)
    hgb_test_tuned = evaluate_predictions(y_test, hgb_test_probs, hgb_th)

    print(f"Features ({len(feature_cols)}): {feature_cols[:8]} ...")
    print(f"Split spike rates: {split_spike_rates}")
    print(f"RF  val best F1={rf_val_f1:.4f} @ th={rf_th:.2f} | TEST 0.50={rf_test_05} | TEST tuned={rf_test_tuned}")
    print(f"HGB val best F1={hgb_val_f1:.4f} @ th={hgb_th:.2f} | TEST 0.50={hgb_test_05} | TEST tuned={hgb_test_tuned}")
    print("\nRF Test Classification Report (tuned):")
    print(classification_report(y_test, (rf_test_probs >= rf_th).astype(int), digits=4))


if __name__ == "__main__":
    main()