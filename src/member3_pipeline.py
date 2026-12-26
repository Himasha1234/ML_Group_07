import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.build_survey_features import (
    attach_monthly_consumption_features,
    attach_survey_features,
    build_household_survey_features,
    build_monthly_consumption_baseline,
)
from src.save_member3_artifacts import save_member3_artifacts
from src.shared_base_pipeline import load_and_build_shared_splits


def find_best_threshold(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t, best_f1 = 0.5, -1.0
    best_pr_auc = (
        float(average_precision_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else -1.0
    )

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_t = float(score), float(t)

    return round(best_t, 4), round(best_f1, 4), round(best_pr_auc, 4)


def eval_split(y_true, y_prob, threshold):
    preds = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    roc_val = (
        round(float(roc_auc_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None
    )
    pr_val = (
        round(float(average_precision_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None
    )
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": roc_val,
        "pr_auc": pr_val,
        "confusion_matrix": cm,
    }


def main(
    data_dir: str = "data",
    n_households: int = 250,
    use_survey_features: bool = True,
    use_monthly_baseline: bool = True,
    random_state: int = 42,
):
    df_train, df_val, df_test, base_cols = load_and_build_shared_splits(
        data_dir=data_dir,
        n_households=n_households,
        spike_quantile=0.90,
        random_state=random_state,
    )

    feat_cols = list(base_cols)
    val_cols = list(base_cols)
    test_cols = list(base_cols)

    if use_survey_features:
        survey_df = build_household_survey_features(data_dir=data_dir)
        df_train, feat_cols = attach_survey_features(df_train, survey_df, feat_cols)
        df_val, val_cols = attach_survey_features(df_val, survey_df, val_cols)
        df_test, test_cols = attach_survey_features(df_test, survey_df, test_cols)

    if use_monthly_baseline:
        # Restrict monthly baseline strictly to training household IDs to avoid leakage.
        train_ids = df_train["household_ID"].unique()
        monthly_df = build_monthly_consumption_baseline(
            data_dir=data_dir, allowed_household_ids=train_ids
        )
        if monthly_df.empty:
            print("Warning: monthly_consumption baseline is empty; skipping.")
        else:
            df_train, feat_cols = attach_monthly_consumption_features(
                df_train, monthly_df, feat_cols
            )
            df_val, val_cols = attach_monthly_consumption_features(
                df_val, monthly_df, val_cols
            )
            df_test, test_cols = attach_monthly_consumption_features(
                df_test, monthly_df, test_cols
            )

    assert feat_cols == val_cols == test_cols, (
        "Feature parity mismatch across train/val/test!"
    )

    spike_rates = {
        "train": round(float(df_train["spike_target"].mean()), 4),
        "val": round(float(df_val["spike_target"].mean()), 4),
        "test": round(float(df_test["spike_target"].mean()), 4),
    }

    X_train = df_train[feat_cols].astype(float).to_numpy()
    y_train = df_train["spike_target"].astype(int).to_numpy()
    X_val = df_val[feat_cols].astype(float).to_numpy()
    y_val = df_val["spike_target"].astype(int).to_numpy()
    X_test = df_test[feat_cols].astype(float).to_numpy()
    y_test = df_test["spike_target"].astype(int).to_numpy()

    for split_name, arr in [("train", X_train), ("val", X_val), ("test", X_test)]:
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in Member 3 {split_name} matrix.")

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    mlp = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64, 32),
                    activation="relu",
                    alpha=1e-3,
                    batch_size=256,
                    learning_rate_init=1e-3,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    max_iter=150,
                    random_state=random_state,
                ),
            ),
        ]
    )

    mlp.fit(X_train, y_train, clf__sample_weight=sample_weights)

    val_probs = mlp.predict_proba(X_val)[:, 1]
    best_thresh, best_val_f1, val_pr_auc = find_best_threshold(y_val, val_probs)

    test_probs = mlp.predict_proba(X_test)[:, 1]
    test_preds_tuned = (test_probs >= best_thresh).astype(int)

    metrics = {
        "model": "Member3_MLP_Enriched",
        "n_features": len(feat_cols),
        "features": feat_cols,
        "use_survey_features": use_survey_features,
        "use_monthly_baseline": use_monthly_baseline,
        "split_spike_rates": spike_rates,
        "threshold": best_thresh,
        "val_f1": best_val_f1,
        "val_selection": {"best_f1": best_val_f1, "pr_auc": val_pr_auc},
        "val_default_0_5": eval_split(y_val, val_probs, 0.5),
        "val_tuned": eval_split(y_val, val_probs, best_thresh),
        "test_default_0_5": eval_split(y_test, test_probs, 0.5),
        "test_tuned": eval_split(y_test, test_probs, best_thresh),
    }

    save_member3_artifacts(
        model=mlp,
        metrics=metrics,
        y_test=y_test,
        test_probs=test_probs,
        test_preds=test_preds_tuned,
        feature_cols=feat_cols,
        threshold=best_thresh,
    )

    print(
        f"Done! Features: {len(feat_cols)} | Spike rates: {spike_rates} | "
        f"Tuned threshold (val): {best_thresh:.4f} | "
        f"Test F1 (tuned): {metrics['test_tuned']['f1']:.4f} | "
        f"Test F1 (0.50): {metrics['test_default_0_5']['f1']:.4f}"
    )


if __name__ == "__main__":
    main(
        data_dir="data",
        n_households=250,
        use_survey_features=True,
        use_monthly_baseline=True,
        random_state=42,
    )