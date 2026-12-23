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
    best_pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else -1.0

    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, float(t)

    return best_t, float(best_f1), float(best_pr_auc)


def eval_split(y_true, y_prob, threshold):
    preds = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "confusion_matrix": cm,
    }


def main():
    data_dir = "data"

    df_train, df_val, df_test, base_cols = load_and_build_shared_splits(
        data_dir=data_dir,
        n_households=250,
        spike_quantile=0.90,
        random_state=42,
    )

    survey_df = build_household_survey_features(data_dir=data_dir)
    df_train, feat_cols = attach_survey_features(df_train, survey_df, list(base_cols))
    df_val, val_survey_cols = attach_survey_features(df_val, survey_df, list(base_cols))
    df_test, test_survey_cols = attach_survey_features(df_test, survey_df, list(base_cols))

    train_ids = df_train["household_ID"].unique()
    monthly_df = build_monthly_consumption_baseline(
        data_dir=data_dir, allowed_household_ids=train_ids
    )
    df_train, feat_cols = attach_monthly_consumption_features(df_train, monthly_df, list(feat_cols))
    df_val, val_cols = attach_monthly_consumption_features(df_val, monthly_df, list(val_survey_cols))
    df_test, test_cols = attach_monthly_consumption_features(df_test, monthly_df, list(test_survey_cols))

    assert feat_cols == val_cols == test_cols, "Feature parity mismatch across train/val/test!"

    X_train, y_train = df_train[feat_cols].to_numpy(), df_train["spike_target"].to_numpy()
    X_val, y_val = df_val[feat_cols].to_numpy(), df_val["spike_target"].to_numpy()
    X_test, y_test = df_test[feat_cols].to_numpy(), df_test["spike_target"].to_numpy()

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
                    random_state=42,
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
    )

    print(
        f"Done! Features: {len(feat_cols)} | Tuned threshold (val): {best_thresh:.3f} | "
        f"Test F1 (tuned): {metrics['test_tuned']['f1']:.4f} | "
        f"Test Acc (tuned): {metrics['test_tuned']['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()