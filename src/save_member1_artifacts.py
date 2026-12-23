from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
)

from src.build_survey_features import (
    attach_survey_features,
    build_household_survey_features,
)
from src.member1_logistic_pipeline import _prepare_logistic_matrices, _tune_threshold_f1
from src.shared_base_pipeline import load_and_build_shared_splits


def main():
    models_dir = Path("models")
    reports_dir = Path("reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load shared splits and survey features identically to the training pipeline.
    df_train, df_val, df_test, feature_cols = load_and_build_shared_splits(
        data_dir="data", n_households=250, random_state=42
    )
    survey_df = build_household_survey_features(data_dir="data")
    df_train, feature_cols = attach_survey_features(df_train, survey_df, feature_cols)
    df_val, _ = attach_survey_features(df_val, survey_df, feature_cols)
    df_test, _ = attach_survey_features(df_test, survey_df, feature_cols)

    X_tr, y_tr, X_va, y_va, X_te, y_te, scaler = _prepare_logistic_matrices(
        df_train, df_val, df_test, feature_cols
    )

    model = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42
    )
    model.fit(X_tr, y_tr)

    # Lock threshold from validation; use test only for final reporting and plots.
    val_prob = model.predict_proba(X_va)[:, 1]
    best_th, best_val_f1 = _tune_threshold_f1(y_va, val_prob)
    test_prob = model.predict_proba(X_te)[:, 1]
    test_pred = (test_prob >= best_th).astype(int)

    # Bundle model, scaler, feature order, and threshold for consistent inference.
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "threshold": best_th,
        "val_f1": best_val_f1,
    }
    artifact_path = models_dir / "member1_logistic_model.joblib"
    joblib.dump(artifact, artifact_path)

    # 1. Confusion Matrix
    cm = confusion_matrix(y_te, test_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["No Spike (0)", "Spike (1)"]).plot(ax=ax)
    ax.set_title(f"Member 1 Logistic Regression CM (th={best_th:.2f})")
    fig.tight_layout()
    fig.savefig(reports_dir / "member1_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_te, test_prob, ax=ax, name="LogReg")
    ax.set_title("Member 1 ROC Curve")
    fig.tight_layout()
    fig.savefig(reports_dir / "member1_roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_te, test_prob, ax=ax, name="LogReg")
    ax.set_title("Member 1 Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(reports_dir / "member1_pr_curve.png", dpi=150)
    plt.close(fig)

    # 4. Top Feature Coefficients
    coefs = model.coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:12]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([feature_cols[i] for i in order][::-1], coefs[order][::-1])
    ax.set_title("Top 12 Standardized Logistic Coefficients")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    fig.savefig(reports_dir / "member1_coefficients.png", dpi=150)
    plt.close(fig)

    report_dict = classification_report(
        y_te, test_pred, output_dict=True, zero_division=0
    )
    (reports_dir / "member1_metrics.json").write_text(
        json.dumps(
            {"threshold": best_th, "val_f1": best_val_f1, "test": report_dict},
            indent=2,
        )
    )
    print("Saved:", artifact_path, "and plots in", reports_dir)


if __name__ == "__main__":
    main()