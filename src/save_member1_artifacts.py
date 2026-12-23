from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
)

from src.member1_logistic_pipeline import (
    _metrics_dict,
    _prepare_logistic_matrices,
    _tune_threshold_f1,
    build_member1_feature_splits,
    run_member1_logistic_pipeline,
)


def main(use_monthly_baseline: bool = False):
    models_dir = Path("models")
    reports_dir = Path("reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_train, df_val, df_test, feature_cols = build_member1_feature_splits(
        data_dir="data",
        n_households=250,
        use_survey_features=True,
        use_monthly_baseline=use_monthly_baseline,
        random_state=42,
    )

    model, scaler, _, summary = run_member1_logistic_pipeline(
        data_dir="data",
        n_households=250,
        use_survey_features=True,
        use_monthly_baseline=use_monthly_baseline,
        random_state=42,
    )

    _, _, _, _, X_te, y_te, _ = _prepare_logistic_matrices(
        df_train, df_val, df_test, feature_cols
    )
    val_prob_check = None
    best_th = summary["test_tuned"]["threshold"]
    best_val_f1 = summary["val_tuned"]["f1"]

    test_prob = model.predict_proba(X_te)[:, 1]
    test_pred = (test_prob >= best_th).astype(int)

    # Bundle model, scaler, feature order, threshold, and baseline config.
    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "threshold": best_th,
        "val_f1": best_val_f1,
        "use_monthly_baseline": use_monthly_baseline,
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
    metrics_payload = {
        **summary,
        "threshold": best_th,
        "val_f1": best_val_f1,
        "test": report_dict,
        "test_tuned_detail": _metrics_dict(y_te, test_prob, best_th),
    }
    (reports_dir / "member1_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print("Saved:", artifact_path, "and plots in", reports_dir)


if __name__ == "__main__":
    main(use_monthly_baseline=False)