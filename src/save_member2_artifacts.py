import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline

from src.member2_tree_pipeline import (
    evaluate_predictions,
    prepare_member2_datasets,
    tune_threshold_on_val,
)


def main():
    reports_dir = Path("reports")
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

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

    candidates = [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 4},
        {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 2},
        {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 4},
    ]

    best_cfg = None
    best_th = 0.5
    best_val_f1 = -1.0
    best_pipe = None
    best_val_probs = None

    for cfg in candidates:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=cfg["n_estimators"],
                        max_depth=cfg["max_depth"],
                        min_samples_leaf=cfg["min_samples_leaf"],
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        th, val_f1 = tune_threshold_on_val(y_val, val_probs)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_th = th
            best_cfg = cfg
            best_pipe = pipe
            best_val_probs = val_probs

    val_default_0_5 = evaluate_predictions(y_val, best_val_probs, 0.50)
    val_tuned = evaluate_predictions(y_val, best_val_probs, best_th)

    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_default_0_5 = evaluate_predictions(y_test, test_probs, 0.50)
    test_tuned = evaluate_predictions(y_test, test_probs, best_th)
    test_preds = (test_probs >= best_th).astype(int)

    model_path = models_dir / "member2_tree_model.joblib"
    joblib.dump(
        {
            "model": best_pipe,
            "threshold": float(best_th),
            "feature_cols": feature_cols,
            "best_params": best_cfg,
            "use_survey_features": True,
            "use_monthly_baseline": True,
        },
        model_path,
    )

    report_dict = classification_report(
        y_test, test_preds, output_dict=True, zero_division=0
    )

    metrics_payload = {
        "model": "Member2_RandomForest",
        "member": "Member 2 (CIT-24-01-0345 - Umayanga)",
        "model_family": "Trees & Ensembles (RandomForestClassifier)",
        "selected_params": best_cfg,
        "n_features": len(feature_cols),
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "use_survey_features": True,
        "use_monthly_baseline": True,
        "split_spike_rates": split_spike_rates,
        "threshold": round(float(best_th), 4),
        "val_f1": round(float(best_val_f1), 4),
        "val_default_0_5": val_default_0_5,
        "val_tuned": val_tuned,
        "test_default_0_5": test_default_0_5,
        "test_tuned": test_tuned,
        "test": report_dict,
    }
    metrics_path = reports_dir / "member2_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_preds, display_labels=["No Spike (0)", "Spike (1)"], ax=ax, cmap="Blues"
    )
    ax.set_title(f"Member 2 Confusion Matrix (th={best_th:.2f})")
    fig.tight_layout()
    fig.savefig(reports_dir / "member2_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, test_probs, name="Random Forest", ax=ax)
    ax.set_title("Member 2 ROC Curve")
    fig.tight_layout()
    fig.savefig(reports_dir / "member2_roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. PR Curve
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = PrecisionRecallDisplay(precision=prec, recall=rec, name="Random Forest")
    disp.plot(ax=ax)
    ax.set_title(f"Member 2 Precision-Recall Curve (PR-AUC={test_tuned['pr_auc']:.4f})")
    fig.tight_layout()
    fig.savefig(reports_dir / "member2_pr_curve.png", dpi=150)
    plt.close(fig)

    # 4. Feature Importance
    rf_clf = best_pipe.named_steps["clf"]
    importances = rf_clf.feature_importances_
    order = np.argsort(importances)[::-1]
    top_n = min(15, len(feature_cols))
    top_idx = order[:top_n][::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feature_cols[i] for i in top_idx], importances[top_idx])
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title("Member 2 Top Feature Importances")
    fig.tight_layout()
    fig.savefig(reports_dir / "member2_feature_importance.png", dpi=150)
    plt.close(fig)

    print("Saved:", model_path)
    print("Saved:", metrics_path)
    print("Features:", len(feature_cols), "| Best params:", best_cfg, "| Threshold:", round(best_th, 2))


if __name__ == "__main__":
    main()