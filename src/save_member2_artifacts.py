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

    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = prepare_member2_datasets(
        data_dir="data",
        n_households=250,
        random_state=42,
    )

    # Tune RF hyperparameters on train/val only (no test leakage)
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

    # Final evaluation on held-out test set
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_th).astype(int)
    test_metrics = evaluate_predictions(y_test, test_probs, best_th)

    # Save local-only model artifact (gitignored)
    model_path = models_dir / "member2_tree_model.joblib"
    joblib.dump(
        {
            "model": best_pipe,
            "threshold": best_th,
            "feature_cols": feature_cols,
            "best_params": best_cfg,
        },
        model_path,
    )

    # Save metrics JSON contract
    metrics_payload = {
        "member": "Member 2 (CIT-24-01-0345 - Umayanga)",
        "model_family": "Trees & Ensembles (RandomForestClassifier)",
        "selected_params": best_cfg,
        "val_best_f1": float(best_val_f1),
        "tuned_threshold": float(best_th),
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "roc_auc": test_metrics["roc_auc"],
        "pr_auc": test_metrics["pr_auc"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "feature_count": len(feature_cols),
        "features": feature_cols,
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
    ax.set_title(f"Member 2 Precision-Recall Curve (PR-AUC={test_metrics['pr_auc']:.4f})")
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
    print("Best params:", best_cfg, "Val F1:", round(best_val_f1, 4), "Threshold:", round(best_th, 2))


if __name__ == "__main__":
    main()