import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, precision_recall_curve


def save_member3_artifacts(
    model,
    metrics: dict,
    y_test,
    test_probs,
    test_preds,
    reports_dir: str = "reports/member3",
    models_dir: str = "models/member3",
):
    rep_path = Path(reports_dir)
    mod_path = Path(models_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    mod_path.mkdir(parents=True, exist_ok=True)

    # 1. Metrics JSON
    (rep_path / "member3_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # 2. Loss curve (single canonical file: member3_loss_curve.png)
    stale_training_curve = rep_path / "member3_training_curves.png"
    if stale_training_curve.exists():
        stale_training_curve.unlink()

    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    loss_curve = getattr(clf, "loss_curve_", None)
    if loss_curve is not None and len(loss_curve) > 0:
        plt.figure(figsize=(7, 4))
        plt.plot(range(1, len(loss_curve) + 1), loss_curve, marker="o", markersize=3)
        plt.title("Member 3 MLP — Training Loss Curve")
        plt.xlabel("Iteration / Epoch")
        plt.ylabel("Log Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(rep_path / "member3_loss_curve.png", dpi=150)
        plt.close()

    # 3. PR curve
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    plt.figure(figsize=(7, 4))
    plt.plot(rec, prec)
    plt.title("Member 3 MLP — Test Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(rep_path / "member3_pr_curve.png", dpi=150)
    plt.close()

    # 4. ROC curve
    fig, ax = plt.subplots(figsize=(7, 4))
    RocCurveDisplay.from_predictions(y_test, test_probs, ax=ax)
    ax.set_title("Member 3 MLP — Test ROC Curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rep_path / "member3_roc_curve.png", dpi=150)
    plt.close(fig)

    # 5. Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, test_preds, ax=ax, cmap="Blues")
    ax.set_title("Member 3 MLP — Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(rep_path / "member3_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 6. Local model checkpoint (ignored by Git)
    joblib.dump(model, mod_path / "member3_mlp_pipeline.joblib")