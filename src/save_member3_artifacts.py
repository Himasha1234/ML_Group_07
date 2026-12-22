import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve


def save_member3_artifacts(
    model,
    metrics: dict,
    y_test,
    test_probs,
    reports_dir: str = "reports/member3",
    models_dir: str = "models/member3",
):
    rep_path = Path(reports_dir)
    mod_path = Path(models_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    mod_path.mkdir(parents=True, exist_ok=True)

    # 1. Metrics JSON
    metrics_file = rep_path / "member3_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 2. Training loss curve (if available)
    clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
    loss_curve = getattr(clf, "loss_curve_", None)
    if loss_curve:
        plt.figure(figsize=(7, 4))
        plt.plot(range(1, len(loss_curve) + 1), loss_curve, marker="o", markersize=3)
        plt.title("Member 3 MLP — Training Loss Curve")
        plt.xlabel("Iteration / Epoch")
        plt.ylabel("Log Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(rep_path / "member3_training_curves.png", dpi=150)
        plt.close()

    # 3. Precision-Recall curve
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

    # 4. Saved model (local only; do not commit models/*)
    joblib.dump(model, mod_path / "member3_mlp_pipeline.joblib")