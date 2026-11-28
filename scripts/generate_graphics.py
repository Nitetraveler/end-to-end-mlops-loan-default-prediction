"""Generate measured MLOps portfolio graphics.

Author: Tariq Hussain
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient

OUT = Path("portfolio/graphics")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save(fig, name):
    fig.text(
        0.5, 0.015,
        "Tariq Hussain | End-to-End MLOps",
        ha="center", fontsize=9
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("Created:", name)

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()
experiment = client.get_experiment_by_name("loan-default")

runs = client.search_runs(
    [experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'"
)

models = sorted(
    [
        (
            r.data.tags["model_family"],
            r.data.metrics["roc_auc"]
        )
        for r in runs
        if "model_family" in r.data.tags
        and "roc_auc" in r.data.metrics
    ],
    key=lambda x: x[1],
    reverse=True
)

assert len(models) >= 4

# 1. Model comparison
fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    [m[0] for m in models],
    [m[1] for m in models],
    color=[
        "#16a34a" if m[0] == "logreg" else "#2563eb"
        for m in models
    ]
)

ax.bar_label(bars, fmt="%.4f", padding=4)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("ROC AUC")
ax.set_title("Model Performance Comparison")

save(fig, "01-model-comparison.png")

# 2. PyTorch training curve
history = json.loads(
    Path("evidence/challenge-training-history.json").read_text()
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    [r["epoch"] for r in history],
    [r["train_loss"] for r in history],
    color="#2563eb",
    linewidth=2,
    marker="o",
    markersize=3
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Training loss")
ax.set_title("PyTorch MLP — 30-Epoch Training Curve")
ax.grid(alpha=0.2)

save(fig, "02-pytorch-training-loss.png")

# 3. Champion promotion decision
challenge = json.loads(
    Path("evidence/challenge-result.json").read_text()
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    ["Actual improvement", "Required improvement"],
    [
        challenge["auc_improvement"],
        challenge["promotion_margin"]
    ],
    color=["#2563eb", "#94a3b8"]
)

ax.bar_label(bars, fmt="%.6f", padding=5)
ax.set_ylim(0, 0.006)
ax.set_ylabel("ROC AUC improvement")
ax.set_title("Champion Promotion Gate — Champion Retained")

save(fig, "03-promotion-decision.png")

# 4. Production drift
reports = [
    json.loads(
        Path(f"reports/drift_batch_week{week}.json").read_text()
    )
    for week in ("01", "04")
]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    ["Week 01", "Week 04"],
    [len(r["drifted_columns"]) for r in reports],
    color=["#16a34a", "#d97706"]
)

ax.bar_label(bars, padding=4)
ax.axhline(
    3.5, linestyle="--",
    color="#dc2626",
    label="50% drift threshold"
)

ax.set_ylim(0, 7.8)
ax.set_ylabel("Drifted features (out of 7)")
ax.set_title("Production Data Drift")
ax.legend()

save(fig, "04-production-drift.png")

# 5. Business impact
impact = json.loads(
    Path("evidence/task7-business-impact.json").read_text()
)

fig, ax = plt.subplots(figsize=(9, 5))

weeks = ["Week 01", "Week 04"]
approved = [impact[w]["approved"] for w in ("week01", "week04")]
rejected = [impact[w]["rejected"] for w in ("week01", "week04")]

a = ax.bar(
    weeks, approved,
    label="Approved", color="#16a34a"
)

b = ax.bar(
    weeks, rejected,
    bottom=approved,
    label="Rejected", color="#dc2626"
)

ax.bar_label(a, label_type="center", color="white")
ax.bar_label(b, label_type="center", color="white")

ax.set_ylabel("Applicants")
ax.set_title("Loan Decisions at Threshold 0.30")
ax.legend()

save(fig, "05-business-impact.png")

# 6. Official validation results
log = Path("evidence/official-validation.log").read_text()

passed = sum(
    line.startswith("[PASS]")
    for line in log.splitlines()
)

failed = sum(
    line.startswith("[FAIL]")
    for line in log.splitlines()
)

assert passed == 18 and failed == 0

fig, ax = plt.subplots(figsize=(7, 5))

ax.pie(
    [passed, failed],
    colors=["#16a34a", "#dc2626"],
    startangle=90,
    wedgeprops={"width": 0.3}
)

ax.text(
    0, 0.08, f"{passed}/{passed + failed}",
    ha="center", fontsize=30, weight="bold"
)

ax.text(
    0, -0.15, "Checks passed",
    ha="center", fontsize=12
)

ax.set_title("Official Lab Validation — 100% Passed")

save(fig, "06-validation-scorecard.png")

assert len(list(OUT.glob("*.png"))) == 6

print("PASS: All six measured graphics generated")
