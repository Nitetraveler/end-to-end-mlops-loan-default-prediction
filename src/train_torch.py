"""PyTorch MLP challenger with MLflow registration.

Author: Tariq Hussain
"""

import json
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from train import (
    NUMERIC, CATEGORICAL, TARGET,
    DATA, build_pipeline, data_md5
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("loan-default")

torch.manual_seed(42)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

NAME = "loan-default-classifier"

df = pd.read_csv(DATA)
X = df[NUMERIC + CATEGORICAL]
y = df[TARGET]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

pre = build_pipeline(None).named_steps["pre"]

X_tr_np = pre.fit_transform(X_tr)
X_te_np = pre.transform(X_te)

if hasattr(X_tr_np, "toarray"):
    X_tr_np = X_tr_np.toarray()
    X_te_np = X_te_np.toarray()

X_train = torch.tensor(
    np.asarray(X_tr_np), dtype=torch.float32
)

X_test = torch.tensor(
    np.asarray(X_te_np), dtype=torch.float32
)

y_train = torch.tensor(
    y_tr.to_numpy(), dtype=torch.float32
).reshape(-1, 1)

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=128,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(42)
)

model = nn.Sequential(
    nn.Linear(X_train.shape[1], 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=1e-3
)

client = MlflowClient()

champion = client.get_model_version_by_alias(
    NAME, "champion"
)

champion_auc = client.get_run(
    champion.run_id
).data.metrics["roc_auc"]

history = []

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Input features:", X_train.shape[1])
print("Champion ROC AUC:", champion_auc)
print("Promotion target:", champion_auc + 0.005)

with mlflow.start_run(run_name="torch_mlp") as run:

    mlflow.set_tags({
        "model_family": "torch_mlp",
        "data_md5": data_md5(),
        "train_rows": str(len(X_tr)),
        "author": "Tariq Hussain"
    })

    mlflow.log_params({
        "architecture": "input-32-16-1",
        "activation": "ReLU",
        "loss": "BCEWithLogitsLoss",
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "epochs": 30,
        "batch_size": 128,
        "random_state": 42,
        "input_features": X_train.shape[1]
    })

    for epoch in range(1, 31):

        model.train()
        total_loss = 0.0

        for xb, yb in loader:

            optimizer.zero_grad()

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(xb)

        avg_loss = total_loss / len(X_train)

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss
        })

        mlflow.log_metric(
            "train_loss", avg_loss, step=epoch
        )

        print(
            f"Epoch {epoch:02d}/30 "
            f"loss={avg_loss:.6f}",
            flush=True
        )

    model.eval()

    with torch.no_grad():

        probabilities = torch.sigmoid(
            model(X_test)
        ).numpy().ravel()

    auc = float(
        roc_auc_score(y_te, probabilities)
    )

    mlflow.log_metric("roc_auc", auc)

    mlflow.pytorch.log_model(
        model,
        artifact_path="model"
    )

    with tempfile.TemporaryDirectory() as tmp:

        path = Path(tmp) / "preprocessor.joblib"

        joblib.dump(pre, path)

        mlflow.log_artifact(
            str(path), artifact_path="preprocessing"
        )

    run_id = run.info.run_id

registered = mlflow.register_model(
    f"runs:/{run_id}/model", NAME
)

client.set_registered_model_alias(
    NAME, "challenger", registered.version
)

improvement = auc - champion_auc
promoted = improvement >= 0.005

if promoted:

    client.set_registered_model_alias(
        NAME, "champion", registered.version
    )

    client.set_model_version_tag(
        NAME, registered.version,
        "validation_status", "approved"
    )

    decision = "CHALLENGER PROMOTED"

else:

    client.set_model_version_tag(
        NAME, registered.version,
        "validation_status", "challenger"
    )

    decision = "EXISTING CHAMPION KEPT"

result = {
    "run_id": run_id,
    "previous_champion_version": champion.version,
    "previous_champion_auc": champion_auc,
    "challenger_version": registered.version,
    "challenger_auc": auc,
    "auc_improvement": improvement,
    "promotion_margin": 0.005,
    "promoted": promoted,
    "decision": decision,
    "train_rows": len(X_tr),
    "test_rows": len(X_te),
    "epochs": len(history)
}

out = Path("evidence")
out.mkdir(exist_ok=True)

(out / "challenge-result.json").write_text(
    json.dumps(result, indent=2) + "\n"
)

(out / "challenge-training-history.json").write_text(
    json.dumps(history, indent=2) + "\n"
)

print(json.dumps(result, indent=2))
print("DECISION:", decision)
