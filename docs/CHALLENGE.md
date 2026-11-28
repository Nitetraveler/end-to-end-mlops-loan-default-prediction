# PyTorch MLP Challenger

**Author: Tariq Hussain**

## Architecture and training

- Architecture: 9 -> 32 -> 16 -> 1
- Activation: ReLU
- Loss: BCEWithLogitsLoss
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 128
- Epochs: 30
- Random seed: 42
- Training rows: 4000
- Test rows: 1000
- Preprocessing fitted exclusively on training data
- PyTorch: 2.4.1+cpu

## Measured results

| Metric | Value |
|---|---:|
| Champion ROC AUC | 0.7427812811151677 |
| Challenger ROC AUC | 0.7467374709591769 |
| Improvement | 0.003956189844009139 |
| Required improvement | 0.005 |
| Initial training loss | 0.661527 |
| Final training loss | 0.560245 |

## Promotion decision

The PyTorch MLP achieved a higher ROC AUC, but the
improvement was below the required 0.005 margin.

The logistic regression remains champion version 1.
The PyTorch MLP is registered as challenger version 2.

No production model replacement is required.

## What would change if the MLP were promoted?

### export_model.py

The export script would need to detect the model family
and load the neural network using mlflow.pytorch.load_model
rather than mlflow.sklearn.load_model.

The fitted preprocessing pipeline must be exported alongside
the neural network. A serving adapter would transform raw
features, create float32 tensors and apply sigmoid to the
output logits to produce default probabilities.

The metadata must identify the new model version and family.

### requirements-serve.txt

Add the pinned CPU build of PyTorch 2.4.1, while retaining
the matching scikit-learn, NumPy, pandas and joblib versions
needed for preprocessing.

An alternative is to export the neural network to ONNX and
use a pinned ONNX Runtime dependency instead of PyTorch.

### Dockerfile

Install PyTorch from the official CPU wheel index if native
PyTorch inference is selected.

Copy the neural network and preprocessing artifacts into
the image. Retain the non-root UID 10001, health checks,
pinned dependencies and existing API contract.

Rebuild and test the image before importing it into k3d
and performing a controlled rolling deployment.

### Additional validation

The FastAPI inference implementation must support the
neural network or a compatible predict_proba adapter.

Validate numerical parity, API responses, input validation,
latency, memory usage, readiness and rollback before
replacing the production model.

## Reproducibility

The model, fitted preprocessor, dataset MD5, training
parameters and all 30 epoch losses are recorded in MLflow.

Run training from the project root:

    python src/train_torch.py

Install the CPU-only dependency with:

    pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

MLflow automatically removed the +cpu local version suffix
from its generated requirements. The explicit CPU install
command above preserves the intended runtime environment.
