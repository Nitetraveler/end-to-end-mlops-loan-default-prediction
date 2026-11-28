cd ~/loan-mlops

cat > README.md <<'EOF'
# End-to-End MLOps — Loan Default Prediction

**Author: Tariq Hussain**

![Validation](https://img.shields.io/badge/Validation-18%2F18_Passed-brightgreen)
![Challenge](https://img.shields.io/badge/Challenge-Passed-brightgreen)

## Project Overview

Complete MLOps implementation using Python, DVC, MLflow,
Scikit-learn, XGBoost, PyTorch, ONNX, FastAPI, Docker,
Kubernetes, Prometheus and Evidently.

## Architecture

```mermaid
flowchart TD
    A[Dataset] --> B[DVC]
    B --> C[Model Training]
    C --> D[MLflow Registry]
    D --> E[Champion Model]
    E --> F[FastAPI]
    F --> G[Docker]
    G --> H[Kubernetes]
    F --> I[Prometheus]
    B --> J[Evidently Drift Detection]
    K[PyTorch Challenger] --> D
