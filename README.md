# End-to-End MLOps: Loan Default Prediction

**Author: Tariq Hussain**

![Validation](https://img.shields.io/badge/Validation-18%2F18_Passed-brightgreen)
![Challenge](https://img.shields.io/badge/Challenge-Passed-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10-blue)

## Project Overview

Complete end-to-end MLOps implementation covering data versioning,
model training, experiment tracking, model registration, REST API
deployment, containerisation, Kubernetes and production monitoring.

## Technology Stack

Python, Scikit-learn, XGBoost, PyTorch, Git, DVC, MLflow,
ONNX, FastAPI, Docker, Kubernetes, k3d, Prometheus and Evidently.

## System Architecture

    Synthetic Loan Dataset
            |
        Git / DVC
            |
      Model Training
            |
      MLflow Registry
            |
      Champion Selection
            |
       Joblib / ONNX
            |
         FastAPI
            |
          Docker
            |
        Kubernetes
            |
    Production Monitoring
       /             \
    Prometheus     Evidently

## Lab Completion

| Task | Result |
|---|---|
| Git and DVC data versioning | PASS |
| MLflow experiment tracking | PASS |
| Model registry and ONNX export | PASS |
| FastAPI and automated tests | PASS |
| Docker and Prometheus | PASS |
| Kubernetes deployment and rollback | PASS |
| Production drift detection | PASS |
| PyTorch challenge extension | PASS |
| Official validation | 18/18 PASS |

## Model Performance

![Model Comparison](portfolio/graphics/01-model-comparison.png)

| Model | ROC AUC |
|---|---:|
| PyTorch MLP | 0.746737 |
| Logistic Regression | 0.742781 |
| Random Forest | 0.7374 |
| XGBoost | 0.7334 |

## PyTorch Challenge

![Training Loss](portfolio/graphics/02-pytorch-training-loss.png)

![Promotion Decision](portfolio/graphics/03-promotion-decision.png)

- Architecture: 9 to 32 to 16 to 1.
- Training epochs: 30.
- Training samples: 4000.
- Test samples: 1000.
- Initial loss: 0.661527.
- Final loss: 0.560245.
- Champion: Logistic Regression, version 1.
- Challenger: PyTorch MLP, version 2.
- AUC improvement: 0.003956.
- Required promotion margin: 0.005.
- Decision: Retain existing champion.

See [Challenge Documentation](docs/CHALLENGE.md).

## Production Drift Detection

![Drift Detection](portfolio/graphics/04-production-drift.png)

Week 01 showed no dataset drift.
Week 04 showed dataset drift.

## Business Impact

![Business Impact](portfolio/graphics/05-business-impact.png)

| Metric | Week 01 | Week 04 |
|---|---:|---:|
| Applicants | 2000 | 2000 |
| Approved | 921 | 263 |
| Rejected | 1079 | 1737 |
| Rejection rate | 53.95% | 86.85% |

Rejection rates increased by 32.90 percentage points
at a decision threshold of 0.30.

Unlabeled production data cannot establish predictive
accuracy degradation without additional evaluation.

## Kubernetes Deployment

- Cluster: mlops.
- Namespace: ml-serving.
- Deployment: loan-api.
- Final application version: 1.1.0.
- Model version: 1.
- Three replicas verified.
- Non-root container UID: 10001.
- Rolling upgrade and failed-release rollback verified.

## Monitoring and Validation

- Nine automated API tests passed.
- Four MLflow training runs.
- ONNX parity error approximately 1.51e-7.
- Prometheus recorded 25 requests and 50 predictions.
- Observed p95 latency approximately 9.61 milliseconds.

![Validation Scorecard](portfolio/graphics/06-validation-scorecard.png)

## Repository Contents

| Directory | Description |
|---|---|
| src/ | Training and execution source code |
| app/ | FastAPI inference application |
| tests/ | Automated API tests |
| scripts/ | Graphics generation scripts |
| data/ | DVC dataset pointers |
| k8s/ | Kubernetes manifests |
| monitoring/ | Prometheus configuration |
| docs/ | Technical documentation |
| evidence/ | Execution logs and validation evidence |
| portfolio/datasets/ | Three synthetic datasets |
| portfolio/models/ | Joblib and ONNX models |
| portfolio/mlflow/ | All four trained model artifacts |
| portfolio/reports/ | Drift reports and business analysis |
| portfolio/graphics/ | Six measured professional graphics |

## Reproduction Instructions

Create the Python environment:

    python3.10 -m venv .venv
    source .venv/bin/activate
    pip install pip==24.2
    pip install -r requirements.txt -c constraints.txt
    pip install -r requirements-challenge.txt

Restore archived datasets and model artifacts:

    mkdir -p data/raw data/production app/model artifacts reports
    cp portfolio/datasets/loans.csv data/raw/
    cp portfolio/datasets/batch_week*.csv data/production/
    cp portfolio/models/model.joblib app/model/
    cp portfolio/models/metadata.json app/model/
    cp portfolio/models/loan_logreg.onnx artifacts/
    cp portfolio/reports/* reports/

Configure DVC:

    mkdir -p "$HOME/dvc-storage"
    dvc remote modify --local localremote url "$HOME/dvc-storage"
    dvc commit data/raw/loans.csv.dvc data/production.dvc
    dvc push

Run automated tests:

    python -m pytest -q

Start the API and monitoring:

    docker compose up -d --build

Check API health:

    curl http://127.0.0.1:8000/health

The full live validator requires running MLflow and Kubernetes.
The archived MLflow database may require artifact path migration
when restored on another host.

## Execution Evidence

- [Official Validation](evidence/official-validation.log)
- [Comprehensive Validation](evidence/final-comprehensive-validation.log)
- [Challenge Validation](evidence/challenge-final-validation.log)
- [Challenge Results](evidence/challenge-result.json)
- [Business Impact](evidence/task7-business-impact.json)
- [Integrity Manifest](evidence/SHA256SUMS)

Verify repository integrity:

    sha256sum -c evidence/SHA256SUMS

## Responsible Use

This project uses synthetic data for educational purposes.
It is not a validated real-world credit underwriting system.
Only load serialized models from trusted sources.

## Author

**Tariq Hussain**

AIOps | MLOps | Machine Learning | Deep Learning |
DevOps | Kubernetes | Cloud Infrastructure
