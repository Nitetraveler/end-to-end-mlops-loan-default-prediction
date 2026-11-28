#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "========== OFFICIAL VALIDATION =========="
./validate.sh

echo "========== CHALLENGE VALIDATION =========="

jq -e '
    .epochs == 30 and
    .train_rows == 4000 and
    .test_rows == 1000 and
    .promoted == false and
    .auc_improvement < .promotion_margin
' evidence/challenge-result.json

echo "========== VERIFY MODEL INTEGRITY =========="

sha256sum -c evidence/task3-artifacts.sha256

echo "========== VERIFY DATA INTEGRITY =========="

sha256sum -c evidence/task1-dataset.sha256
sha256sum -c evidence/task7-production.sha256

echo "========== VERIFY PORTFOLIO =========="

test -s README.md
test -s docs/CHALLENGE.md
test -s portfolio/mlflow-registry.sqlite

test "$(find portfolio/graphics -name '*.png' | wc -l)" -eq 6

echo "========== VERIFY CHAMPION =========="

curl -fsS \
'http://127.0.0.1:5000/api/2.0/mlflow/registered-models/alias?name=loan-default-classifier&alias=champion' \
    | jq -e '.model_version.version == "1"'

echo "========== VERIFY CHALLENGER =========="

curl -fsS \
'http://127.0.0.1:5000/api/2.0/mlflow/registered-models/alias?name=loan-default-classifier&alias=challenger' \
    | jq -e '.model_version.version == "2"'

echo "========== ALL MAIN LAB AND CHALLENGE CHECKS PASSED =========="
