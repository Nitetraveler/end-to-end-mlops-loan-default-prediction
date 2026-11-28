# Drift analysis week 4

Author: Tariq Hussain

## 1. Why does loan_amount drift?

The loan amount is calculated as a proportion of applicant income.
Although the formula is unchanged, the campaign population has a
different income distribution, which propagates into loan_amount.
This illustrates how drift in one feature can affect dependent features.

## 2. Does higher predicted default probability prove model failure?

No. The mean predicted default probability changed from
34.15% in week 01 to
51.64% in week 04, but this may reflect
a genuinely different applicant risk profile.
Observed repayment/default labels and comparable performance metrics,
including ROC AUC, precision, recall and calibration, are required.
These would help distinguish input distribution drift from changes
in the relationship between features and actual defaults.

## 3. Week 04 rejection rate at threshold 0.3

At the deployed threshold of 0.3, the model rejects
1737 of 2000 applicants
(86.85%) and approves 263.
The corresponding week 01 rejection rate is
53.95%, a difference of
+32.90
percentage points.

Calculation:

\`\`\`python
import joblib, pandas as pd
print((joblib.load("app/model/model.joblib").predict_proba(pd.read_csv("data/production/batch_week04.csv"))[:, 1] >= 0.3).mean())
\`\`\`
