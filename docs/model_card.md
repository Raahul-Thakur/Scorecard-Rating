# Model Card: Credit Risk Scorecard

## Intended Use

This project demonstrates an interpretable customer credit-risk scorecard for portfolio and learning purposes. It estimates probability of default (PD), converts PD into a 300-900 score, assigns an internal rating grade, and monitors drift with PSI.

This model is not for production lending decisions.

## Dataset

The included sample-data generator creates synthetic customer records with financial capacity, repayment behavior, tenure, complaints, employment type, region, and a binary default target.

Expected target:

- `default`: `1` means default, `0` means non-default.

## Features

- Numeric: `monthly_income`, `credit_utilization`, `payment_delay_days`, `account_age_months`, `num_complaints`
- Categorical: `employment_type`, `region`

## Model Choices

- Logistic Regression on WOE-transformed features for interpretable scorecard-style modeling.
- Isotonic calibration for probability-of-default estimates.
- Optional XGBoost benchmark on WOE-transformed features for comparison.

The calibrated Logistic Regression model is the default scoring model because it is easier to explain, audit, and translate into policy decisions than a tree ensemble.

## Metrics

The app reports:

- AUC
- KS statistic
- Calibrated AUC
- Calibrated KS

Metrics vary with the uploaded dataset. Use the generated sample data only as a demonstration dataset, not as evidence of real credit performance.

## Assumptions

- The input schema matches the configured feature list.
- `default` is a clean binary target.
- Training and scoring data use the same column definitions.
- Synthetic demo data does not represent a regulated lending population.

## Fairness And Risk Limitations

This demo does not include fairness testing, adverse action reason codes, reject inference, regulatory validation, bias monitoring, or challenger governance. Real lending systems require legal, compliance, model-risk, and fairness review before use.

## Deployment Note

The app can be deployed as a Streamlit demo for portfolio review. Do not expose private customer data or confidential model artifacts.
