# Credit Risk Scorecard

An interpretable Streamlit credit-risk scorecard that turns customer attributes into probability of default (PD), score bands, internal ratings, expected loss, drift monitoring, and explainability views.

## Business Problem

Credit-risk teams need a way to rank customers by default risk while keeping the logic understandable for analysts, stakeholders, and model reviewers. This project demonstrates a transparent scorecard workflow using WOE/IV feature transformation, calibrated PD estimates, rating grades, and PSI-based monitoring.

This is a portfolio and education project. It is not approved for production lending decisions.

## Features

- Upload training data and train a scorecard model.
- Transform numeric and categorical features with WOE/IV.
- Compare calibrated Logistic Regression with optional XGBoost.
- Build engineered variables such as debt-to-income, utilization bands, income bands, missing indicators, interaction features, and trend proxies.
- Train challenger models including Random Forest, regularized Logistic Regression, monotonic-policy diagnostics, and optional XGBoost, LightGBM, and CatBoost when installed.
- Tune challenger models with randomized hyperparameter search.
- Report cross-validation stability, PR-AUC, Brier score, expected calibration error, and calibration by rating band.
- Run IV filtering, correlation checks, VIF diagnostics, RFE/stability-selection helpers, and SHAP importance hooks.
- Convert PD into a 300-900 customer score and Basel-style rating.
- Score new customers and export scored CSV files.
- Estimate expected loss and expected profit using PD, LGD, EAD, revenue rate, and operating cost.
- Simulate approval cutoffs and portfolio bad-rate tradeoffs.
- Monitor numeric and categorical drift with PSI.
- View score distribution, rating distribution, default rate by band, calibration, and SHAP feature importance.
- Export model metrics, scored samples, PSI reports, and demo assets.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- XGBoost
- SHAP
- matplotlib
- Streamlit
- pytest

## Project Structure

```text
.
|-- app.py
|-- src/
|   |-- basel.py
|   |-- calibration.py
|   |-- config.py
|   |-- drift.py
|   |-- expected_loss.py
|   |-- explain.py
|   |-- inference.py
|   |-- metrics.py
|   |-- plots.py
|   |-- train.py
|   |-- validation.py
|   `-- woe.py
|-- scripts/
|   |-- generate_sample_data.py
|   `-- export_demo_assets.py
|-- tests/
|-- docs/
|   |-- data_dictionary.md
|   |-- model_card.md
|   `-- screenshots/
|-- requirements.txt
`-- runtime.txt
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate demo data:

```bash
python scripts/generate_sample_data.py
```

Run the app:

```bash
streamlit run app.py
```

Use these files in the app:

- Training: `data/sample_train.csv`
- Scoring: `data/sample_score.csv`
- Production drift: `data/sample_production.csv`

For the stronger Home Credit dataset, place `home-credit-default-risk.zip` in `data/`, then run:

```bash
python scripts/prepare_home_credit.py
```

Use the smaller demo files first:

- Training: `data/home_credit_train_sample.csv`
- Scoring: `data/home_credit_score_sample.csv`
- Production drift: `data/home_credit_production_sample.csv`

The script also writes full-size prepared files:

- `data/home_credit_train_prepared.csv`
- `data/home_credit_score_prepared.csv`
- `data/home_credit_production_prepared.csv`

## Expected Input Schema

Training data must include:

| Column | Type | Description |
| --- | --- | --- |
| `monthly_income` | Numeric | Customer monthly income. |
| `credit_utilization` | Numeric | Credit utilization ratio from 0 to 1. |
| `payment_delay_days` | Numeric | Average payment delay in days. |
| `account_age_months` | Numeric | Account age in months. |
| `num_complaints` | Numeric | Recent complaint count. |
| `employment_type` | Categorical | Employment segment. |
| `region` | Categorical | Customer region. |
| `default` | Binary | `1` for default, `0` for non-default. |

Scoring and production files should include the feature columns and exclude `default`.

## Sample Output

| pd | score | rating | lgd | ead | expected_loss |
| ---: | ---: | :--- | ---: | ---: | ---: |
| 0.0246 | 583.20 | A | 0.45 | 10000 | 110.79 |
| 0.0852 | 489.05 | BB | 0.45 | 10000 | 383.31 |
| 0.1607 | 437.06 | B | 0.45 | 10000 | 723.07 |

Exact values depend on the uploaded training data.

## Screenshots And Demo Assets

Generate portfolio visuals:

```bash
python scripts/export_demo_assets.py
```

Assets are written to `outputs/demo_assets/`.

Recommended screenshots for LinkedIn and Instagram:

- App homepage / upload state
- Model performance tab
- Scored customer output
- PSI drift report
- SHAP feature importance

## Model Card And Data Dictionary

- [Model Card](docs/model_card.md)
- [Data Dictionary](docs/data_dictionary.md)

## Deployment

For Streamlit Community Cloud:

1. Push this repository to GitHub.
2. Create a new Streamlit app from the repository.
3. Set the main file path to `app.py`.
4. Confirm the Python version in `runtime.txt`.
5. Deploy, then add the live demo URL here.

Live demo: `TBD`

## Limitations

- Demo data is synthetic and not representative of a regulated lending population.
- No fairness testing, adverse-action reason codes, reject inference, or model governance workflow is included.
- Basel-style rating bands are illustrative and should be replaced with an approved policy.
- This app should not be used for real credit decisions.

## Next Steps

- Add monotonic binning constraints.
- Add reject inference.
- Add fairness and stability reports by protected/proxy groups.
- Add model persistence and versioned artifacts.
- Add a live Streamlit Cloud deployment link.
