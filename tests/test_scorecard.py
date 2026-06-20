import numpy as np
import pandas as pd

from src.basel import pd_to_rating, proba_to_score
from src.config import CAT_FEATURES, NUM_FEATURES
from src.drift import psi_report
from src.expected_loss import add_expected_loss
from src.inference import score_customers
from src.train import train_models
from src.woe import WOETransformer


def make_dataset(n_rows=220, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "monthly_income": rng.normal(65000, 22000, n_rows).clip(8000, 180000),
            "credit_utilization": rng.uniform(0.02, 0.98, n_rows),
            "payment_delay_days": rng.poisson(8, n_rows),
            "account_age_months": rng.integers(3, 84, n_rows),
            "num_complaints": rng.poisson(1, n_rows),
            "employment_type": rng.choice(["salaried", "self_employed", "contract"], n_rows),
            "region": rng.choice(["north", "south", "east", "west"], n_rows),
        }
    )
    logits = (
        -2.5
        + 2.8 * df["credit_utilization"]
        + 0.05 * df["payment_delay_days"]
        - 0.000012 * df["monthly_income"]
        - 0.01 * df["account_age_months"]
        + 0.28 * df["num_complaints"]
    )
    p = 1 / (1 + np.exp(-logits))
    df["default"] = (rng.random(n_rows) < p).astype(int)
    return df


def test_woe_transform_outputs_expected_columns():
    df = make_dataset()
    transformer = WOETransformer(NUM_FEATURES, CAT_FEATURES, n_bins=5).fit(df.drop(columns=["default"]), df["default"])
    transformed = transformer.transform(df.drop(columns=["default"]))

    assert transformed.shape[0] == len(df)
    assert set(transformed.columns) == {f"{col}_woe" for col in NUM_FEATURES + CAT_FEATURES}
    assert transformed.isna().sum().sum() == 0


def test_score_mapping_and_rating_bands():
    low_risk_score = proba_to_score(0.01)
    high_risk_score = proba_to_score(0.40)

    assert low_risk_score > high_risk_score
    assert 300 <= high_risk_score <= 900
    assert pd_to_rating(0.001) == "AAA"
    assert pd_to_rating(0.20) == "B"
    assert pd_to_rating(0.90) == "CCC/C"


def test_psi_report_supports_numeric_and_categorical_features():
    baseline = pd.DataFrame(
        {
            "monthly_income": [40000, 50000, 60000, 70000, 80000, 90000],
            "employment_type": ["salaried", "salaried", "contract", "contract", "self_employed", "salaried"],
        }
    )
    actual = pd.DataFrame(
        {
            "monthly_income": [30000, 45000, 55000, 65000, 95000, 110000],
            "employment_type": ["salaried", "unemployed", "contract", "contract", "unemployed", "salaried"],
        }
    )

    report = psi_report(baseline, actual, ["monthly_income", "employment_type"])

    assert list(report.columns) == ["feature", "type", "psi", "flag"]
    assert set(report["type"]) == {"numeric", "categorical"}
    assert report["psi"].ge(0).all()


def test_end_to_end_training_and_scoring_smoke(monkeypatch):
    import src.train as train_module

    monkeypatch.setattr(train_module, "XGBClassifier", None)
    df = make_dataset()
    artifacts = train_models(df, tune_models=False, cv_folds=3)
    scored = score_customers(df.drop(columns=["default"]).head(10), artifacts["woe"], artifacts["lr_cal"])
    scored = add_expected_loss(scored, lgd=0.45, ead=10000)

    assert {"pd", "score", "rating", "lgd", "ead", "expected_loss"}.issubset(scored.columns)
    assert scored["pd"].between(0, 1).all()
    assert scored["score"].between(300, 900).all()
    assert scored["expected_loss"].ge(0).all()
