from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _make_customers(n_rows: int, seed: int, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    income_mean = 62000 if not drift else 56000
    utilization_high = 1.0 if not drift else 1.08
    delay_lambda = 7 if not drift else 10

    df = pd.DataFrame(
        {
            "monthly_income": rng.lognormal(mean=np.log(income_mean), sigma=0.42, size=n_rows).clip(8000, 220000),
            "credit_utilization": rng.beta(2.2 if not drift else 2.8, 4.0, size=n_rows).clip(0, utilization_high),
            "payment_delay_days": rng.poisson(delay_lambda, size=n_rows).clip(0, 75),
            "account_age_months": rng.integers(3, 96 if not drift else 72, size=n_rows),
            "num_complaints": rng.poisson(0.8 if not drift else 1.2, size=n_rows).clip(0, 8),
            "employment_type": rng.choice(
                ["salaried", "self_employed", "contract", "unemployed"],
                size=n_rows,
                p=[0.58, 0.22, 0.15, 0.05] if not drift else [0.50, 0.22, 0.18, 0.10],
            ),
            "region": rng.choice(
                ["north", "south", "east", "west"],
                size=n_rows,
                p=[0.28, 0.27, 0.23, 0.22] if not drift else [0.22, 0.24, 0.29, 0.25],
            ),
        }
    )

    employment_risk = df["employment_type"].map(
        {"salaried": -0.25, "self_employed": 0.05, "contract": 0.22, "unemployed": 0.75}
    )
    region_risk = df["region"].map({"north": 0.02, "south": -0.04, "east": 0.09, "west": -0.02})

    logits = (
        -2.85
        + 3.10 * df["credit_utilization"]
        + 0.055 * df["payment_delay_days"]
        - 0.000013 * df["monthly_income"]
        - 0.012 * df["account_age_months"]
        + 0.34 * df["num_complaints"]
        + employment_risk
        + region_risk
    )
    pd_values = 1 / (1 + np.exp(-logits))
    df["default"] = (rng.random(n_rows) < pd_values).astype(int)
    df["monthly_income"] = df["monthly_income"].round(2)
    df["credit_utilization"] = df["credit_utilization"].round(4)
    return df


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    train = _make_customers(1500, seed=42, drift=False)
    score = _make_customers(150, seed=7, drift=False).drop(columns=["default"])
    production = _make_customers(600, seed=99, drift=True).drop(columns=["default"])

    train.to_csv(DATA_DIR / "sample_train.csv", index=False)
    score.to_csv(DATA_DIR / "sample_score.csv", index=False)
    production.to_csv(DATA_DIR / "sample_production.csv", index=False)

    print(f"Wrote {DATA_DIR / 'sample_train.csv'}")
    print(f"Wrote {DATA_DIR / 'sample_score.csv'}")
    print(f"Wrote {DATA_DIR / 'sample_production.csv'}")


if __name__ == "__main__":
    main()
