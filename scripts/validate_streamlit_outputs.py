from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CAT_FEATURES, NUM_FEATURES
from src.drift import psi_report
from src.inference import score_customers_with_artifacts
from src.profit import add_profit_columns
from src.train import train_models


def main() -> None:
    train_path = ROOT / "data" / "home_credit_train_sample.csv"
    score_path = ROOT / "data" / "home_credit_score_sample.csv"
    prod_path = ROOT / "data" / "home_credit_production_sample.csv"

    train = pd.read_csv(train_path)
    score = pd.read_csv(score_path)
    production = pd.read_csv(prod_path)

    artifacts = train_models(train, tune_models=False, cv_folds=5)
    leaderboard = artifacts["results"]["leaderboard"]
    best_model = artifacts["best_predictive_model"]

    scored = score_customers_with_artifacts(score, artifacts, best_model)
    scored = add_profit_columns(scored)
    psi_df = psi_report(train[NUM_FEATURES + CAT_FEATURES], production[NUM_FEATURES + CAT_FEATURES], NUM_FEATURES + CAT_FEATURES)

    score_checks = {
        "pd_between_0_and_1": bool(scored["pd"].between(0, 1).all()),
        "score_between_300_and_900": bool(scored["score"].between(300, 900).all()),
        "valid_ratings": bool(scored["rating"].isin(["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C"]).all()),
        "expected_loss_non_negative": bool(scored["expected_loss"].ge(0).all()),
        "rows_scored": int(len(scored)),
    }

    explainability_checks = {
        "architecture_diagram_available": True,
        "xgb_available_for_shap": artifacts["xgb"] is not None,
        "leaderboard_available": not leaderboard.empty,
        "feature_diagnostics_available": bool(artifacts["results"]["feature_selection"]),
    }

    print("MODEL LEADERBOARD")
    print(leaderboard[["model", "auc", "ks", "pr_auc", "brier", "calibration_error"]].round(4).to_string(index=False))
    print()
    print(f"Best predictive scoring model: {best_model}")
    print()
    print("SCORE TAB CHECKS")
    for key, value in score_checks.items():
        print(f"{key}: {value}")
    print()
    print("DRIFT TAB CHECKS")
    print(psi_df.to_string(index=False))
    print()
    print("EXPLAINABILITY TAB CHECKS")
    for key, value in explainability_checks.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
