import pandas as pd
from .basel import proba_to_score, pd_to_rating

def score_customers(df_features: pd.DataFrame, woe, calibrated_model):
    X_woe = woe.transform(df_features)
    pd_vals = calibrated_model.predict_proba(X_woe)[:, 1]
    scores = [proba_to_score(p) for p in pd_vals]
    ratings = [pd_to_rating(p) for p in pd_vals]

    out = df_features.copy()
    out["pd"] = pd_vals
    out["score"] = scores
    out["rating"] = ratings
    out["scoring_model"] = "Logistic Regression Scorecard"
    return out


def score_customers_with_artifacts(df_features: pd.DataFrame, artifacts: dict, model_name: str):
    if model_name == "Logistic Regression Scorecard":
        return score_customers(df_features, artifacts["woe"], artifacts["lr_cal"])

    model = artifacts["models"].get(model_name)
    if model is None:
        raise ValueError(f"Model is not available in artifacts: {model_name}")

    engineered = artifacts["feature_engineer"].transform(df_features)
    pd_vals = model.predict_proba(engineered)[:, 1]
    scores = [proba_to_score(p) for p in pd_vals]
    ratings = [pd_to_rating(p) for p in pd_vals]

    out = df_features.copy()
    out["pd"] = pd_vals
    out["score"] = scores
    out["rating"] = ratings
    out["scoring_model"] = model_name
    return out
