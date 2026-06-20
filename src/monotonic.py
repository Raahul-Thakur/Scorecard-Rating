import pandas as pd


MONOTONIC_DIRECTIONS = {
    "monthly_income": -1,
    "credit_utilization": 1,
    "payment_delay_days": 1,
    "account_age_months": -1,
    "num_complaints": 1,
    "debt_to_income": 1,
    "high_utilization_flag": 1,
    "complaints_per_account_age": 1,
    "delay_per_month_active": 1,
    "recent_delinquency_flag": 1,
}


def monotonic_policy_table() -> pd.DataFrame:
    labels = {-1: "Higher value should lower risk", 1: "Higher value should raise risk"}
    return pd.DataFrame(
        [
            {"feature": feature, "constraint": direction, "policy_expectation": labels[direction]}
            for feature, direction in MONOTONIC_DIRECTIONS.items()
        ]
    )


def check_score_monotonicity(scored_df: pd.DataFrame, feature: str, pd_col: str = "pd", n_bins: int = 5) -> pd.DataFrame:
    if feature not in scored_df.columns:
        return pd.DataFrame()
    df = scored_df[[feature, pd_col]].dropna().copy()
    if df[feature].nunique() < 3:
        return pd.DataFrame()
    df["bin"] = pd.qcut(df[feature], q=min(n_bins, df[feature].nunique()), duplicates="drop")
    out = df.groupby("bin", observed=True).agg(mean_feature=(feature, "mean"), mean_pd=(pd_col, "mean")).reset_index()
    out["pd_change"] = out["mean_pd"].diff()
    return out
