import numpy as np
import pandas as pd


def add_profit_columns(scored_df, lgd=0.45, ead=10000.0, annual_interest_rate=0.18, operating_cost_rate=0.03):
    out = scored_df.copy()
    out["lgd"] = float(lgd)
    out["ead"] = float(ead)
    out["expected_loss"] = out["pd"] * out["lgd"] * out["ead"]
    out["expected_revenue"] = out["ead"] * float(annual_interest_rate)
    out["operating_cost"] = out["ead"] * float(operating_cost_rate)
    out["expected_profit"] = out["expected_revenue"] - out["expected_loss"] - out["operating_cost"]
    return out


def optimize_approval_cutoff(scored_df, approval_col="pd", n_steps=50):
    df = scored_df.copy()
    thresholds = np.linspace(df[approval_col].min(), df[approval_col].max(), n_steps)
    rows = []
    for threshold in thresholds:
        approved = df[df[approval_col] <= threshold]
        if approved.empty:
            continue
        rows.append(
            {
                "pd_cutoff": threshold,
                "approval_rate": len(approved) / len(df),
                "approved_customers": len(approved),
                "mean_pd": approved["pd"].mean(),
                "expected_loss": approved["expected_loss"].sum(),
                "expected_profit": approved["expected_profit"].sum(),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("expected_profit", ascending=False).reset_index(drop=True)


def portfolio_bad_rate_simulation(scored_df, cutoffs=None):
    df = scored_df.copy()
    if cutoffs is None:
        cutoffs = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25]
    rows = []
    for cutoff in cutoffs:
        approved = df[df["pd"] <= cutoff]
        rows.append(
            {
                "pd_cutoff": cutoff,
                "approval_rate": 0.0 if df.empty else len(approved) / len(df),
                "approved_customers": len(approved),
                "expected_bad_rate": 0.0 if approved.empty else approved["pd"].mean(),
            }
        )
    return pd.DataFrame(rows)
