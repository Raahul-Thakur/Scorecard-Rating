import pandas as pd


def add_expected_loss(scored_df: pd.DataFrame, lgd: float = 0.45, ead: float = 10000.0) -> pd.DataFrame:
    out = scored_df.copy()
    out["lgd"] = float(lgd)
    out["ead"] = float(ead)
    out["expected_loss"] = out["pd"].astype(float) * out["lgd"] * out["ead"]
    return out
