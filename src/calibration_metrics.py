import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .basel import pd_to_rating


def expected_calibration_error(y_true, y_prob, n_bins=10):
    df = pd.DataFrame({"y": y_true, "p": y_prob}).dropna()
    if df.empty:
        return 0.0
    df["bin"] = pd.qcut(df["p"], q=min(n_bins, df["p"].nunique()), duplicates="drop")
    total = len(df)
    ece = 0.0
    for _, grp in df.groupby("bin", observed=True):
        ece += len(grp) / total * abs(grp["y"].mean() - grp["p"].mean())
    return float(ece)


def calibration_summary(y_true, y_prob):
    return {
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
    }


def calibration_by_rating_band(y_true, y_prob):
    df = pd.DataFrame({"y_true": y_true, "pd": y_prob})
    df["rating"] = df["pd"].apply(pd_to_rating)
    out = (
        df.groupby("rating", observed=True)
        .agg(customers=("y_true", "size"), observed_default_rate=("y_true", "mean"), mean_pd=("pd", "mean"))
        .reset_index()
    )
    out["calibration_gap"] = out["observed_default_rate"] - out["mean_pd"]
    return out
