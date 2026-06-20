import numpy as np
import pandas as pd


def parceling_reject_inference(approved_df, rejected_df, score_col="score", target_col="default", n_bins=10):
    approved = approved_df.copy()
    rejected = rejected_df.copy()
    approved["score_bin"] = pd.qcut(approved[score_col], q=min(n_bins, approved[score_col].nunique()), duplicates="drop")
    bad_rates = approved.groupby("score_bin", observed=True)[target_col].mean()
    rejected["score_bin"] = pd.cut(rejected[score_col], bins=[iv.left for iv in bad_rates.index] + [bad_rates.index[-1].right], include_lowest=True)
    rejected["inferred_pd"] = rejected["score_bin"].map(bad_rates).astype(float).fillna(approved[target_col].mean())
    rejected["inferred_default"] = (np.random.default_rng(42).random(len(rejected)) < rejected["inferred_pd"]).astype(int)
    return rejected.drop(columns=["score_bin"])


def fuzzy_augmentation(approved_df, rejected_df, pd_col="pd", target_col="default", weight_rejected=0.5):
    approved = approved_df.copy()
    rejected_bad = rejected_df.copy()
    rejected_good = rejected_df.copy()

    approved["sample_weight"] = 1.0
    rejected_bad[target_col] = 1
    rejected_good[target_col] = 0
    rejected_bad["sample_weight"] = rejected_bad[pd_col].clip(0, 1) * weight_rejected
    rejected_good["sample_weight"] = (1 - rejected_good[pd_col].clip(0, 1)) * weight_rejected
    return pd.concat([approved, rejected_bad, rejected_good], ignore_index=True)


def bureau_risk_augmentation(rejected_df, bureau_pd_col="bureau_pd", target_col="default"):
    rejected = rejected_df.copy()
    if bureau_pd_col not in rejected.columns:
        raise ValueError(f"Missing bureau PD column: {bureau_pd_col}")
    rng = np.random.default_rng(42)
    rejected[target_col] = (rng.random(len(rejected)) < rejected[bureau_pd_col].clip(0, 1)).astype(int)
    return rejected
